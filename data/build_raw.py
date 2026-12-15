"""Rebuild the benchmark raw.npz files (X float64, y int64) from OpenML.

Usage
-----
    python build_raw.py --out OUT_DIR 55 31 1480                  # selected data ids
    python build_raw.py --out OUT_DIR --datasets datasets.csv     # every did in datasets.csv
    python build_raw.py --out OUT_DIR --datasets datasets.csv --check REF_DIR

OUT_DIR/<name>/raw.npz is written for every data id (np.savez_compressed, keys
X and y). <name> is the `dataset` column of datasets.csv when that file is
given, otherwise the OpenML dataset name. With --check REF_DIR every rebuilt
file is compared bit for bit with REF_DIR/<name>/raw.npz (dtype, shape and
values of X and y). Only numpy, pandas and the standard library are needed.

Source and parsing
------------------
For each data id the OpenML dataset description, the feature list and the
original ARFF file are downloaded (and cached under --cache); the ARFF file is
checked against the md5 checksum published by OpenML. The ARFF data section is
read as text with pandas.read_csv using the same options as the pandas ARFF
parser of scikit-learn's fetch_openml: "?" is the only missing-value marker,
"%" starts a comment, double quotes are stripped by the CSV reader and single
quotes are stripped from nominal values afterwards.

Numeric fields are converted by c_float(), a Python port of the C float
converter that pandas used by default up to version 3.0 (precise_xstrtod,
float_precision="high"). It reads at most 17 digits, leading zeros included,
so 0.00944511478171787 becomes 0.0094451147817178, whereas Python's float()
and pandas >= 3.1 round the full string. The reference files were made with
the old converter (climate-model-simulation-crashes has 91 such values); for
numbers with fewer digits both conversions give the same double.

Encoding rules
--------------
1. The target is the dataset's default target attribute. Attributes flagged by
   OpenML as row identifier or ignore are dropped. The remaining features keep
   their original order and each one is expanded in place.
2. Numeric features are kept as float64, without scaling. Missing values are
   replaced by the median of the observed values of that column, computed on
   the whole data set.
3. Nominal features: a missing value becomes the string MISSING, which is then
   an ordinary category. Only categories that occur in the data are used,
   sorted as Python strings (code-point order); MISSING sorts after digits and
   upper-case letters and before lower-case letters.
     - 1 category (constant feature): the feature is dropped.
     - 2 categories: one 0/1 column, 1 = the second category in sorted order.
     - k > 2 categories: k one-hot 0/1 columns in sorted category order.
4. y: the distinct target values are sorted (nominal targets as strings,
   numeric targets as numbers) and mapped to 0..L-1.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
import time
import urllib.request

import numpy as np
import pandas as pd

API = "https://www.openml.org/api/v1/json"
MISSING = "__missing__"
_SINGLE_QUOTED = re.compile(r"^'(?P<contents>.*)'$")
_POW10 = [float(f"1e{k}") for k in range(309)]
_MAX_DIGITS = 17


def c_float(text):
    """Convert a numeric string exactly as pandas' C parser did up to pandas 3.0.

    Port of precise_xstrtod (pandas/_libs/src/parser/tokenizer.c): digits are
    accumulated in a double, at most 17 of them (leading zeros count), extra
    integer digits raise the exponent, extra decimal digits are dropped, and
    the result is scaled once by an exactly rounded power of ten.
    """
    s = text.strip()
    n, i = len(s), 0
    negative = False
    if i < n and s[i] in "+-":
        negative = s[i] == "-"
        i += 1
    number, exponent, num_digits, num_decimals = 0.0, 0, 0, 0
    while i < n and "0" <= s[i] <= "9":
        if num_digits < _MAX_DIGITS:
            number = number * 10.0 + (ord(s[i]) - 48)
            num_digits += 1
        else:
            exponent += 1
        i += 1
    if i < n and s[i] == ".":
        i += 1
        while num_digits < _MAX_DIGITS and i < n and "0" <= s[i] <= "9":
            number = number * 10.0 + (ord(s[i]) - 48)
            num_digits += 1
            num_decimals += 1
            i += 1
        if num_digits >= _MAX_DIGITS:
            while i < n and "0" <= s[i] <= "9":
                i += 1
        exponent -= num_decimals
    if num_digits == 0:
        raise ValueError(f"not a number: {text!r}")
    if negative:
        number = -number
    if i < n and s[i] in "eE":
        j, exp_negative, exp_digits, e = i + 1, False, 0, 0
        if j < n and s[j] in "+-":
            exp_negative = s[j] == "-"
            j += 1
        while exp_digits < _MAX_DIGITS and j < n and "0" <= s[j] <= "9":
            e = e * 10 + (ord(s[j]) - 48)
            exp_digits += 1
            j += 1
        if exp_digits:
            exponent += -e if exp_negative else e
            i = j
    if i != n:
        raise ValueError(f"not a number: {text!r}")
    if exponent > 308:
        raise ValueError(f"out of range: {text!r}")
    if exponent > 0:
        number *= _POW10[exponent]
    elif exponent < -308:
        if exponent < -616:
            number = 0.0
        else:
            number /= _POW10[-308 - exponent]
            number /= _POW10[308]
    else:
        number /= _POW10[-exponent]
    return number


def _download(url, path, retries=3, timeout=120):
    """Download url to path (kept as a cache) and return the bytes."""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, "rb") as f:
            return f.read()
    err = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                data = r.read()
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(data)
            return data
        except Exception as e:  # network errors are retried, then re-raised
            err = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"download failed: {url}: {err}")


def _as_bool(v):
    return str(v).lower() == "true"


def load_openml(did, cache):
    """Return (all ARFF columns as text, feature list, description) for one data id.

    Missing values are NaN; nominal values have their single quotes removed;
    numeric fields are still strings (converted later with c_float).
    """
    d = os.path.join(cache, str(did))
    desc = json.loads(_download(f"{API}/data/{did}", os.path.join(d, "description.json")))
    desc = desc["data_set_description"]
    feats = json.loads(_download(f"{API}/data/features/{did}", os.path.join(d, "features.json")))
    feats = sorted(feats["data_features"]["feature"], key=lambda f: int(f["index"]))
    raw = _download(desc["url"], os.path.join(d, "dataset.arff"))
    if hashlib.md5(raw).hexdigest() != desc["md5_checksum"]:
        raise RuntimeError(f"did {did}: md5 of the ARFF file does not match OpenML's checksum")

    lines = raw.decode("utf-8").splitlines(keepends=True)
    start = next(i for i, line in enumerate(lines) if line.lower().startswith("@data")) + 1
    for f in feats:
        if f["data_type"] not in ("nominal", "numeric"):
            raise ValueError(f"did {did}: unsupported OpenML data type {f['data_type']!r} ({f['name']})")
    frame = pd.read_csv(
        io.StringIO("".join(lines[start:])),
        header=None,
        index_col=False,
        na_values=["?"],
        keep_default_na=False,
        comment="%",
        quotechar='"',
        skipinitialspace=True,
        escapechar="\\",
        dtype=str,
    )
    if frame.shape[1] != len(feats):
        raise ValueError(f"did {did}: {frame.shape[1]} columns in the ARFF data, {len(feats)} features listed")
    frame.columns = [f["name"] for f in feats]
    frame = frame.astype(object)
    for f in feats:
        if f["data_type"] == "nominal":
            frame[f["name"]] = frame[f["name"]].map(
                lambda v: _SINGLE_QUOTED.sub(r"\g<contents>", v) if isinstance(v, str) else v)
    return frame, feats, desc


def _numeric(values):
    """Convert text fields (NaN = missing) to float64 with the old pandas converter."""
    return np.array([np.nan if not isinstance(v, str) else c_float(v) for v in values], dtype=np.float64)


def encode(frame, feats, desc):
    """Apply the encoding rules. Returns (X, y, column log, sorted labels)."""
    target = desc["default_target_attribute"]
    if "," in target:
        raise ValueError("more than one default target attribute")
    kind = {f["name"]: f["data_type"] for f in feats}
    skip = {f["name"] for f in feats if _as_bool(f["is_ignore"]) or _as_bool(f["is_row_identifier"])}

    blocks, log = [], []
    for f in feats:
        name = f["name"]
        if name == target or name in skip:
            continue
        s = frame[name]
        if kind[name] == "nominal":
            vals = [MISSING if pd.isna(v) else str(v) for v in s.tolist()]
            cats = sorted(set(vals))
            if len(cats) == 1:
                log.append((name, "nominal", 0, cats))
                continue
            index = {c: i for i, c in enumerate(cats)}
            codes = np.array([index[v] for v in vals], dtype=np.int64)
            if len(cats) == 2:
                blocks.append(codes.astype(np.float64)[:, None])
                log.append((name, "nominal", 1, cats))
            else:
                onehot = np.zeros((len(vals), len(cats)), dtype=np.float64)
                onehot[np.arange(len(vals)), codes] = 1.0
                blocks.append(onehot)
                log.append((name, "nominal", len(cats), cats))
        else:
            x = _numeric(s.tolist())
            miss = np.isnan(x)
            if miss.any():
                x[miss] = np.median(x[~miss])
            blocks.append(x[:, None])
            log.append((name, "numeric", 1, int(miss.sum())))
    X = np.hstack(blocks).astype(np.float64)

    t = frame[target]
    if t.isna().any():
        raise ValueError("missing values in the target")
    tv = [str(v) for v in t.tolist()] if kind[target] == "nominal" else _numeric(t.tolist()).tolist()
    labels = sorted(set(tv))
    lab_index = {c: i for i, c in enumerate(labels)}
    y = np.array([lab_index[v] for v in tv], dtype=np.int64)
    return X, y, log, labels


def check(X, y, ref_path):
    z = np.load(ref_path, allow_pickle=False)
    R, ry = z["X"], z["y"]
    notes = []
    if R.dtype != X.dtype or ry.dtype != y.dtype:
        notes.append(f"dtype X {X.dtype}/{R.dtype}, y {y.dtype}/{ry.dtype}")
    if R.shape != X.shape:
        notes.append(f"X shape {X.shape} vs reference {R.shape}")
    elif not np.array_equal(R, X):
        notes.append(f"X differs in columns {np.nonzero((R != X).any(axis=0))[0].tolist()}")
    if ry.shape != y.shape or not np.array_equal(ry, y):
        notes.append("y differs")
    return not notes, notes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dids", nargs="*", type=int, help="OpenML data ids")
    ap.add_argument("--datasets", help="datasets.csv with columns dataset, openml_did")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--check", help="directory with reference <name>/raw.npz files")
    ap.add_argument("--cache", default=None, help="download cache (default: OUT/_openml_cache)")
    ap.add_argument("-v", "--verbose", action="store_true", help="print the column layout")
    args = ap.parse_args(argv)

    jobs = []
    if args.datasets:
        with open(args.datasets, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if not args.dids or int(row["openml_did"]) in args.dids:
                    jobs.append((int(row["openml_did"]), row["dataset"]))
    else:
        jobs = [(d, None) for d in args.dids]
    if not jobs:
        ap.error("no data ids given")

    cache = args.cache or os.path.join(args.out, "_openml_cache")
    n_ok = 0
    for did, name in jobs:
        frame, feats, desc = load_openml(did, cache)
        X, y, log, labels = encode(frame, feats, desc)
        name = name or desc["name"]
        os.makedirs(os.path.join(args.out, name), exist_ok=True)
        np.savez_compressed(os.path.join(args.out, name, "raw.npz"), X=X, y=y)
        n_drop = sum(1 for _, _, k, _ in log if k == 0)
        line = f"{name:34s} did={did:<6d} X{X.shape} L={len(labels)} dropped_constant={n_drop}"
        if args.check:
            ok, notes = check(X, y, os.path.join(args.check, name, "raw.npz"))
            n_ok += ok
            line += "  BITWISE-IDENTICAL" if ok else "  MISMATCH: " + "; ".join(notes)
        print(line, flush=True)
        if args.verbose:
            j = 0
            for col, kind, k, extra in log:
                print(f"    [{j}:{j + k}] {col} {kind} {extra}")
                j += k
    if args.check:
        print(f"bitwise identical: {n_ok}/{len(jobs)}")
        return 0 if n_ok == len(jobs) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
