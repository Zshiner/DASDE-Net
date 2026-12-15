# -*- coding: utf-8 -*-
"""Copy the generated tables and figures into a manuscript folder and write
its numbers_en.tex.

    python analysis/sync_paper.py <paper_dir>

The manuscript is expected at <paper_dir>/main_en.tex. The tables it reads
(\\input{tables/<name>}) come from outputs/tables/ (run run_all.py first);
table files it no longer reads are removed from <paper_dir>/tables. Figures
come from outputs/figures/ and outputs/weights/. Afterwards run
check_paper.py on the same folder.
"""
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

from common import FIGS, OUT, TABLES

# figure file in <paper_dir>/figs -> source in this package
FIGURES = {
    "cd_macro_f1_en.pdf": FIGS / "cd_macro_f1_en.pdf",
    "weights_case.pdf": OUT / "weights" / "weights_case.pdf",
}
MAIN = "main_en.tex"
NUMBERS = "numbers_en.tex"


def main(argv):
    if len(argv) != 1:
        print(__doc__)
        return 1
    paper = Path(argv[0]).resolve()
    (paper / "tables").mkdir(exist_ok=True)
    (paper / "figs").mkdir(exist_ok=True)
    import paper_numbers
    body = paper_numbers.strip_comments(
        (paper / MAIN).read_text(encoding="utf-8"))
    used = sorted(set(re.findall(r"\\input\{tables/([^}]+)\}", body)))
    for name in used:
        shutil.copyfile(TABLES / f"{name}.tex",
                        paper / "tables" / f"{name}.tex")
    n_old = 0
    for f in sorted((paper / "tables").glob("*.tex")):
        if f.stem not in used:
            f.unlink()
            n_old += 1
    n_fig = 0
    for name, src in FIGURES.items():
        shutil.copyfile(src, paper / "figs" / name)
        n_fig += 1
    paper_numbers.main([str(paper / MAIN), str(paper / NUMBERS)])
    print(f"copied {len(used)} tables and {n_fig} figures to {paper}"
          + (f"; removed {n_old} table files no longer read" if n_old else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
