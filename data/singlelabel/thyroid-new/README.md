# thyroid-new

| Item | Value |
|---|---|
| OpenML data ID | 40682 |
| Source | OpenML |
| Samples n | 215 |
| Features f (after encoding) | 5 |
| Classes L | 3 |
| Imbalance ratio (largest / smallest class) | 5.00 |
| Smallest class size | 30 |
| Class distribution | 0:150, 1:35, 2:30 |

## Files

- `raw.npz`: `X` float64 `(215, 5)`, `y` int
- `folds.npz`: `train_0 … train_29`, `test_0 … test_29`,
  `meta` `(30, 2)`, one `(seed, fold)` per row

## Preprocessing (applied before saving)

`data/build_raw.py` rebuilds this file from the original OpenML ARFF file. Encoding rules:

- Features keep their original order; each nominal feature is expanded in place
- Nominal features: a missing value is a category of its own; the categories
  that occur are sorted as strings; 2 categories give one 0/1 column (1 = the
  second category), k > 2 categories give k one-hot columns, and a feature with
  a single category is dropped
- Numeric features keep their values; a missing numeric value is filled with
  the median of the observed values of that column over the whole data set
  (features only, no labels, the same for every model)
- **No scaling or standardization**: scaling belongs to the pipeline of each model and must be fit on each training fold to avoid leakage
- No missing values

## Splits

Outer `StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)`,
seed ∈ 0..9: 30 fixed splits per data set (the small-data setting of TabArena),
shared by all models, so that results pair per (dataset, seed, fold). The paper reports all 30 splits. Inner tuning and early
stopping split the outer training part again with a 3-fold `StratifiedKFold`; the test fold is used only for evaluation.
Those inner splits are not stored in this file.
