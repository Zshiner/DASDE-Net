# breast-cancer

| Item | Value |
|---|---|
| OpenML data ID | 13 |
| Source | OpenML |
| Samples n | 286 |
| Features f (after encoding) | 41 |
| Classes L | 2 |
| Imbalance ratio (largest / smallest class) | 2.36 |
| Smallest class size | 85 |
| Class distribution | 0:201, 1:85 |

## Files

- `raw.npz`: `X` float64 `(286, 41)`, `y` int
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
- 2 nominal features have missing values

## Splits

Outer `StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)`,
seed ∈ 0..9: 30 fixed splits per data set (the small-data setting of TabArena),
shared by all models, so that results pair per (dataset, seed, fold). The paper reports all 30 splits. Inner tuning and early
stopping split the outer training part again with a 3-fold `StratifiedKFold`; the test fold is used only for evaluation.
Those inner splits are not stored in this file.
