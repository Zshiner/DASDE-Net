# DASDE-Net: method reference

This note describes the method implemented in `dasde_net.py` (the model) and
`dasde_net_weights.py` (its weights). The code is the authority; every constant
below is a module-level name in one of the two files. Results are reported in
the paper and recomputed by `analysis/run_all.py`, not here.

DASDE-Net is a classifier for small, class-imbalanced tabular data. All
hyperparameters are fixed globally; nothing is searched per data set. The
notes below use the names of the code; the paper gives the same definitions
with equations (Section 3.2).

## Distribution weights

Two parts of the model are set directly from the distribution of the fitting
rows. Both use the same statistic. For a non-negative column `h` and class
`l`,

    w_l(h) = mean of h in class l / mean of h  -  mean over the classes of
             these ratios,

the class-wise distribution weights of DANN (Zhao et al., Engineering
Applications of Artificial Intelligence 175, 114562, 2026). If `h` is the
indicator of a segment `S`, the ratio is `P(l | S) / P(l)`.

## A. Segment encoding

Every feature is cut on its own. Starting from the whole range, the cut with
the largest gain among the current segments is made until `BINS - 1` cuts are
accepted or no cut with a positive gain remains; each segment keeps at least
`max(2, n // 64)` fitting rows (`greedy_edges`, `SegEncoder`). With
`w_l(S)` the distribution weight of the indicator of `S` and `n` the number
of fitting rows, the gain of splitting `S` into `S_L` and `S_R` is

    sum over S' in {S_L, S_R} of  |S'| / n * sum over l of |w_l(S') - w_l(S)|.

It is 0 when both parts have the class make-up of `S`. The threshold is the
midpoint of two neighbouring values. With the cut points and the training
minimum and maximum `e_0 < e_1 < ... < e_m`, segment `s` of value `x` is
encoded as

    phi_s(x) = clip((x - e_{s-1}) / (e_s - e_{s-1}), 0, 1),   s = 1..m,

the cumulative coordinates of the piecewise linear encoding (Gorishniy et al.,
2022): segments below the value read 1, segments above read 0, the segment
holding the value reads the relative position inside it. A feature that is
constant in the fitting rows gives one column of zeros. The raw value is not
kept. All coordinates are in [0, 1]; they are divided by one number, the
standard deviation of all entries of the fitting rows, which gives the network
input `z`.

## B. Distribution branch

Every network scores a row by

    scores(z) = net(z) / T1 + RATIO * (z @ D) / T2,

followed by a softmax. `net` has `DEPTH` hidden layers of `HIDDEN` units
(ReLU, dropout `DROPOUT`) and a linear output layer without intercept, with
the default PyTorch initialisation. `D` holds the distribution weights of the
segment coordinates of the fitting rows (one row per coordinate, one column
per class), centred by the mean of all entries and divided by their range
(`distribution_matrix`). It is never trained. `T1` and `T2` are the standard
deviations of the two terms on the fitting rows before training, with dropout
switched on, and are at least 0.001; with `RATIO = 1` the two terms therefore
enter on the same scale. The loss is the cross-entropy. There are no class
weights, no resampling and no class bias.

## C. Two-stage self-distillation (`fit_two_stage`)

Every network runs both stages on its own.

Stage 1 is a stratified `N_FOLD`-fold cross-validation inside the training
fold. The teachers have the structure of the student, choose their own cut
points, scale and `D`, and use the original labels. After every epoch the
parameters are averaged (see below) and the macro-F1 of the held-out part is
computed with the averaged parameters; a teacher stops after `ES_PATIENCE`
epochs without a strict improvement (at most `ES_MAX_EP` epochs) and goes back
to its best epoch. The three validation curves are cut to the shortest length
and averaged; the epoch of the maximum (the earliest one if tied) is `E*`. The
teachers predict their held-out rows, which gives out-of-fold probabilities
`Q` for every training row.

Stage 2 trains the student on the whole training fold for
`max(1, round(MULT * E*))` epochs (Python `round`, which maps half-integers to
the nearest even integer). Its target is

    (1 - ALPHA) * onehot(y_i) + ALPHA * q_i**SHARP / sum over l of q_il**SHARP.

The parameters are averaged after every epoch with decay `EMA_DECAY` (zero
initialisation, bias-corrected), and the averaged parameters are delivered.
Optimiser AdamW with learning rate `LR` and weight decay `WD`, no schedule;
the batch size is the largest power of two not above `n / 16`, clipped to
[32, 1024] and capped by `n` (`batch_size`).

## Ensemble (`fit_dasde_net`)

`N_NET` networks are trained independently, network `j = 0, 1, ...` with the
seed `seed + SEED_STEP * j` and its own teachers and `E*`. The seed sets the
inner folds, the initialisation, the dropout and the order of the batches.
The cut points, the scale, `D` and `T2` of the students are the same, because
they are computed from the whole training fold without random numbers. The
prediction is the mean of the class probabilities of the students, as in deep
ensembles (Lakshminarayanan et al., 2017); the teachers are not used for
prediction.

## Weights (`dasde_net_weights.py`)

The weights read the trained model; they take no part in training and do not
change `predict_proba`. Labels are not used. All weights are class-centred
scores: for every coordinate they sum to 0 over the classes, positive values
support the class, and for two classes the two weights are exact negatives of
each other.

* **Weights of a single case** (`case_weights`). For one case the on/off
  pattern of the hidden units is fixed, so every network is linear in `z`.
  The average of these linear functions over the networks plus the branch
  gives the weights and an intercept of this case. They reproduce the mean
  score of the networks exactly up to rounding (`err_max`). The mean score is
  not the logarithm of the mean probability, but its highest class is almost
  always the predicted class.
* **One table for the whole model** (`matched_table`). A table with one weight
  per coordinate and class and one intercept per class gives probabilities by
  a softmax. The table is the one closest to the model: it minimises the mean
  KL divergence from the model's probabilities to those of the table on
  synthetic rows, plus `LAM / 2` times the squared distance to an anchor. The
  anchor is the mean of the case weights over the training rows; cells with
  little support stay near it, so no cell is empty. Each of the
  `min(SYN_PER_ROW * n, SYN_MAX)` synthetic rows mixes two training rows:
  every feature is taken from the second row with a probability drawn between
  0 and `MIX`. The problem is convex and is solved with L-BFGS-B from the
  anchor (at most `MAX_ITER` iterations). The result is an approximation of
  the model that is matched to its predictions (model-matched weights), not a
  set of its parameters, and should be reported together with its agreement
  with the model (`agreement`). It does not describe causes.
* **Reading the table.** `segment_weights` gives the change of the scores for
  crossing a whole segment upwards; `feature_scores` the contribution of each
  feature to the score of a case relative to a reference case; `value_table`
  the mean of these contributions over the cases of a table row. For a
  presence feature the table entry is exactly the score of "present" minus
  that of "absent".
* **Reference case.** Presence features absent, continuous features at the
  training median, categorical features at the training mode; missing-value
  markers are left out of these statistics.
* **Table rows** (`cut_order`, `value_rows`). Features with at most
  `MAX_LEVELS` distinct values are listed value by value; the others are cut
  at the first `N_CUTS` cut points accepted by component A; a missing-value
  marker gets its own row. `top_weights` ranks the rows of each class by
  absolute value.

## Tests

`test_dasde_net_weights.py` (9 tests) runs on synthetic data on a CPU in well
under a minute, either as a script
(`python dasde_net/test_dasde_net_weights.py`) or with pytest.
