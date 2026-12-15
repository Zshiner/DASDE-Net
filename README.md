# DASDE-Net reproduction package

Code, data splits, per-split results and analysis scripts for the paper
*A distribution-aware self-distilled ensemble network for small-sample
imbalanced tabular classification with application to traditional Chinese
medicine syndrome differentiation* (citation to be added
on publication).
Every number in the paper's text and tables is recomputed from the per-split
results by the scripts in `analysis/`, and `outputs/paper_number_ledger.csv`
records the source file, row and column of each one.

## Contents

| Folder | What it holds |
|---|---|
| `dasde_net/` | Reference implementation of DASDE-Net (`dasde_net.py`), its weights (`dasde_net_weights.py`: exact weights of single cases and the model-matched weight table), unit tests, and `METHOD.md` |
| `data/` | The 23 OpenML data sets as encoded feature matrices and labels (`singlelabel/<name>/raw.npz`) with their fixed splits (`folds.npz`, 10 seeds x 3 outer folds = 30 splits per data set, 690 in total), `datasets.csv`, and `build_raw.py`, which rebuilds every `raw.npz` from OpenML; the TCM data set in `tcm/piwei_syndrome/` (released `data.json`, `raw.npz`, `folds.npz` with 30 splits, data card) with `tcm/build_piwei.py`, and the expert rating of weight directions in `tcm/piwei_syndrome/expert/` (questionnaire, item key, the weight table from which the items were drawn, anonymized ratings) |
| `results/` | Per-split results of every run in the paper: `main/` (DASDE-Net and the 20 baselines), `ablation/` (18 component variants), `controls/` (logit adjustment), `parameters/` (31 one-dimensional variants, including the number of networks), `class_weight/`, `prior_correction/` (foundation models with and without the class-prior correction), `operating_point/` (every model with a class-prior correction whose strength is chosen on inner folds), `weights/` (agreement of the weight tables), `efficiency/`, saved predictions in `preds/` (class probabilities of the foundation models in `preds/fm_rerun/`), and `tcm/` (DASDE-Net and the 20 baselines on the TCM data set, with the DASDE-Net predictions, the foundation-model probabilities, and in `prior_correction/` the metrics of the runs that stored them) |
| `analysis/` | Statistics, tables, figures, the weight case studies, and the paper-number pipeline |
| `outputs/` | What `analysis/` writes: `stats/`, `tables/`, `figures/`, `weights/`, `tcm_weights/`, `number_registry.csv`, `paper_number_ledger.csv` |
| `experiments/` | `gen_variants.py`, which writes every model variant, the runner `run_splits.py`, the weight-table runs, the class-weighted baselines, the prior correction, the operating-point comparison and the timing run |
| `baselines/` | Runners of the baselines; `CARDS.md` lists every search space and fixed setting, and `gpu_envs/` the packages of each GPU environment |

## Quick start

```bash
pip install -r requirements.txt
python analysis/run_all.py             # statistics, tables and figures, about 2 min
python analysis/run_all.py --weights   # also re-runs the weight case studies
```

With the manuscript source (`main_en.tex`, `title_page_en.tex` and `refs.bib`, not part of this package) in `<paper_dir>`:

```bash
python analysis/sync_paper.py <paper_dir>    # the tables it reads, figures, numbers_en.tex
python analysis/check_paper.py <paper_dir>   # consistency checks, exit status 1 on failure
```

Unit tests of the weight code (CPU, well under a minute):

```bash
python dasde_net/test_dasde_net_weights.py
```

## Where each table and figure comes from

`analysis/run_all.py` runs the scripts below in order. Statistics are written
to `outputs/stats/` and table bodies to `outputs/tables/`. The manuscript reads
six of these tables under the same file names.

| Paper item | Script | Statistics | Output | Per-split inputs |
|---|---|---|---|---|
| Table 1, benchmark data sets | `make_tables.py` | `data/datasets.csv` | `tables/datasets_en.tex` | `data/singlelabel/*/raw.npz` |
| Table 2, overall performance with the split-level and dataset-level tests, average ranks and wins | `main_table.py` | `main_table.csv`, `main_ours_mean.csv`, `main_ranks.csv` | `tables/main_results_en.tex` | `results/main/` |
| Figure 2, critical difference diagram; Friedman and Nemenyi statistics | `stats_pack.py` | `friedman.csv`, `avg_rank.csv` | `figures/cd_macro_f1_en.pdf` | `results/main/` |
| Table 3, component ablations and joint removals | `ablation.py` | `ablation.csv` | `tables/ablation_en.tex` | `results/ablation/` |
| Table 4, operating points chosen on inner folds | `operating_point.py` | `operating_point.csv`, `operating_point_self.csv`, `operating_point_ranks.csv`, `operating_point_tau.csv`, `operating_point_repro.csv` | `tables/operating_point_en.tex` | `results/operating_point/`, `results/tcm/operating_point/` |
| Figure 3 and the numbers of the case studies | `weights_case.py` | `outputs/weights/summary.json` and tables | `weights/weights_case.pdf` | trains two models; `--plot-only` draws the figure from the stored tables |
| Table 5, TCM data set | `tcm.py`, `robustness.py` | `tcm_main.csv`, `tcm_ours.csv`, `tcm_rare_f1.csv`, `tcm_ranks.csv`, `tcm_classwise.csv`, `tcm_corrected.csv` | `tables/tcm_results_en.tex` | `results/tcm/` |
| Table 6 and the weights of the TCM case study | `tcm_weights_case.py` | `outputs/tcm_weights/summary.json` and tables | `tables/tcm_weights_en.tex` | trains one model |
| Expert rating of weight directions: text of Section 5.7 and the ratings in Table 6 | `expert.py` | `expert_items.csv`, `expert_groups.csv`, `expert_tests.csv`, `expert_kappa.csv`, `expert_syndromes.csv`, `expert_direction.csv`, `expert_coverage.csv` | `tables/tcm_weights_en.tex` | `data/tcm/piwei_syndrome/expert/`, `outputs/tcm_weights/` |
| Sensitivity analyses in the text of Sections 5.1, 5.2 and 5.7: the TCM data set with the corrected resampled t-test, rarest-class F1 at the dataset level, the NASA data sets left out, stratum means without their largest contributor, case counts of the TCM data set | `robustness.py` | `tcm_corrected.csv`, `perclass_rare_f1_ds.csv`, `nasa_excluded.csv`, `nasa_excluded_ranks.csv`, `lodo_ranks.csv`, `strata_without_top.csv`, `tcm_counts.json` | | `results/main/`, `results/tcm/`, `data/tcm/` |
| Numbers in the text | `paper_numbers.py` | all of the above and below | `numbers_en.tex`, `outputs/paper_number_ledger.csv` | |

Figure 1 (method overview) is a drawing and is not generated by this package.

The manuscript reports the analyses below in its text and cites them as
released statistics, as it does the sensitivity analyses of `robustness.py`
listed above. Their statistics are in `outputs/stats/`, and
`make_tables.py` writes each of them as a table in `outputs/tables/`; the
first lines of each table file state its columns and markers.

| Analysis | Script | Statistics | Table | Per-split inputs |
|---|---|---|---|---|
| Fixed settings | `make_tables.py` | constants of `dasde_net/*.py` | `constants_en.tex` | |
| Dataset-level comparisons (five metrics; balanced accuracy and weighted F1 in `main_table.csv`) | `main_table.py` | `main_table.csv` | `dataset_tests_en.tex` | `results/main/` |
| Recorded times | `efficiency.py` | `efficiency.csv`, `efficiency_summary.csv` | `efficiency_en.tex` | `results/efficiency/`, `sec` column of `results/main/baselines/` |
| Class balance and effect measures | `main_table.py`, `perclass.py`, `stats_pack.py` | `main_table.csv`, `perclass_rare_f1.csv`, `effect_size.csv`, `main_ranks.csv` | `class_balance_en.tex` | `results/main/`, `results/preds/dasde_net.npz`, `results/preds/catboost_ilpd.npz` |
| Stratified comparisons | `strata.py` | `strata.csv` | `strata_en.tex` | `results/main/` |
| Class-specific ablation differences | `perclass.py` | `perclass_bucket_recall.csv`, `perclass_rare_f1_ablation.csv` | `classwise_ablation_en.tex` | `results/ablation/`, `results/main/` |
| Interactions, number of networks and logit adjustment | `interaction.py`, `parameters.py`, `controls.py` | `interaction.csv`, `parameters.csv`, `controls.csv` | `interaction_en.tex` | `results/ablation/`, `results/parameters/`, `results/controls/` |
| Parameter sensitivity | `parameters.py` | `parameters.csv`, `parameters_plateau.csv`, `parameters_threshold.csv` | `parameters_en.tex` | `results/parameters/` |
| Class-weighted baselines and prior-corrected foundation models | `class_weight.py`, `prior_correction.py` | `class_weight.csv`, `class_weight_xgb_binary.csv`, `prior_correction.csv` | `classweight_en.tex` | `results/class_weight/`, `results/prior_correction/`, `results/main/` |
| Agreement of the weight tables with the model | `weight_tables.py` | `weight_tables.csv`, `weight_tables_ds.csv`, `weight_tables_vs.csv`, `weight_tables_tcm_vs.csv`, `weight_candidates.csv`, `weight_cases.csv` | `weight_tables_en.tex` | `results/weights/` |

## Using DASDE-Net on other data

```python
import sys
import numpy as np
sys.path.insert(0, "dasde_net")
from dasde_net import fit_dasde_net
import dasde_net_weights as dw

tr = np.arange(len(y))                   # indices of the training rows
model = fit_dasde_net(X, y, tr, seed=0)   # one fixed configuration
proba = model.predict_proba(X_new)       # columns follow model.classes_

case = dw.case_weights(model, X_new)     # exact weights of single cases
case["W"], case["b"]                     # (N, coordinates, classes), (N, classes)
case["err_max"]                          # largest reconstruction error

table = dw.matched_table(model, X[tr], seed=0)   # one table for the model
dw.agreement(proba, table.proba(X_new))          # report it with the table
table.segment_weights()                  # score change per segment and class

ref = np.median(X[tr], axis=0)           # reference case, continuous features
table.feature_scores(X_new, ref)         # (N, features, classes), relative to ref
```

`X` is a numeric array (categorical features already encoded) without missing values: impute them beforehand or code a not-recorded value as a number, as the TCM data do with -1. See
`dasde_net/METHOD.md` for the definitions and for the reference case of
categorical and presence features, and `analysis/weights_case.py` for a
complete example that builds the weight table, the segment table and the top
weights per class. The weight table approximates the model; report it
together with its agreement with the model.

## Re-running the experiments

Run the runners from the package root. Runs are resumable, and each split is
fitted in one single-threaded process; `--jobs` sets the number of processes
and `--shard` splits the tasks over several jobs.

| Experiment | Runner | Model files |
|---|---|---|
| Main run of DASDE-Net | `experiments/run_splits.py` | `dasde_net/dasde_net.py` |
| Selected splits against the released results | `experiments/reproduce_splits.py` | `dasde_net/dasde_net.py` |
| Component ablations | `experiments/run_splits.py` | `experiments/ablation/*.py` |
| Logit adjustment | `experiments/run_splits.py` | `experiments/controls/*.py` |
| Parameter study and number of networks | `experiments/run_splits.py` | `experiments/parameters/*.py` |
| Weight tables | `experiments/weights/run_weight_tables.py` | `dasde_net/*.py` |
| Class-weighted baselines | `experiments/class_weight/class_weight_tpe.py` | |
| Prior correction of the foundation models | `experiments/prior_correction/prior_correct.py` | `results/preds/fm_rerun/` |
| Operating points chosen on inner folds | `experiments/operating_point/op_probs.py`, `experiments/operating_point/op_select.py` | `baselines/*.py`, `dasde_net/dasde_net.py`, `results/preds/` |
| Timing of DASDE-Net | `experiments/efficiency/eff_time.py` | `dasde_net/dasde_net.py` |

`experiments/gen_variants.py` writes all 52 variants from
`dasde_net/dasde_net.py`. Each variant is a standalone copy in which only the
part under study is changed; every replacement has to match exactly once, and
the first lines of the file state the change. For example:

```bash
python experiments/run_splits.py --models dasde_net/dasde_net.py --out main.csv --preds preds
python experiments/run_splits.py --models experiments/ablation/*.py --out ablation.csv
python experiments/reproduce_splits.py thyroid-new:0 hepatitis:0
```

Each result file in `results/` has one row per model and split.

The TCM data set is run with the same runners on `data/tcm`:

```bash
python experiments/run_splits.py --models dasde_net/dasde_net.py \
    --data data/tcm --sets piwei_syndrome --out tcm.csv --preds preds_tcm
python experiments/weights/run_weight_tables.py \
    --data data/tcm --sets piwei_syndrome --out tables_tcm.csv
python baselines/classical_tpe.py --data-root data/tcm --arms <arm> --nparts 1
python baselines/ebm_default.py --data-root data/tcm
python baselines/realmlp_tpe.py --data-root data/tcm
python baselines/foundation_models.py --arm <arm> --data-root data/tcm
python baselines/new_baselines.py --arm <arm> --data-root data/tcm
python analysis/tcm_weights_case.py
```

The comparison at operating points chosen on inner folds refits each model
with the settings of its main run on the three inner folds of every outer
training fold (the folds of the hyperparameter search) and, where the main
run did not store test probabilities, on the outer training fold.
`op_probs.py` writes these probabilities (one task per fit; DASDE-Net,
conventional baselines, EBM and RealMLP on CPU, TabPack and the foundation
models on a GPU with the runner `baselines/new_baselines.py`), and
`op_select.py` chooses the correction strength and writes
`results/operating_point/<arm>.csv`:

```bash
python experiments/operating_point/op_probs.py --arm xgboost --out op_probs --jobs 32
python experiments/operating_point/op_select.py --arm xgboost --probs op_probs
python experiments/operating_point/op_probs.py --arm xgboost --data data/tcm --out op_probs
python experiments/operating_point/op_select.py --arm xgboost --probs op_probs --data data/tcm
```

Each row of `results/operating_point/<arm>.csv` (and
`results/tcm/operating_point/<arm>.csv`) is one split: the chosen `tau`, the
mean inner macro-F1 at it (`inner_best`) and at tau = 0 (`inner_t0`), the
inner macro-F1 at each of the 17 values of tau (`inner_curve`, joined by
semicolons), the test metrics at the chosen tau and, with the suffix `_t0`, at
tau = 0. SVM has no class probabilities and has no file. For TabDPT v1.2 the
comparison uses the probabilities of `predict_proba` (a single pass; see
Notes on provenance).

`baselines/classical_tpe.py` (arms chosen with `--arms`) runs the searched
conventional baselines and NaiveBayes, `baselines/catboost_parallel.py` the
CatBoost splits of soybean (see below), `baselines/ebm_default.py` EBM,
`baselines/realmlp_tpe.py` RealMLP, `baselines/foundation_models.py` the
tabular foundation models TabPFN-3, TabICLv2 and TabDPT v1.2 on a GPU, and
`baselines/new_baselines.py` TabPFN-3.5, Kumo-Tabular and TabPack on a GPU,
together with the runs of TabPFN-3, TabICLv2 and TabDPT v1.2 that store the
class probabilities used by the prior correction (checkpoints listed in
`baselines/CARDS.md`, not included; place them under `baselines/weights/`
with the file names given in the runners). All of them write one
row per split with the columns of `results/main/baselines/<arm>.csv`.
The training time of DASDE-Net and the recorded times of all models are in
`outputs/stats/efficiency.csv`, summarised on the 69 splits of seed 0 on
which DASDE-Net was timed (the statistics of the baselines over all their
timed splits, 690 except for TabPack, TabPFN-3.5 and Kumo-Tabular, are in
the columns ending in `_all`). The times of TabPack, TabPFN-3.5 and
Kumo-Tabular on these 69 splits are in
`results/efficiency/new_baselines_timing/`.

## Environment and determinism

All runs of DASDE-Net and its variants, including the weight case studies, ran
on Linux (AMD EPYC 9755) with Python 3.12.13, numpy 2.4.4, scipy 1.17.1,
pandas 3.0.2, scikit-learn 1.8.0 and torch 2.12.1 (CPU), the versions pinned
in `requirements.txt`. Other library versions or processors change
floating-point rounding, which can move an early-stopping epoch and with it
the trained network. The statistics in `analysis/` read the stored per-split
results and do not depend on this.

The searched baselines depend on the Optuna version as well, because the TPE
trajectory changes between releases. RandomForest, ExtraTrees, DecisionTree,
GradientBoosting, AdaBoost, kNN, LogisticRegression, SVM, NaiveBayes,
LightGBM and XGBoost were run with `baselines/classical_tpe.py` and the
versions pinned in `requirements-baselines.txt` (optuna 4.8.0, scikit-learn
1.8.0, xgboost 3.2.0, lightgbm 4.6.0, on top of `requirements.txt`).
CatBoost ran in its own environment, pinned in `requirements-catboost.txt`
(numpy 2.4.6, scikit-learn 1.9.0, optuna 4.9.0, catboost 1.2.10), with
`baselines/classical_tpe.py` and, for 24 soybean splits,
`baselines/catboost_parallel.py` (see Notes on provenance). EBM and RealMLP were run with the versions of
`requirements-baselines.txt` as well, with `baselines/ebm_default.py`
(interpret-core 0.7.8) and `baselines/realmlp_tpe.py` (pytabkit 1.7.3).

The TCM data set ran in the same environments, with one exception: EBM ran
with Python 3.13.13 and interpret-core 0.7.8. The foundation models ran on a
GPU with the checkpoints of `baselines/CARDS.md` and tabpfn 8.0.8, tabicl
2.1.1 and tabdpt 1.2.0. For the benchmark runs of TabPFN-3 and TabICLv2 in
`results/main/`, the tabpfn and tabicl package versions were not recorded;
the runs that stored their probabilities used the versions below.

`baselines/new_baselines.py` ran on an NVIDIA H20 GPU with Python 3.12.3,
torch 2.15.0, numpy 2.5.5 and scikit-learn 1.8.0, one environment per
package: tabpfn 10.3.0 (TabPFN-3.5), structured-data-models 0.3.0
(Kumo-Tabular), tabpackage 0.0.2.dev0 (TabPack), and tabpfn 8.0.8, tabicl
2.1.1 and tabdpt 1.2.0 for the probability-storing runs of TabPFN-3, TabICLv2
and TabDPT v1.2, on the benchmark and the TCM data set, and for the times in
`results/efficiency/new_baselines_timing/`. The output of `pip freeze` for
each of these environments is in `baselines/gpu_envs/`. The TCM case study
(`outputs/tcm_weights/`) ran in the environment of the main experiment; its
versions are in its `summary.json`.

The refits of the operating-point comparison (`op_probs.py`) ran in the
environments of the corresponding runs: DASDE-Net, RealMLP and the
`classical_tpe.py` arms with the versions of `requirements.txt` and
`requirements-baselines.txt`, CatBoost with those of
`requirements-catboost.txt`, EBM with Python 3.13.13 and interpret-core 0.7.8,
and TabPack and the foundation models on the NVIDIA H20 GPU in the
environments of `baselines/gpu_envs/`.

## Notes on provenance

* `data/build_raw.py` rebuilds all 23 `raw.npz` files from the original
  OpenML ARFF files: `python data/build_raw.py --out <dir> --datasets
  data/datasets.csv --check data/singlelabel` (network access, numpy and
  pandas). It checks every download against the md5 published by OpenML and
  documents the encoding rules in its docstring. Numeric fields are read with
  a port of the float converter of pandas 3.0 and earlier, with which the
  files were made; pandas 3.1 rounds some long decimal strings differently.
  Missing numeric values (only in hepatitis, dermatology and cleveland) were
  filled with the column median over the whole data set before splitting;
  missing nominal values are a category of their own.
* Design choices of DASDE-Net were informed by outer-test scores obtained
  during development, so the reported scores can be optimistic; the paper
  discusses this as a limitation.
* The settings of the weight table (`kl_syn25_0.01` in the result files,
  `dasde_net_weights.matched_table`) were chosen on the test folds of seeds 0
  to 4 of the 23 data sets, by the rule stated in
  `experiments/weights/run_weight_tables.py`; `analysis/weight_tables.py`
  repeats the choice. Seeds 5 to 9 and the TCM data set took no part in it.
* The 23 data sets are not an exhaustive sample of the OpenML data sets with
  fewer than 2500 samples and an imbalance ratio of at least two; the
  conclusions of the paper are restricted to them.
* The TCM data set is not one of the 23 benchmark data sets. Its
  construction, including the symptom normalization, is described in
  `data/tcm/piwei_syndrome/README.md`, with the source counts and filter
  settings in `construction.json`.
* The items of the expert rating were drawn from the weight table of an
  earlier version of the model, which is included as
  `data/tcm/piwei_syndrome/expert/source_weight_table.csv`. They were not
  drawn again for DASDE-Net. `analysis/expert.py` compares both weight tables
  and lists which weights of DASDE-Net the ratings cover.
* XGBoost, LightGBM, CatBoost and the scikit-learn tree ensembles search
  their number of trees as part of the space and use no early stopping.
* SVM fits use `max_iter=200000`, a cap on non-converging configurations
  that applies to every trial and to the refit.
* The 24 CatBoost soybean splits listed in
  `baselines/catboost_parallel_splits.csv` were run with
  `baselines/catboost_parallel.py`, which follows the CatBoost path of
  `classical_tpe.py` but fits the three inner folds of each trial in parallel
  processes, with eight CatBoost threads per fit. For these 24 splits the
  `sec` column holds the CPU time of all threads;
  `results/efficiency/catboost_threads.csv` lists their CPU and wall times.
* `baselines/make_cards.py` writes `baselines/CARDS.md` from the code of the
  runners and checks that every recorded hyperparameter value of the searched
  baselines lies in its search space.
* EBM ran at the defaults of the interpret library and Gaussian NaiveBayes at
  the defaults of scikit-learn, without search. The `sec` column of
  `ebm.csv` holds the time of one default fit per split in a single-threaded
  process.
* RealMLP was run with `baselines/realmlp_tpe.py`, which follows
  `classical_tpe.py` (the same splits, sampler seeds, inner folds, objective
  and refit) with pytabkit 1.7.3 on one CPU core per split, over the search
  space of Holzmueller et al. (2024) listed in `baselines/CARDS.md`. The
  model keeps its own preprocessing and its best epoch on an internal
  validation split.
* G-mean is the geometric mean of the class recalls, each floored at 1e-12
  (`run_splits.py`, `ext_metrics`), so a class with zero recall gives a small
  positive G-mean rather than zero. AUPRC is the average precision of
  scikit-learn.
* SVM has no probability output; its AUROC and AUPRC use the
  `decision_function` scores (`ext_metrics` in `classical_tpe.py` and
  `class_weight_tpe.py`: the score of the second class on binary sets, one
  column per class otherwise, macro average over the classes present in the
  test fold).
* The class-wise F1 values of the baselines (`pc_f1` column) are stored with
  four decimals, in sorted label order. `results/preds/catboost_ilpd.npz`
  holds the CatBoost test predictions on ilpd; `analysis/perclass.py` uses
  them only to check that order.
* The params column of the foundation-model result files holds the run tag
  written by `baselines/foundation_models.py` (`v3_default`, `packaged`,
  `v1.2_proba_fix`). The TabDPT rows come from the tabdpt 1.2.0 package and
  the checkpoint listed in `baselines/CARDS.md`; its classifier has no
  `classes_` attribute, so the runner takes the class order from the sorted
  training labels, the predicted labels from `predict` (eight ensemble
  passes by default) and the probabilities from `predict_proba` (a single
  pass).
* For the eleven `classical_tpe.py` arms listed under Environment and
  determinism, the `sec` column is the wall time of one split (search, refit
  and scoring) in a single-threaded process with the libraries already
  loaded, measured on cluster nodes (AMD EPYC 9755) at 0.1 s resolution;
  NaiveBayes, which fits once, takes at most 0.1 s per split. EBM and RealMLP
  also ran one single-threaded process per split. The CatBoost times are
  single-threaded wall times from `classical_tpe.py` as well, except the 24
  soybean splits above.
* The `E` column of the DASDE-Net result files holds the E* of the networks,
  joined by semicolons (ten values unless a variant changes the number of
  networks). The columns `pc_n`, `pc_tp` and `pc_pred` hold, per class in
  sorted label order, the number of test rows, of correct predictions and of
  predictions; class-wise recall and F1 follow from them.
* The class probabilities in `results/preds/dasde_net.npz` are the means over
  the networks in double precision. `run_splits.py` normalises them in that
  precision before it computes AUROC and AUPRC.
* The timing run (`experiments/efficiency/eff_time.py`) used one
  single-threaded process per core on a shared cluster node (AMD EPYC 9755),
  with the libraries loaded before the timing starts.

## License and citation

The code, the TCM data set, the splits, the result files and the outputs
are released under the research-use license in `LICENSE`, which does not
permit redistribution. The OpenML data sets, the third-party libraries and
the pretrained checkpoints keep their own licenses. The citation will be
added on publication.
