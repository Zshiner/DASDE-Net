# piwei_syndrome: TCM syndrome differentiation of spleen-stomach diseases

969 case records, 271 features, five syndromes (single label). The data set is
not one of the 23 benchmark data sets in `data/singlelabel/`.

| File | Content |
|---|---|
| `data.json` | The released data set: `feature_names`, `label_names`, `train_samples`, `test_samples` (each sample `{"features": [...], "labels": [one-hot]}`), `task_type` `multi_class`. SHA-256 `0ce30b2951266a33ccd4586a6d605b8c5bed35465ca8b9db577d1e7e64393ca8` |
| `raw.npz`, `folds.npz` | Feature matrix, labels and the 30 fixed splits, in the format of `data/singlelabel/`; rebuilt from `data.json` by `data/tcm/build_piwei.py` |
| `feature_names.json`, `label_names.json` | Column and class names of `raw.npz` (Chinese, as in `data.json`) |
| `names_en.json` | English names of the five classes and of the features cited in the paper or used in the expert rating |
| `construction.json` | Source counts and filter settings of the construction |

## Classes

`y` follows the order of `label_names`:

| y | Syndrome | English | Cases |
|---|---|---|---|
| 0 | 脾胃虚弱证 | Spleen-stomach weakness | 355 |
| 1 | 肝胃不和证 | Liver-stomach disharmony | 305 |
| 2 | 脾胃湿热证 | Spleen-stomach dampness-heat | 138 |
| 3 | 脾胃虚寒证 | Spleen-stomach deficiency-cold | 105 |
| 4 | 胃阴虚证 | Stomach yin deficiency | 66 |

## Features

* Column 0, 年龄 (age): years; -1 when not recorded (33 cases). 39 cases
  are children younger than 14 years, 32 of them aged 6 or younger.
* Column 1, 性别 (sex): 1 male, 0 female; -1 when not recorded (14 cases).
* Column 2, 病程 (disease duration): 1 under one month, 2 one to under six
  months, 3 six months to under five years, 4 five years or more; -1 when not
  recorded (134 cases).
* Columns 3 to 270: presence (1) or absence (0) of a standard symptom (prefix
  症状), tongue finding (舌) or pulse finding (脉) recorded in at least five
  cases. A finding not mentioned in the record counts as absent. Some
  features combine a main symptom with a qualifier, written with ＋.

The value -1 is kept as recorded and is given to every model unchanged.

## Construction

* Source: case records of the Ancient and Modern Medical Record Cloud
  Platform whose title, disease fields or diagnostic sentence name a
  spleen-stomach disease
  (epigastric pain, stuffiness, gastritis, functional dyspepsia, diarrhea,
  constipation, vomiting, abdominal pain, acid regurgitation, hiccup, peptic
  ulcer, colitis and related terms).
* Label: the syndrome recorded by the case author in the text (866 cases) or,
  where the text gives none, in the syndrome field (103 cases), mapped to the
  syndrome terms of GB/T 16751.2-2021; a compound syndrome takes its
  first-named syndrome. Other syndromes of the disease group were not
  included because of small support or strong overlap with these five.
* Symptoms: the description of the first visit was split into phrases and
  each phrase was normalized to standard symptom terms. Phrases covered by the
  symptom rules of a TCM clinical terminology standardization
  platform were mapped directly; the others were written as standard symptoms
  by a large language model following the
  platform's element library and formats, and every result passed the
  platform's format parser. Negated findings, laboratory
  values and measurements are not features.
* Deduplication: near-identical case texts and identical feature vectors
  were kept once.
* Label-noise filter: cases whose recorded syndrome disagreed with their
  symptoms were removed by confident learning (Northcutt et al., 2021).

`construction.json` lists the source counts and the filter settings.

## Splits

Rows are the 775 `train_samples` followed by the 194 `test_samples` of
`data.json`; that division is not used. The experiments use the 30 splits of
`folds.npz`: stratified 3-fold cross-validation with seeds 0 to 9, built with
the rule of the benchmark folds (`build_piwei.py`).

## Expert rating of weight directions (`expert/`)

Three TCM clinicians (two attending physicians and one associate professor)
rated 60 items of the form "syndrome | finding | direction" from 1 (clearly
contradicts the pathomechanism) to 5 (fully consistent). None of them took
part in model development or data cleaning. The questionnaire showed neither
weights nor the origin of an item. The items were drawn from the weight table
of an earlier version of the model (`source_weight_table.csv`) and were not
drawn again for DASDE-Net, whose weight table is
`outputs/tcm_weights/piwei_weight_table.csv`:

* 40 target items: per syndrome the five largest positive and the three
  largest negative weights of the source table, with their own direction;
* 10 flipped controls: per syndrome the positive weights ranked sixth and
  seventh, shown with the opposite direction;
* 10 low-weight controls: per syndrome two findings recorded in at least 10
  cases whose absolute weights are among the lowest 30% of those findings,
  direction assigned at random.

| File | Content |
|---|---|
| `questionnaire.csv` | The 60 items as sent to the raters: item number, syndrome, finding, direction shown (`支持该证` supports, `不支持该证` opposes), empty score and note columns. The header of the direction column reads `模型给出的方向` (direction given by the model) for every item, controls included; the raters were told that controls were included |
| `item_key.csv` | Per item: origin (`top正向` target positive, `top负向` target negative, `翻转对照` flipped control, `低权值对照` low-weight control), weight and rank in the source table, and the random seed of the item order |
| `source_weight_table.csv` | The weight table of the earlier model version from which the items were drawn: 549 rows (one per feature value), the number of cases and one weight (log-odds) per syndrome |
| `ratings_r1.csv`, `ratings_r2.csv`, `ratings_r3.csv` | The returned questionnaires with the scores (1 to 5) and the raters' notes, identified by rater code only |

`analysis/expert.py` scores the ratings, checks that the rules above applied
to the source table give exactly the target items and the flipped controls
(the low-weight controls were drawn at random under their rule), and
compares the rated
directions with the weights of DASDE-Net; the English names of the findings
are in `names_en.json`.

## License

The case records come from the Ancient and Modern Medical Record Cloud
Platform; the terms of the platform permit the release of derived data. The released
records hold only age, sex, disease duration, the findings and the
recorded syndrome, without the case texts. The data set is part of the Materials of `LICENSE`:
research use only, no redistribution, and no attempt to identify a
patient or a physician.
