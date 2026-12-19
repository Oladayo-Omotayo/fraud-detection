# Credit-Card Fraud Detection: Catching Fraud Without Drowning in False Alarms

**Author:** Oladayo Omotayo — MSc Data Science, University of Aberdeen

## The problem, in plain English

A bank or payment company sees hundreds of thousands of card payments, and
almost all of them are genuine. In the data used here, only **492 of 284,807
payments (0.17% — roughly 1 in 580) were fraud**. That rarity is the whole
challenge:

- A system that simply says "everything is fine" is right 99.83% of the
  time — and catches **zero** fraud. Accuracy is therefore a meaningless
  score for this problem.
- A system that is too eager raises so many false alarms that staff waste
  their time checking genuine customers, and good payments get blocked.
- A system that is too cautious lets fraud through, and the bank (or the
  customer) loses money.

So the real question is not "can we build a model?" but **"at what alert
level do we catch most fraud while keeping false alarms at a level the
business can handle — and what does each choice cost?"** That is what this
project measures.

## The data

Real, anonymised European credit-card transactions from September 2013
(two days of payments), collected in a research collaboration between
Worldline and the Machine Learning Group of the Université Libre de
Bruxelles (ULB). For confidentiality, the original transaction details were
transformed into 28 anonymised numeric components (`V1`–`V28`); only the
transaction `Amount` is in its original form. The data were downloaded
from **OpenML (dataset 1597, "creditcard")**, where the licence is listed
as **Public**; no data files are stored in this repository — a download
script fetches them (see [How to run](#how-to-run)). Full citation in
[Data source and licence](#data-source-and-licence).

## How the work was done

![Workflow](figures/workflow.svg)

1. **Downloaded and checked the data** — 284,807 payments, 492 fraud
   (0.17%), no missing values. Fraudulent payments had a *lower* typical
   amount (median 9.25 vs 22.00) but a *higher* average (122.21 vs 88.29),
   so amount alone cannot separate fraud from genuine spending.
2. **Split the data fairly** into three parts — 60% to train on, 20% to
   tune the alert level, 20% kept aside as a final test the models never
   saw during training or tuning. Each part keeps the same 0.17% fraud
   rate, so the test reflects real conditions.
3. **Trained four different approaches** — from a simple, transparent
   model (logistic regression) to more powerful ones (random forest,
   gradient boosting), plus an "anomaly detector" (isolation forest) that
   learns what normal payments look like without ever being shown labelled
   fraud. This shows what each level of complexity buys.
4. **Set the alert level on the tuning data only**, balancing fraud caught
   against false alarms — never peeking at the final test to choose it.
5. **Tested once on the held-out payments** (56,962 payments, 98 of them
   fraud) and counted exactly what would have happened: fraud caught,
   fraud missed, and genuine customers wrongly flagged.
6. **Priced the trade-off**: what happens to total cost if a missed fraud
   is treated as 20×, or 100×, as costly as one false alarm.

## What was found

On the final held-out test set:

- **The random forest performed best.** At its chosen alert level it
  raised **96 alerts: 82 were real fraud and only 14 were false alarms** —
  it caught **84% of all fraud (82 of 98)** while about **85% of its
  alerts were genuine fraud**. That is roughly **17 alerts per 10,000
  payments** for a review team to check.
- **Simpler models caught a similar share of fraud but with more false
  alarms.** Logistic regression also caught 82 of 98 frauds, but needed 30
  false alarms to do it (vs 14). Gradient boosting caught 79 with 21 false
  alarms.
- **The anomaly detector, which never sees labelled fraud, was far
  weaker**: it caught 48% of fraud (47 of 98) at the cost of 147 false
  alarms. Unsupervised detection alone is not enough when labelled history
  exists — though it can still complement a supervised model for *new*
  fraud patterns.
- **Lowering the alert level catches a little more fraud at a steep
  price.** If a missed fraud is priced at 20× a false alarm, the
  cost-optimal alert level catches 87 of 98 frauds with 42 false alarms.
  Pricing a missed fraud at 100× pushes the alert level so low that it
  catches just **one more** fraud (88) while false alarms explode to 603.
  Beyond a point, extra sensitivity mostly buys noise.

![Class imbalance and transaction amounts](figures/class_imbalance.svg)

## What this means for a business decision

- **Deploy a supervised model (here, the random forest) as the primary
  screen**, and size the review team around its alert volume — about
  17 alerts per 10,000 payments at the balanced alert level, of which
  roughly 6 in 7 are real fraud.
- **Choose the alert level from your own costs, not from a default.**
  If investigating an alert is cheap and fraud losses are large, the
  20:1 setting (87 of 98 caught, 42 false alarms per ~57,000 payments)
  is attractive. But this analysis shows there is a hard ceiling:
  chasing the last few frauds multiplies false alarms many times over,
  which blocks genuine customers and burns analyst time. The right
  setting is a business decision informed by these numbers — the model
  supplies the trade-off curve, the business supplies the costs.
- **Do not judge a fraud system by accuracy.** "99.9% accurate" here is
  compatible with catching nothing. Judge it by fraud caught, false
  alarms raised, and the cost of both — the measures reported below.
- **Budget for monitoring.** Fraud patterns change; a model trained on
  two days of 2013 data is a demonstration of method, not a production
  system. In production this pipeline would be retrained and monitored
  continuously (it is plain scikit-learn, so it ports directly to a
  managed scoring service such as Azure Machine Learning).

---

## Technical detail

### Approach

- **Split:** stratified 60/20/20 train/validation/test
  (170,883 / 56,962 / 56,962 rows; 295 / 99 / 98 fraud cases),
  `random_state=42`. Thresholds are selected on validation only; test is
  used once for reporting.
- **Features:** `V1`–`V28` (PCA components) + `Amount` (29 features as
  returned by OpenML; `Time` is the dataset's row identifier and is not
  used as a feature). No missing values. 9,144 rows are exact duplicates
  on these features; they were kept, since identical anonymised rows can
  be genuine repeat transactions and removing them would distort the
  prevalence the evaluation depends on.
- **Models** (all handle imbalance via class weighting rather than
  resampling, so validation/test prevalence stays realistic):
  - Logistic regression — `StandardScaler` + `class_weight="balanced"`.
  - Random forest — 200 trees, `min_samples_leaf=2`,
    `class_weight="balanced_subsample"`.
  - Histogram gradient boosting — 300 iterations, learning rate 0.05,
    `class_weight="balanced"`.
  - Isolation forest — unsupervised, 200 trees, `max_samples=10,000`,
    contamination set to the training prevalence; score is
    `-decision_function`.
- **Metrics:** headline metric is **PR-AUC (average precision)**, whose
  random baseline equals the prevalence (0.0017) — unlike ROC-AUC, it
  does not flatter models under extreme imbalance. Precision, recall and
  F1 are reported at the validation-F1-optimal threshold, with full
  confusion matrices. Accuracy is shown only to demonstrate its
  uselessness (flagging nothing scores 99.83%).

### Results (held-out test set: 56,962 transactions, 98 fraud)

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | TP | FP | FN | Accuracy |
|---|---|---|---|---|---|---|---|---|---|
| **Random forest** | **0.858** | 0.962 | 0.854 | 0.837 | 0.845 | 82 | 14 | 16 | 0.9995 |
| Gradient boosting | 0.735 | 0.938 | 0.790 | 0.806 | 0.798 | 79 | 21 | 19 | 0.9993 |
| Logistic regression | 0.719 | 0.972 | 0.732 | 0.837 | 0.781 | 82 | 30 | 16 | 0.9992 |
| Isolation forest (unsupervised) | 0.238 | 0.960 | 0.242 | 0.480 | 0.322 | 47 | 147 | 51 | 0.9965 |
| Random / flag nothing | 0.0017 | 0.500 | — | 0.000 | 0.000 | 0 | 0 | 98 | 0.9983 |

Precision/recall/F1 use each model's validation-chosen threshold
(random forest: 0.250). Note logistic regression has the highest ROC-AUC
yet a much lower PR-AUC — a clear example of ROC-AUC overstating
performance when positives are 0.17% of the data. All numbers are from
the run of `src/train.py` and are saved in `results/metrics.json`.

![Precision-recall curves](figures/precision_recall_curves.svg)

![Threshold trade-off for the random forest](figures/threshold_tradeoff.svg)

![Confusion matrix](figures/confusion_matrix.svg)

### Threshold and cost analysis (random forest)

Thresholds below were chosen on the validation set to minimise
`FP + ratio × FN`, then applied to the test set. Costs are in units where
one false alarm = 1, per 10,000 transactions, computed from the test
confusion counts.

| Policy | Threshold | Fraud caught | False alarms | Precision | Recall | Cost / 10k @20:1 | Cost / 10k @100:1 |
|---|---|---|---|---|---|---|---|
| Flag nothing | — | 0 / 98 | 0 | — | 0.000 | 344.1 | 1,720.4 |
| Balanced (max F1 on validation) | 0.250 | 82 / 98 | 14 | 0.854 | 0.837 | 58.6 | 283.3 |
| Cost-optimal if FN:FP = 20:1 | 0.075 | 87 / 98 | 42 | 0.674 | 0.888 | **46.0** | 200.5 |
| Cost-optimal if FN:FP = 100:1 | 0.010 | 88 / 98 | 603 | 0.127 | 0.898 | 141.0 | **281.4** |

Two lessons: (1) any sensible threshold cuts expected cost by roughly
6–7× versus flagging nothing; (2) recall saturates around 0.89–0.90 for
this model — moving from the 20:1 to the 100:1 setting buys one extra
fraud for 561 extra false alarms. If the business truly prices a missed
fraud at 100× a false alarm, the binding constraint is model quality
(better features, more labelled fraud), not threshold choice. A richer
analysis would price each missed fraud by its `Amount` (example-dependent
costs) rather than a flat ratio.

![Random forest feature importance](figures/feature_importance.svg)

The strongest components are V14, V10, V4, V12 and V11. Because the
features are anonymised PCA components, this ranks components, not
interpretable business variables — impurity importance is also biased
toward high-variance features, so it is a diagnostic, not an explanation.

### Data source and licence

- **Source:** OpenML dataset 1597 ("creditcard"), fetched with
  scikit-learn's `fetch_openml(data_id=1597)` — no account or API key
  needed. This is the same underlying data as the Kaggle "Credit Card
  Fraud Detection" set, obtained from OpenML to avoid Kaggle
  authentication.
- **Licence:** listed as **Public** in the OpenML dataset metadata.
  Data are **not** redistributed in this repository; `data/` is
  gitignored and the download script fetches a local copy.
- **Origin and citation:** transactions by European cardholders,
  September 2013, collected during a research collaboration between
  Worldline and the Machine Learning Group (mlg.ulb.ac.be) of ULB
  (Université Libre de Bruxelles). Please cite: Andrea Dal Pozzolo,
  Olivier Caelen, Reid A. Johnson and Gianluca Bontempi, "Calibrating
  Probability with Undersampling for Unbalanced Classification",
  *Symposium on Computational Intelligence and Data Mining (CIDM)*,
  IEEE, 2015.

### How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/download_data.py   # optional: fetch + cache data under data/
python src/train.py           # end-to-end: EDA, training, figures, metrics
```

`src/train.py` downloads the data itself if the cache is empty, then
writes the SVG figures to `figures/` and every reported number to
`results/metrics.json`. First run needs internet access for the ~66 MB
OpenML download; later runs use the local cache.

### Repository structure

```
├── README.md
├── requirements.txt
├── .gitignore            # data/ and model artefacts are never committed
├── figures/              # SVG figures embedded above
├── results/
│   └── metrics.json      # all reported numbers from the actual run
└── src/
    ├── download_data.py  # fetch OpenML 1597 into data/ (gitignored)
    └── train.py          # EDA, model comparison, threshold/cost analysis
```

### Limitations

- **Two days, one portfolio, 2013.** Fraud behaviour, products and
  controls have moved on; performance here demonstrates method, not
  present-day detection rates. Only 492 fraud cases (98 in test) also
  means recall estimates carry wide uncertainty — one fraud is ~1
  percentage point of test recall.
- **Random split, not time-based.** A production evaluation should train
  on earlier transactions and test on later ones to measure performance
  under drift; `Time` was not available as a feature from OpenML (it is
  the row identifier), so a stratified split was used and drift is
  unmeasured.
- **Anonymised features.** PCA components prevent business interpretation,
  feature engineering (velocity, merchant, device signals) and fairness
  checks that a real deployment requires.
- **No probability calibration.** Class weighting distorts predicted
  probabilities, so thresholds are score cut-offs, not true fraud
  probabilities; calibration (e.g. isotonic/Platt on validation) would be
  needed before using scores for expected-loss decisions.
- **Flat cost ratios.** Real costs vary by transaction amount, recovery
  rates and customer impact; the 20:1 / 100:1 analysis is illustrative.
- **No hyperparameter search.** Models use sensible defaults to keep the
  comparison honest and reproducible; tuning (with PR-AUC as the
  objective) would likely lift gradient boosting in particular.

### Author

**Oladayo Omotayo** — MSc Data Science, University of Aberdeen.
Data science portfolio project: imbalanced classification, threshold and
cost-sensitive decision analysis in Python (pandas, scikit-learn,
matplotlib).
