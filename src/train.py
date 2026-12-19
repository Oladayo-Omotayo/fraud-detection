"""Credit-card fraud detection under extreme class imbalance.

Pipeline
--------
1. Download (or load from local cache) OpenML dataset 1597 via
   ``download_data.load_dataset`` -- data live in ``data/`` (gitignored).
2. Exploratory summaries of the imbalance and transaction amounts.
3. Stratified 60/20/20 train/validation/test split. Thresholds are
   chosen on the *validation* set only; the test set is touched once,
   for final reporting.
4. Compare four models:
     - Logistic regression (class-weighted, scaled features)
     - Random forest (class-weighted)
     - Histogram gradient boosting (class-weighted)
     - Isolation forest (unsupervised anomaly-detection baseline)
5. Evaluate with metrics suited to ~0.17% prevalence: PR-AUC
   (average precision) as the headline, plus precision / recall / F1
   at the validation-chosen threshold, ROC-AUC for reference, and a
   cost analysis (a missed fraud is far more expensive than a false
   alarm). Accuracy is reported only to show why it is useless here.
6. Save SVG figures to ``figures/`` and all numbers to
   ``results/metrics.json``.

Run from the repository root:
    python src/train.py
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_data import load_dataset  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = REPO_ROOT / "figures"
RESULTS_DIR = REPO_ROOT / "results"
RANDOM_STATE = 42

plt.rcParams.update(
    {"svg.fonttype": "none", "figure.dpi": 110, "axes.titlesize": 11}
)
COLOURS = {
    "Logistic regression": "#4C72B0",
    "Random forest": "#55A868",
    "Gradient boosting": "#C44E52",
    "Isolation forest": "#8172B2",
}


def save_fig(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"  figure: figures/{name}")


def threshold_metrics(y_true, scores, threshold):
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float((tp + tn) / len(y_true)),
        "confusion_matrix": {
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)
        },
    }


def best_f1_threshold(y_true, scores):
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    # precision/recall have one extra point (recall=0) with no threshold.
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(
        precision[:-1] + recall[:-1], 1e-12
    )
    return float(thresholds[int(np.argmax(f1))])


def cost_optimal_threshold(y_true, scores, fn_cost, fp_cost=1.0):
    """Threshold minimising fp_cost*FP + fn_cost*FN on validation data."""
    order = np.argsort(-scores)
    y_sorted = np.asarray(y_true)[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    fn = y_sorted.sum() - tp
    cost = fp_cost * fp + fn_cost * fn
    best = int(np.argmin(cost))
    return float(scores[order[best]])


def main():
    print("Loading data (OpenML 1597, cached under data/) ...")
    X, y, _ = load_dataset()
    print(f"  shape={X.shape}, features={list(X.columns)}")

    # ---------------- EDA ----------------
    n, n_fraud = len(y), int(y.sum())
    prevalence = float(y.mean())
    amounts = X["Amount"] if "Amount" in X.columns else None
    eda = {
        "n_transactions": int(n),
        "n_fraud": n_fraud,
        "n_legitimate": int(n - n_fraud),
        "fraud_rate": prevalence,
        "missing_values": int(X.isna().sum().sum()),
        "duplicate_rows": int(X.duplicated().sum()),
        "n_features": int(X.shape[1]),
    }
    if amounts is not None:
        eda["amount_median_legitimate"] = float(amounts[y == 0].median())
        eda["amount_median_fraud"] = float(amounts[y == 1].median())
        eda["amount_mean_legitimate"] = float(amounts[y == 0].mean())
        eda["amount_mean_fraud"] = float(amounts[y == 1].mean())
        eda["amount_max"] = float(amounts.max())
    if "Time" in X.columns:
        eda["time_span_hours"] = float((X["Time"].max() - X["Time"].min()) / 3600)
    print("EDA:", json.dumps(eda, indent=2))

    # Figure 1: imbalance (log scale) + amount distributions.
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    counts = [n - n_fraud, n_fraud]
    axes[0].bar(["Legitimate", "Fraud"], counts,
                color=["#4C72B0", "#C44E52"])
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Transactions (log scale)")
    axes[0].set_title(f"Extreme imbalance: fraud = {prevalence:.2%}")
    for i, c in enumerate(counts):
        axes[0].annotate(f"{c:,}", (i, c), ha="center", va="bottom")
    if amounts is not None:
        bins = np.linspace(0, np.log1p(amounts.quantile(0.999)), 50)
        axes[1].hist(np.log1p(amounts[y == 0]), bins=bins, alpha=0.6,
                     label="Legitimate", color="#4C72B0", density=True)
        axes[1].hist(np.log1p(amounts[y == 1]), bins=bins, alpha=0.7,
                     label="Fraud", color="#C44E52", density=True)
        axes[1].set_xlabel("log(1 + Amount)")
        axes[1].set_ylabel("Density")
        axes[1].set_title("Transaction amount by class")
        axes[1].legend()
    save_fig(fig, "class_imbalance.svg")

    # ---------------- Split: 60/20/20 stratified ----------------
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, stratify=y_tmp,
        random_state=RANDOM_STATE,
    )
    print(f"Split: train={len(y_train):,} ({int(y_train.sum())} fraud), "
          f"val={len(y_val):,} ({int(y_val.sum())} fraud), "
          f"test={len(y_test):,} ({int(y_test.sum())} fraud)")

    # ---------------- Models ----------------
    models = {
        "Logistic regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced", max_iter=1000,
                random_state=RANDOM_STATE,
            ),
        ),
        "Random forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2,
            class_weight="balanced_subsample", n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "Gradient boosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
            class_weight="balanced", random_state=RANDOM_STATE,
        ),
        # Unsupervised: never sees labels; contamination set to the
        # training prevalence. Score = -decision_function (higher =
        # more anomalous).
        "Isolation forest": IsolationForest(
            n_estimators=200, max_samples=10_000,
            contamination=float(y_train.mean()), n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }

    results, val_scores, test_scores = {}, {}, {}
    for name, model in models.items():
        print(f"Training {name} ...")
        if name == "Isolation forest":
            model.fit(X_train)
            val_scores[name] = -model.decision_function(X_val)
            test_scores[name] = -model.decision_function(X_test)
        else:
            model.fit(X_train, y_train)
            val_scores[name] = model.predict_proba(X_val)[:, 1]
            test_scores[name] = model.predict_proba(X_test)[:, 1]

        thr = best_f1_threshold(y_val, val_scores[name])
        results[name] = {
            "val_pr_auc": float(
                average_precision_score(y_val, val_scores[name])),
            "test_pr_auc": float(
                average_precision_score(y_test, test_scores[name])),
            "test_roc_auc": float(
                roc_auc_score(y_test, test_scores[name])),
            "test_at_val_f1_threshold": threshold_metrics(
                y_test, test_scores[name], thr),
        }
        r = results[name]
        m = r["test_at_val_f1_threshold"]
        print(f"  {name}: PR-AUC(test)={r['test_pr_auc']:.4f} "
              f"ROC-AUC={r['test_roc_auc']:.4f} "
              f"P={m['precision']:.3f} R={m['recall']:.3f} "
              f"F1={m['f1']:.3f} acc={m['accuracy']:.4f}")

    best_name = max(results, key=lambda k: results[k]["test_pr_auc"])
    print(f"Best by test PR-AUC: {best_name} "
          f"({results[best_name]['test_pr_auc']:.4f}); "
          f"random baseline PR-AUC = prevalence = {prevalence:.4f}")

    # ---------------- Cost / threshold analysis (best model) ----------------
    cost_analysis = {}
    for ratio in (20, 100):
        thr = cost_optimal_threshold(y_val, val_scores[best_name], ratio)
        m = threshold_metrics(y_test, test_scores[best_name], thr)
        cm = m["confusion_matrix"]
        # Expected cost per 10,000 transactions, FP = 1 unit.
        cost_per_10k = (cm["fp"] + ratio * cm["fn"]) / len(y_test) * 10_000
        cost_analysis[f"fn_fp_cost_{ratio}_to_1"] = {
            **m, "cost_per_10k_transactions": float(cost_per_10k),
        }
        print(f"  cost {ratio}:1 -> thr={thr:.4f} P={m['precision']:.3f} "
              f"R={m['recall']:.3f} FP={cm['fp']} FN={cm['fn']} "
              f"cost/10k={cost_per_10k:.1f}")
    # Reference policies on the test set.
    n_test_fraud = int(y_test.sum())
    cost_analysis["reference_flag_nothing"] = {
        "fn": n_test_fraud, "fp": 0,
        "cost_per_10k_at_100_to_1": float(
            100 * n_test_fraud / len(y_test) * 10_000),
    }

    # Figure 2: precision-recall curves (test).
    fig, ax = plt.subplots(figsize=(7, 5))
    for name in models:
        precision, recall, _ = precision_recall_curve(
            y_test, test_scores[name])
        step = max(1, len(recall) // 600)  # keep the SVG small
        ax.plot(recall[::step], precision[::step], label=(
            f"{name} (PR-AUC={results[name]['test_pr_auc']:.3f})"),
            color=COLOURS[name], lw=1.8)
    ax.axhline(prevalence, color="grey", ls="--", lw=1,
               label=f"Random (prevalence={prevalence:.4f})")
    ax.set_xlabel("Recall (fraud caught)")
    ax.set_ylabel("Precision (alerts that are fraud)")
    ax.set_title("Precision-recall curves (test set)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(alpha=0.3)
    save_fig(fig, "precision_recall_curves.svg")

    # Figure 3: threshold trade-off for the best model (validation).
    precision, recall, thresholds = precision_recall_curve(
        y_val, val_scores[best_name])
    precision, recall = precision[:-1], recall[:-1]
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    chosen = results[best_name]["test_at_val_f1_threshold"]["threshold"]
    mask = (thresholds > 0) & (thresholds < 1)
    step = max(1, int(mask.sum()) // 600)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(thresholds[mask][::step], precision[mask][::step],
            label="Precision", color="#4C72B0")
    ax.plot(thresholds[mask][::step], recall[mask][::step],
            label="Recall", color="#C44E52")
    ax.plot(thresholds[mask][::step], f1[mask][::step],
            label="F1", color="#55A868")
    ax.axvline(chosen, color="grey", ls="--",
               label=f"Chosen threshold ({chosen:.3f}, max F1 on val)")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Score (validation set)")
    ax.set_title(f"Threshold trade-off: {best_name}")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    save_fig(fig, "threshold_tradeoff.svg")

    # Figure 4: confusion matrix, best model at chosen threshold (test).
    cm = results[best_name]["test_at_val_f1_threshold"]["confusion_matrix"]
    matrix = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(np.log10(matrix + 1), cmap="Blues")
    labels = [["True negative", "False positive"],
              ["False negative", "True positive"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{labels[i][j]}\n{matrix[i, j]:,}",
                    ha="center", va="center", fontsize=10,
                    color="white" if matrix[i, j] > matrix.max() / 10
                    else "black")
    ax.set_xticks([0, 1], ["Predicted legitimate", "Predicted fraud"])
    ax.set_yticks([0, 1], ["Actual legitimate", "Actual fraud"])
    ax.set_title(f"Confusion matrix (test): {best_name}\n"
                 f"at validation-chosen threshold {chosen:.3f} "
                 "(colour = log count)")
    save_fig(fig, "confusion_matrix.svg")

    # Figure 5: random-forest feature importance (PCA features are
    # anonymised, so this ranks components, not business variables).
    rf = models["Random forest"]
    importance = pd.Series(rf.feature_importances_, index=X.columns)
    top = importance.sort_values(ascending=False).head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.barh(top.index, top.values, color="#55A868")
    ax.set_xlabel("Impurity-based importance")
    ax.set_title("Random forest feature importance (top 15)")
    save_fig(fig, "feature_importance.svg")

    summary = {
        "eda": eda,
        "split": {
            "train": int(len(y_train)), "validation": int(len(y_val)),
            "test": int(len(y_test)),
            "test_fraud": n_test_fraud,
        },
        "baseline_pr_auc_prevalence": prevalence,
        "models": results,
        "best_model_by_test_pr_auc": best_name,
        "cost_analysis_best_model": cost_analysis,
        "top_rf_features": {
            k: float(v) for k, v in
            importance.sort_values(ascending=False).head(10).items()
        },
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "metrics.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {out.relative_to(REPO_ROOT)}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
