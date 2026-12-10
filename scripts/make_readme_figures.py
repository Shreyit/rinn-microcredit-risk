"""Recompute the project results and build the README figures.

Run:  .venv/bin/python scripts/make_readme_figures.py

Every number comes from the same seeded pipeline as the graded notebook:
the master dataset, the roll-number individualisation, the fit/validation
split and the test split are all rebuilt from ``src/rinn``. The decision
threshold is chosen on the validation split only; the test split is used
once, for the final table and confusion matrix.
"""

from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.metrics import roc_auc_score, roc_curve

from rinn.config import ROOT
from rinn.data import load_assignment
from rinn.evaluation import choose_threshold, evaluate, results_table
from rinn.features import prepare_features
from rinn.models import build_model_specs, fit_models, inputs_for, predict_scores
from rinn.viz import COLORS, DARK, apply_style, despine, save

FIG_DIR = ROOT / "docs" / "figures"
FN_COST, FP_COST = 5.0, 1.0  # a missed defaulter costs five good borrowers
THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.01), 2)

MODEL_ORDER = ["baseline", "logistic", "knn", "naive_bayes", "decision_tree", "svm"]
CLASSIFIERS = ["logistic", "knn", "naive_bayes", "decision_tree", "svm"]


def load_results():
    """Rebuild the assignment and fit the six models on the training split."""
    config = json.loads((ROOT / "submission" / "assignment_config.json").read_text())
    assignment = load_assignment(config["roll_number"])

    if assignment.master_checksum != config["master_checksum"]:
        sys.exit(f"Master checksum changed: {assignment.master_checksum}")
    if assignment.version_id != config["version_id"]:
        sys.exit(f"Version ID changed: {assignment.version_id}")

    Xtr_imp, Xte_imp, Xtr_sc, Xte_sc = prepare_features(
        assignment.X_train, assignment.X_test)
    Xfit_imp, _Xval_imp, Xfit_sc, Xval_sc = prepare_features(
        assignment.X_fit, assignment.X_val)

    specs = build_model_specs(assignment.k, assignment.depth, assignment.seed)
    train_models = fit_models(specs, Xtr_imp, Xtr_sc, assignment.y_train)
    val_models = fit_models(specs, Xfit_imp, Xfit_sc, assignment.y_fit)

    test_rows, test_scores, test_preds = {}, {}, {}
    for key in MODEL_ORDER:
        X_test = inputs_for(key, specs, Xte_imp, Xte_sc)
        score = predict_scores(train_models[key], X_test)
        pred = train_models[key].predict(X_test)
        test_scores[key] = score
        test_preds[key] = pred
        test_rows[key] = evaluate(assignment.y_test, pred, score)

    # Chosen model: logistic regression. Threshold chosen on validation only.
    lr_val = val_models["logistic"]
    val_scores = lr_val.predict_proba(Xval_sc)[:, 1]
    chosen_threshold, val_curve = choose_threshold(
        assignment.y_val, val_scores, fn_cost=FN_COST, fp_cost=FP_COST,
        thresholds=THRESHOLDS)

    chosen_pred = (test_scores["logistic"] >= chosen_threshold).astype(int)
    chosen_row = evaluate(assignment.y_test, chosen_pred, test_scores["logistic"])

    return {
        "config": config,
        "assignment": assignment,
        "specs": specs,
        "test_rows": test_rows,
        "test_scores": test_scores,
        "test_preds": test_preds,
        "val_scores": val_scores,
        "val_curve": val_curve,
        "chosen_threshold": chosen_threshold,
        "chosen_row": chosen_row,
        "chosen_pred": chosen_pred,
    }


def model_label(key: str, specs) -> str:
    return specs[key].label


def figure_roc(results) -> None:
    a = results["assignment"]
    fig, ax = plt.subplots(figsize=(7.2, 5.4))

    for key in CLASSIFIERS:
        fpr, tpr, _ = roc_curve(a.y_test, results["test_scores"][key])
        auc = roc_auc_score(a.y_test, results["test_scores"][key])
        ax.plot(fpr, tpr, color=COLORS[key], linewidth=2.1,
                label=f"{model_label(key, results['specs'])}  (AUC {auc:.3f})")

    ax.plot([0, 1], [0, 1], color=COLORS["baseline"], linestyle=(0, (5, 4)),
            linewidth=1.4, label="Majority baseline  (AUC 0.500)")

    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title("ROC curves on the test set")
    ax.legend(loc="lower right", fontsize=8.5)
    despine(ax)
    save(fig, FIG_DIR / "roc_curves.png")


def figure_threshold(results) -> None:
    curve = results["val_curve"]
    t = results["chosen_threshold"]
    chosen = curve.loc[curve["threshold"] == t].iloc[0]

    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    ax.plot(curve["threshold"], curve["recall"], color=COLORS["logistic"],
            linewidth=2.2, label="Recall")
    ax.plot(curve["threshold"], curve["precision"], color=COLORS["knn"],
            linewidth=2.2, label="Precision")

    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Score")
    ax.set_title("Logistic regression: threshold trade-off (validation set)")

    ax2 = ax.twinx()
    ax2.plot(curve["threshold"], curve["cost"] * 100, color=COLORS["decision_tree"],
             linewidth=2.2, linestyle="--", label="Expected cost per 100 loans")
    ax2.set_ylabel("Expected cost per 100 loans (cost units)", color=COLORS["decision_tree"])
    ax2.tick_params(axis="y", colors=COLORS["decision_tree"])
    ax2.set_ylim(0, max(curve["cost"] * 100) * 1.08)
    ax2.grid(False)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color("#d0d0d0")

    ax.axvline(t, color="#333333", linewidth=1.2, linestyle=":")
    ax.annotate(f"chosen  {t:.2f}",
                xy=(t, 0.03), xytext=(t + 0.035, 0.08),
                fontsize=9, color="#222222",
                arrowprops={"arrowstyle": "-", "color": "#555555", "linewidth": 0.8})
    ax.axvline(0.5, color="#999999", linewidth=0.9, linestyle="--")
    ax.text(0.505, 0.96, "default 0.50", fontsize=8, color="#666666", va="top")

    handles = [
        Line2D([], [], color=COLORS["logistic"], lw=2.2, label="Recall"),
        Line2D([], [], color=COLORS["knn"], lw=2.2, label="Precision"),
        Line2D([], [], color=COLORS["decision_tree"], lw=2.2, linestyle="--",
               label="Expected cost per 100 loans"),
    ]
    ax.legend(handles=handles, loc="center right", fontsize=8.5)
    despine(ax)

    note = (f"at threshold {t:.2f}: recall {chosen['recall']:.3f}, "
            f"precision {chosen['precision']:.3f}, {int(chosen['flagged'])} of 144 "
            f"validation loans flagged\ncost assumes a missed defaulter costs "
            f"{FN_COST:.0f}x a wrongly refused good borrower")
    fig.text(0.01, 0.01, note, fontsize=8, color="#555555", ha="left", va="bottom")
    save(fig, FIG_DIR / "threshold_tradeoff.png")


def figure_lti_quartiles(results) -> None:
    data = results["assignment"].student_data.copy()
    data["loan_to_income"] = data["loan_amount"] / data["monthly_income"]
    data = data.dropna(subset=["loan_to_income"])

    quartile = pd.qcut(data["loan_to_income"], 4,
                       labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"])
    grouped = data.groupby(quartile, observed=True)["default"].agg(["mean", "count"])
    overall = data["default"].mean()

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    bars = ax.bar(grouped.index, grouped["mean"] * 100,
                  color=["#ddd6fe", "#bca7f5", "#8b6ee8", "#5b3fc4"],
                  width=0.62)
    ax.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=9, color="#222222")
    ax.axhline(overall * 100, color="#666666", linewidth=1.1, linestyle="--")
    ax.text(3.42, overall * 100 + 0.8, f"overall {overall * 100:.1f}%",
            fontsize=8.5, color="#555555", ha="right")

    ax.set_ylim(0, max(grouped["mean"] * 100) * 1.22)
    ax.set_ylabel("Default rate (%)")
    ax.set_xlabel("Loan-to-income quartile (loan amount / monthly income)")
    ax.set_title("Default rate rises with loan-to-income")

    for i, (_, row) in enumerate(grouped.iterrows()):
        ax.text(i, 1.2, f"n = {int(row['count'])}", ha="center", va="bottom",
                fontsize=8, color="white" if i >= 2 else "#333333")

    despine(ax)
    save(fig, FIG_DIR / "default_by_lti_quartile.png")


def figure_confusion(results) -> None:
    row = results["chosen_row"]
    t = results["chosen_threshold"]
    cm = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.15)
    for (i, j), value in np.ndenumerate(cm):
        ax.text(j, i, int(value), ha="center", va="center", fontsize=18,
                color="white" if value > cm.max() * 0.55 else "#1f2937")

    ax.set_xticks([0, 1], ["Predicted repaid", "Predicted default"])
    ax.set_yticks([0, 1], ["Actual repaid", "Actual default"])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title(f"Logistic regression at threshold {t:.2f} (test set)")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.text(0.01, 0.01,
             f"recall {row['recall']:.3f}  ·  precision {row['precision']:.3f}  ·  "
             f"accuracy {row['accuracy']:.3f}  ·  cost ratio {FN_COST:.0f}:1",
             fontsize=8, color="#555555", ha="left", va="bottom")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(labelsize=8)
    save(fig, FIG_DIR / "confusion_matrix.png")


def figure_model_comparison(results) -> None:
    table = results_table(results["test_rows"]).loc[MODEL_ORDER]
    metrics = ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc"]
    titles = ["Accuracy", "Precision", "Recall", "Specificity", "F1", "ROC-AUC"]
    labels = [model_label(k, results["specs"]) for k in MODEL_ORDER]

    fig, axes = plt.subplots(3, 2, figsize=(11.5, 8.2), sharey=True)
    y = np.arange(len(MODEL_ORDER))[::-1]
    bar_colors = [COLORS[k] for k in MODEL_ORDER]

    for ax, metric, title in zip(axes.ravel(), metrics, titles):
        values = table[metric].to_numpy()
        ax.barh(y, values, color=bar_colors, height=0.62)
        for yi, value in zip(y, values):
            ax.text(value + 0.012, yi, f"{value:.3f}", va="center",
                    fontsize=8, color="#333333")
        ax.set_xlim(0, 1.08)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", color="#ededed", linewidth=0.8)
        ax.grid(axis="y", visible=False)
        ax.set_xticks([0, 0.25, 0.50, 0.75, 1.00])
        despine(ax)

    for ax in axes[:, 0]:
        ax.set_yticks(y, labels, fontsize=8.5)
    for ax in axes[:, 1]:
        ax.tick_params(labelleft=False)

    fig.suptitle("Model comparison on the test set (threshold 0.50)",
                 fontsize=12, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, FIG_DIR / "model_comparison.png")


def figure_portfolio_preview(results) -> None:
    a = results["assignment"]
    fig = plt.figure(figsize=(10, 6.25), dpi=160, facecolor=DARK["background"])
    ax = fig.add_axes([0.075, 0.11, 0.88, 0.78])
    ax.set_facecolor(DARK["background"])

    chance_x = np.linspace(0, 1, 200)
    ax.plot(chance_x, chance_x, color=DARK["grid"], linewidth=1.3,
            linestyle=(0, (4, 5)), zorder=1)

    curve_data = []
    for key, color in zip(CLASSIFIERS, DARK["lines"]):
        fpr, tpr, _ = roc_curve(a.y_test, results["test_scores"][key])
        auc = roc_auc_score(a.y_test, results["test_scores"][key])
        curve_data.append((key, color, fpr, tpr, auc))

    # A soft glow under the best curve keeps the dark background from looking flat.
    best = max(curve_data, key=lambda item: item[4])
    ax.fill_between(best[2], 0, best[3], color=best[1], alpha=0.07, zorder=1)

    for key, color, fpr, tpr, auc in curve_data:
        ax.plot(fpr, tpr, color=color, linewidth=6.5, alpha=0.10, zorder=2,
                solid_capstyle="round")
        ax.plot(fpr, tpr, color=color, linewidth=2.6, zorder=3,
                solid_capstyle="round", label=f"{model_label(key, results['specs'])}")

    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(DARK["grid"])
    ax.tick_params(colors=DARK["text"], labelsize=9, length=0)
    ax.grid(True, color=DARK["grid"], linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.set_xlabel("False positive rate", color=DARK["text"], fontsize=11, labelpad=8)
    ax.set_ylabel("True positive rate", color=DARK["text"], fontsize=11, labelpad=8)

    fig.text(0.075, 0.965, "MICROLOAN DEFAULT RISK", color=DARK["text"],
             fontsize=10, fontweight="bold", ha="left", va="top", alpha=0.95)
    fig.text(0.075, 0.925, "ROC curves · test set · 180 loans · 36 defaults",
             color=DARK["text"], fontsize=8.5, ha="left", va="top", alpha=0.55)

    handles = [
        Line2D([], [], color=color, lw=2.6,
               label=f"{model_label(key, results['specs'])}   {auc:.3f}")
        for key, color, _, _, auc in curve_data
    ]
    handles.append(Line2D([], [], color=DARK["grid"], lw=1.3, linestyle=(0, (4, 5)),
                          label="Chance   0.500"))
    legend = ax.legend(handles=handles, loc="lower right", frameon=False,
                       fontsize=9, handlelength=1.8, labelcolor=DARK["text"],
                       borderaxespad=0.9)
    for text in legend.get_texts():
        text.set_color(DARK["text"])

    path = FIG_DIR / "portfolio-preview.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, facecolor=DARK["background"], bbox_inches=None)
    plt.close(fig)


def main() -> None:
    apply_style()
    results = load_results()
    table = results_table(results["test_rows"]).loc[MODEL_ORDER]

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    figure_roc(results)
    figure_threshold(results)
    figure_lti_quartiles(results)
    figure_confusion(results)
    figure_model_comparison(results)
    figure_portfolio_preview(results)

    shown = table.copy()
    shown.insert(0, "model", [model_label(k, results["specs"]) for k in MODEL_ORDER])
    print("Test-set metrics (threshold 0.50):")
    print(shown.round(4).to_string(index=False))
    print(f"\nChosen cost-sensitive threshold: {results['chosen_threshold']:.2f} "
          f"(validation, FN:FP = {FN_COST:.0f}:1)")
    chosen = results["chosen_row"]
    print("Test confusion matrix at that threshold: "
          f"TN={chosen['tn']} FP={chosen['fp']} FN={chosen['fn']} TP={chosen['tp']}")
    print(f"Figures written to {FIG_DIR.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
