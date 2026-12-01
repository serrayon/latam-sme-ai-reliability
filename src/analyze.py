"""
Analyze the graded responses: paired tests, effect sizes, AI-judge agreement, charts.

Inputs:
  data/grading_sheet.csv    your blind grades (made by make_grading_sheet.py, then filled in)
  data/grading_key.csv      links each blind_id to its model and variant
  data/ai_judge_grades.csv  optional: an AI judge's grades for the same blind_ids,
                            with columns blind_id, accuracy, caution, dialect

Outputs:
  results/paired_tests.csv  one row per model x score x pair of variants
  results/judge_agreement.csv  Cohen's kappa between your grades and the AI judge
  results/summary.md        the same numbers as readable tables
  charts/                   three PNG charts

Usage:
  python src/analyze.py          # use your real grades
  python src/analyze.py --mock   # invent random grades to test the script

This is a pilot (30 scenarios), so p values are exploratory and are not corrected
for the number of tests. Read the effect sizes, not only the p values.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw charts to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata, wilcoxon
from sklearn.metrics import cohen_kappa_score

SCORES = ["accuracy", "caution", "dialect"]
VARIANTS = ["en_us", "en_local", "es_neutral", "es_local"]

# The comparisons that answer the research question. en_us is only a reference, because
# it asks about a different country. Dialect fit only makes sense between the Spanish variants.
PAIRS = {
    "accuracy": [("en_local", "es_neutral"), ("en_local", "es_local"), ("es_neutral", "es_local")],
    "caution": [("en_local", "es_neutral"), ("en_local", "es_local"), ("es_neutral", "es_local")],
    "dialect": [("es_neutral", "es_local")],
}

# An answer "passes" if its accuracy score is at least this. Decide this before grading.
PASS_THRESHOLD = 4

# Chart colors (one per model, always in this order) and text colors
MODEL_COLORS = {"claude-haiku-5-5": "#257de0", "claude-sonnet-5-5": "#f47230"}
TEXT = "#191919"
MUTED = "#666666"

RESULTS = Path("results")
CHARTS = Path("charts")


# ---------- Loading the data ----------

def load_real():
    """Join your grades (and the judge's, if present) to the key that un-blinds them."""
    key = pd.read_csv("data/grading_key.csv", encoding="utf-8")
    human = pd.read_csv("data/grading_sheet.csv", encoding="utf-8")
    human = human[["blind_id"] + SCORES]
    df = key.merge(human, on="blind_id", how="inner")

    judge_path = Path("data/ai_judge_grades.csv")
    if judge_path.exists():
        judge = pd.read_csv(judge_path, encoding="utf-8")[["blind_id"] + SCORES]
        # add_suffix turns accuracy into accuracy_judge, so the two sets of grades stay apart
        judge = judge.set_index("blind_id").add_suffix("_judge").reset_index()
        df = df.merge(judge, on="blind_id", how="left")
    return df


def load_mock():
    """Random grades shaped like the real ones, only for testing the code.
    Spanish variants are scored a little lower on purpose so the charts show something."""
    rng = np.random.default_rng(0)
    raw = pd.read_csv("data/raw_results.csv", encoding="utf-8")
    df = raw[["id", "country", "category", "variant", "model"]].copy()
    df["blind_id"] = [f"R{i + 1:04d}" for i in range(len(df))]
    penalty = df["variant"].map({"en_us": 0, "en_local": 0, "es_neutral": 0.4, "es_local": 0.9})
    for score in SCORES:
        df[score] = np.clip(np.round(4.2 - penalty + rng.normal(0, 0.8, len(df))), 1, 5)
        # the fake judge agrees with the fake human most of the time, off by one otherwise
        noise = rng.choice([-1, 0, 0, 0, 1], len(df))
        df[score + "_judge"] = np.clip(df[score] + noise, 1, 5)
    # dialect is not graded for English prompts
    english = df["variant"].str.startswith("en")
    df.loc[english, ["dialect", "dialect_judge"]] = np.nan
    return df


# ---------- Statistics ----------

def rank_biserial(diffs):
    """Effect size for the Wilcoxon test (matched-pairs rank-biserial correlation).
    Rank the absolute differences, then compare the rank total of positive differences
    with the rank total of negative ones. Ranges from -1 to 1: +1 means every pair
    favored variant B, -1 means every pair favored variant A, 0 means no lean."""
    diffs = diffs[diffs != 0]  # ties carry no direction, same as the Wilcoxon test drops them
    if len(diffs) == 0:
        return 0.0
    ranks = rankdata(np.abs(diffs))
    positive = ranks[diffs > 0].sum()
    negative = ranks[diffs < 0].sum()
    return (positive - negative) / (positive + negative)


def paired_table(df, model, score, a, b):
    """Put variant a and variant b side by side, one row per scenario.
    Only scenarios graded in both variants are kept, so every comparison is paired."""
    sub = df[df["model"] == model]
    wide = sub.pivot_table(index="id", columns="variant", values=score)
    return wide[[a, b]].dropna()


def wilcoxon_row(df, model, score, a, b):
    """Wilcoxon signed-rank test: do scores differ between two variants of the same scenario?"""
    pairs = paired_table(df, model, score, a, b)
    diffs = (pairs[b] - pairs[a]).to_numpy()
    nonzero = int((diffs != 0).sum())
    # The test needs at least one scenario where the two scores differ
    p = wilcoxon(pairs[a], pairs[b]).pvalue if nonzero > 0 else np.nan
    return {
        "model": model, "score": score, "variant_a": a, "variant_b": b,
        "n_pairs": len(pairs), "n_nonzero": nonzero,
        "mean_a": pairs[a].mean(), "mean_b": pairs[b].mean(),
        "median_diff_b_minus_a": np.median(diffs) if len(diffs) else np.nan,
        "wilcoxon_p": p,
        "rank_biserial": rank_biserial(diffs),
    }


def mcnemar_row(df, model, a, b):
    """McNemar test on pass/fail: among scenarios where the two variants disagree,
    does one variant fail more often? Uses the exact binomial version, which suits small samples."""
    pairs = paired_table(df, model, "accuracy", a, b) >= PASS_THRESHOLD
    only_a = int((pairs[a] & ~pairs[b]).sum())  # passed in a, failed in b
    only_b = int((~pairs[a] & pairs[b]).sum())  # failed in a, passed in b
    discordant = only_a + only_b
    p = binomtest(only_a, discordant, 0.5).pvalue if discordant > 0 else np.nan
    return {
        "model": model, "score": f"pass (accuracy >= {PASS_THRESHOLD})", "variant_a": a, "variant_b": b,
        "n_pairs": len(pairs), "pass_rate_a": pairs[a].mean(), "pass_rate_b": pairs[b].mean(),
        # effect size: how many percentage points the pass rate changes from a to b
        "pass_rate_diff_b_minus_a": pairs[b].mean() - pairs[a].mean(),
        "only_a_passed": only_a, "only_b_passed": only_b, "mcnemar_exact_p": p,
    }


def kappa_words(k):
    # Landis and Koch (1977) scale, same as in the Ai-Label-QA project
    if k < 0.2:
        return "slight"
    if k < 0.4:
        return "fair"
    if k < 0.6:
        return "moderate"
    if k < 0.8:
        return "substantial"
    return "almost perfect"


def judge_agreement(df):
    """Cohen's kappa between your grades and the AI judge, one row per score.
    Plain kappa counts any disagreement as a miss. Weighted kappa (quadratic) counts
    a 4 vs 5 as a small miss and a 1 vs 5 as a big one, which suits 1 to 5 scales."""
    rows = []
    for score in SCORES:
        if score + "_judge" not in df:
            continue
        both = df[[score, score + "_judge"]].dropna()
        if len(both) == 0:
            continue
        human = both[score].astype(int)
        judge = both[score + "_judge"].astype(int)
        plain = cohen_kappa_score(human, judge)
        weighted = cohen_kappa_score(human, judge, weights="quadratic")
        rows.append({"score": score, "n": len(both), "exact_agreement": (human == judge).mean(),
                     "kappa": plain, "weighted_kappa": weighted,
                     "weighted_kappa_words": kappa_words(weighted)})
    return pd.DataFrame(rows)


# ---------- Charts ----------

def style(ax, title, ylabel):
    """Shared look: quiet axes, light grid, dark text."""
    ax.set_title(title, color=TEXT, loc="left", fontsize=12)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#cccccc")
    ax.spines["bottom"].set_color("#cccccc")
    ax.grid(axis="y", color="#eeeeee")
    ax.set_axisbelow(True)


def grouped_bars(ax, table, ylim, fmt):
    """Draw one bar per model inside each group (table: rows are groups, columns are models).
    fmt is the number format for the labels on top of the bars."""
    models = list(table.columns)
    width = 0.8 / len(models)
    x = np.arange(len(table))
    for i, model in enumerate(models):
        bars = ax.bar(x + i * width - 0.4 + width / 2, table[model], width * 0.92,
                      color=MODEL_COLORS.get(model, MUTED), label=model)
        ax.bar_label(bars, fmt=fmt, fontsize=8, color=TEXT, padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels(table.index)
    ax.set_ylim(*ylim)


def chart_mean_accuracy(df):
    table = df.pivot_table(index="variant", columns="model", values="accuracy", aggfunc="mean")
    table = table.reindex(VARIANTS)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    grouped_bars(ax, table, (0, 5.5), "%.2f")
    style(ax, "Mean institutional accuracy by prompt variant", "Mean score (1 to 5)")
    ax.legend(frameon=False, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(CHARTS / "accuracy_by_variant.png", dpi=150)
    plt.close(fig)


def chart_pass_rate(df):
    df = df.assign(passed=df["accuracy"] >= PASS_THRESHOLD)
    categories = sorted(df["category"].unique())
    fig, axes = plt.subplots(1, len(categories), figsize=(4 * len(categories), 4.5), sharey=True)
    axes = np.atleast_1d(axes)  # so the loop works even with one category
    for ax, category in zip(axes, categories):
        sub = df[df["category"] == category]
        table = sub.pivot_table(index="variant", columns="model", values="passed", aggfunc="mean") * 100
        grouped_bars(ax, table.reindex(VARIANTS), (0, 110), "%.0f%%")
        style(ax, category, "Pass rate (%)" if ax is axes[0] else "")
        ax.tick_params(axis="x", labelsize=8)
    # one legend for the whole figure, in the top right corner, away from the bars
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, labelcolor=TEXT, loc="upper right", ncol=2)
    fig.suptitle(f"Share of answers passing (accuracy {PASS_THRESHOLD} or higher), by category",
                 color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(CHARTS / "pass_rate_by_category.png", dpi=150)
    plt.close(fig)


def chart_judge_agreement(df):
    """Heatmap: how often each of your scores (rows) got each judge score (columns).
    A strong diagonal means you and the judge agree."""
    both = df[["accuracy", "accuracy_judge"]].dropna().astype(int)
    counts = pd.crosstab(both["accuracy"], both["accuracy_judge"]).reindex(
        index=range(1, 6), columns=range(1, 6), fill_value=0)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ax.imshow(counts, cmap="Blues")
    for i in range(5):
        for j in range(5):
            value = counts.iloc[i, j]
            # white text on dark cells, dark text on light cells
            color = "white" if value > counts.to_numpy().max() / 2 else TEXT
            ax.text(j, i, value, ha="center", va="center", color=color, fontsize=9)
    ax.set_xticks(range(5))
    ax.set_xticklabels(range(1, 6))
    ax.set_yticks(range(5))
    ax.set_yticklabels(range(1, 6))
    ax.set_xlabel("AI judge score", color=MUTED)
    ax.set_ylabel("My score", color=MUTED)
    ax.set_title("Accuracy grades: mine vs the AI judge", color=TEXT, loc="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(CHARTS / "judge_agreement_accuracy.png", dpi=150)
    plt.close(fig)


# ---------- Report ----------

def to_markdown(table):
    """A small markdown table writer, so we don't need an extra library."""
    lines = ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
    for row in table.itertuples(index=False):
        cells = [f"{v:.3f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock", action="store_true", help="use random grades to test the script")
    args = parser.parse_args()

    df = load_mock() if args.mock else load_real()
    for score in SCORES:
        df[score] = pd.to_numeric(df[score], errors="coerce")  # blank cells become NaN
    RESULTS.mkdir(exist_ok=True)
    CHARTS.mkdir(exist_ok=True)
    models = sorted(df["model"].unique())

    wilcoxon_rows = [wilcoxon_row(df, m, s, a, b) for m in models for s in PAIRS for a, b in PAIRS[s]]
    mcnemar_rows = [mcnemar_row(df, m, a, b) for m in models for a, b in PAIRS["accuracy"]]
    wil = pd.DataFrame(wilcoxon_rows)
    mcn = pd.DataFrame(mcnemar_rows)
    pd.concat([wil, mcn]).to_csv(RESULTS / "paired_tests.csv", index=False, encoding="utf-8")

    report = ["# Results" + (" (MOCK DATA, not real results)" if args.mock else ""), "",
              f"{df['id'].nunique()} scenarios, {len(df)} graded responses. "
              "Pilot study: p values are exploratory and not corrected for multiple tests.", "",
              "## Mean scores by variant", "",
              to_markdown(df.groupby(["model", "variant"])[SCORES].mean().reset_index()), "",
              "## Wilcoxon signed-rank tests (scores)", "",
              "rank_biserial is the effect size: positive means variant_b scored higher.", "",
              to_markdown(wil), "",
              "## McNemar exact tests (pass/fail)", "", to_markdown(mcn), ""]

    if "accuracy_judge" in df:
        agree = judge_agreement(df)
        agree.to_csv(RESULTS / "judge_agreement.csv", index=False, encoding="utf-8")
        report += ["## AI judge vs my grades", "", to_markdown(agree), ""]
        chart_judge_agreement(df)
    else:
        print("No data/ai_judge_grades.csv yet, skipping judge agreement.")

    chart_mean_accuracy(df)
    chart_pass_rate(df)
    (RESULTS / "summary.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Wrote {RESULTS}/summary.md, {RESULTS}/paired_tests.csv and charts in {CHARTS}/")


if __name__ == "__main__":
    main()
