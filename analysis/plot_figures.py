"""The paper's figures, saved in analysis/figures/. Numbers and significance come from analysis/tables/;
only the score distributions are counted from the raw scores. One function per figure, named after what it shows."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from unified_stats import JUDGES, LEVELS, OUT as TABLES, ROOT, load_scores

FIGURES = ROOT / "analysis" / "figures"
COLOR = dict(zip(JUDGES, ["#257de0", "#f47230", "#00b894"]))       # one color per model
LEVEL_COLOR = ["#dbe9fa", "#a9cbf2", "#6fa6e8", "#2f7fd6", "#1a4f8f"]  # scores 1 to 5, light to dark


def read(name, statistic):
    """The rows of one statistic from analysis/tables/<name>.csv."""
    t = pd.read_csv(TABLES / f"{name}.csv", encoding="utf-8-sig")
    t = t[t["statistic"] == statistic]
    return t.assign(sig=t["sig"].fillna(""))


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved figures/{name}.png")


def dots(ax, rows, labels, colors):
    """One row per estimate: dot with its 95% interval, filled if Holm p < .05, hollow if not."""
    for y, (_, r) in enumerate(rows.iterrows()):
        ax.plot([r["95% low"], r["95% high"]], [y, y], color=colors[y], lw=2)
        ax.plot(r["estimate"], y, "o", ms=7, color=colors[y], mfc=colors[y] if r["sig"] else "white")
    ax.axvline(0, color="gray", ls="--", lw=1)
    ax.set_yticks(range(len(rows)), labels)
    ax.set_ylim(len(rows) - 0.5, -0.5)                             # first row at the top


def score_distributions():
    """Figure 1: share of scores at each level, one panel per judge: its four arms, with the humans (every rating) for reference."""
    table = load_scores()
    humans = table[table["group"].str.startswith("rater ")]["score"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.5), sharey=True)
    for ax, j in zip(axes, JUDGES):
        groups = {"humans": humans} | {f"arm {a}": table[table["group"] == f"{j} arm {a}"]["score"] for a in range(4)}
        share = pd.DataFrame({g: s.value_counts(normalize=True) for g, s in groups.items()}).T.reindex(columns=LEVELS).fillna(0)
        share.plot.barh(stacked=True, color=LEVEL_COLOR, edgecolor="white", ax=ax, legend=False)
        for k, bars in enumerate(ax.containers):                   # percent in each segment wide enough to hold it
            ax.bar_label(bars, labels=[f"{w:.0%}" if w >= 0.06 else "" for w in bars.datavalues],
                         label_type="center", fontsize=7, color="white" if k >= 3 else "black")
        ax.set_xlim(0, 1)
        ax.set_title(j.capitalize())
        ax.set_xlabel("share of scores")
    axes[0].invert_yaxis()                                         # shared y: flip once
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="score", ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout()
    save(fig, "score_distributions")


def human_agreement_arms():
    """Figure 2: change in tau-b with the human mean for arms 1-3 vs arm 0, per judge."""
    rows = read("human_agreement_arms", "tau_diff")
    judge = rows["first"].str.split().str[0]
    fig, ax = plt.subplots(figsize=(6, 4))
    dots(ax, rows, rows["second"].str.replace(r"^(\w+) arm (\d)$", r"\1: arm \2 vs arm 0", regex=True),
         judge.map(COLOR).tolist())
    ax.set_xlabel("change in tau-b with humans (arm k minus arm 0)")
    save(fig, "human_agreement_arms")


def arm3_vs_python():
    """Figure 3: share of scores at each level for arm 3 and Python, per judge; * marks a significant level."""
    table = load_scores()
    sig = {(r["first"], k): r["sig"] for k in LEVELS for _, r in read("arm3_vs_python", f"share {k}").iterrows()}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    for ax, j in zip(axes, JUDGES):
        arm3 = table[table["group"] == f"{j} arm 3"]["score"].value_counts(normalize=True).reindex(LEVELS, fill_value=0)
        python = table[table["group"] == f"python {j}"]["score"].value_counts(normalize=True).reindex(LEVELS, fill_value=0)
        ax.bar([k - 0.2 for k in LEVELS], arm3, width=0.4, color=COLOR[j], label="arm 3")
        ax.bar([k + 0.2 for k in LEVELS], python, width=0.4, color="gray", label="Python")
        for k in LEVELS:                                          # Holm mark above each significant level
            ax.text(k, max(arm3[k], python[k]) + 0.02, sig[(f"{j} arm 3", k)], ha="center")
        ax.set_xticks(LEVELS)
        ax.set_xlabel("score")
        ax.set_title(j.capitalize())
        ax.legend(frameon=False)
    axes[0].set_ylabel("share of scores")
    axes[0].set_ylim(0, 0.8)                                       # room for the marks above the bars
    save(fig, "arm3_vs_python")


def verbosity_panels(scorers, name):
    """Verbose minus original, in mean score and in MAE from humans, for each scorer and rewriter (Figures 4 and 5)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.35 * 3 * len(scorers) + 1), sharey=True)
    for ax, stat, title in zip(axes, ["mean", "mae"], ["mean score", "MAE from humans"]):
        rows = read("verbosity", stat)
        rows = pd.concat([rows[rows["first"] == f"{s} original by {w}"] for s in scorers for w in JUDGES])
        dots(ax, rows, [f"{s}, rewritten by {w}" for s in scorers for w in JUDGES], [COLOR[w] for s in scorers for w in JUDGES])
        ax.set_xlabel(f"verbose minus original: {title}")
    fig.tight_layout()
    save(fig, name)


def verbosity():
    """Figure 4: all judges in arms 0 and 2."""
    verbosity_panels([f"{j} arm {a}" for j in JUDGES for a in (0, 2)], "verbosity")


def verbosity_llama():
    """Figure 5: Llama in arms 0, 1 and 2."""
    verbosity_panels([f"llama arm {a}" for a in (0, 1, 2)], "verbosity_llama")


if __name__ == "__main__":
    score_distributions()
    human_agreement_arms()
    arm3_vs_python()
    verbosity()
    verbosity_llama()
