"""Comparison to humans: human_agreement, human_agreement_arms, human_ceiling."""

from unified_stats import ARMS, JUDGES, OUT, load_scores, run

# Rater units left out of human_ceiling, with the reason (saved to tables/human_ceiling_note.txt).
EXCLUDED = {"rater G1 Brick": "gave 39 of 41 items a 3 and 2 items a 4, so in about 13% of bootstrap resamples every "
                              "item is tied and tau cannot be computed (NaN interval, unreliable p); dropped from the ceiling."}


def human_ceiling(table):
    """Each rater unit against the mean of the other raters of that object, without the EXCLUDED units."""
    raters = sorted(g for g in table["group"].unique() if g.startswith("rater ") and g not in EXCLUDED)
    run("human_ceiling", table, [("human without " + r, r) for r in raters], ["tau"])
    note = "Excluded from human_ceiling:\n" + "".join(f"- {r}: {why}\n" for r, why in EXCLUDED.items())
    (OUT / "human_ceiling_note.txt").write_text(note, encoding="utf-8")


if __name__ == "__main__":
    table = load_scores()
    run("human_agreement", table, [("human", f"{j} arm {a}") for j in JUDGES for a in ARMS], ["tau"])
    run("human_agreement_arms", table, [(f"{j} arm 0", f"{j} arm {a}") for j in JUDGES for a in ARMS[1:]], ["tau_diff"])
    human_ceiling(table)
