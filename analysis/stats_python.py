"""Computational (python) score vs arm 3, main experiment: arm3_vs_python, python_between."""

from itertools import combinations

from unified_stats import JUDGES, load_scores, run

if __name__ == "__main__":
    table = load_scores()
    run("arm3_vs_python", table, [(f"{j} arm 3", f"python {j}") for j in JUDGES], ["mean", "share", "tau_diff", "mae"])
    run("python_between", table, [(f"python {x}", f"python {y}") for x, y in combinations(JUDGES, 2)]
        + [(f"python {j} writer {x}", f"python {j} writer {y}") for j in JUDGES for x, y in combinations(JUDGES, 2)],
        ["mean"])
