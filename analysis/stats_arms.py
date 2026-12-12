"""Arms 0 to 3: arms, judges, writers, judge_agreement."""

from itertools import combinations

from unified_stats import ARMS, JUDGES, load_scores, run

if __name__ == "__main__":
    table = load_scores()
    run("arms", table, [(f"{j} arm {a}", f"{j} arm {b}") for j in JUDGES for a, b in combinations(ARMS, 2)],
        ["mean", "share", "sd"])
    judge_pairs = [(f"{x} arm {a}", f"{y} arm {a}") for a in ARMS for x, y in combinations(JUDGES, 2)]
    run("judges", table, judge_pairs, ["mean", "share", "sd"])
    run("writers", table, [(f"{j} arm {a} writer {x}", f"{j} arm {a} writer {y}")
                           for j in JUDGES for a in ARMS for x, y in combinations(JUDGES, 2)], ["mean"])
    run("judge_agreement", table, judge_pairs, ["tau"])
