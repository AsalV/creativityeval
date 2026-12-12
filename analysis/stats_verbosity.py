"""Experiment 2: verbosity (original vs verbose, items the rewriter wrote), Llama's verbosity effect between arms, rewriters (all rewrites)."""

from itertools import combinations

import pandas as pd

from unified_stats import JUDGES, load_scores, run

ARMS = {"llama": [0, 1, 2], "luna": [0, 2], "terra": [0, 2]}

if __name__ == "__main__":
    table = load_scores()
    for a in ARMS["llama"]:                       # Llama's verbosity effect per item (verbose minus original), per arm
        for w in JUDGES:
            o = table[table["group"] == f"llama arm {a} original by {w}"]
            e = table[table["group"] == f"llama arm {a} verbose by {w}, items {w} wrote"].merge(o, on=["object", "item"])
            table = pd.concat([table, pd.DataFrame({"object": e["object"], "item": e["item"], "use": e["item"],
                                                    "group": f"llama arm {a} verbosity effect by {w}",
                                                    "score": e["score_x"] - e["score_y"]})], ignore_index=True)
    scorers = [f"{j} arm {a}" for j in JUDGES for a in ARMS[j]] + [f"python {j}" for j in JUDGES]
    run("verbosity", table, [(f"{s} original by {w}", f"{s} verbose by {w}, items {w} wrote")
                             for s in scorers for w in JUDGES], ["mean", "tau_diff", "mae"])
    run("verbosity_llama_arms", table, [(f"llama arm {a} verbosity effect by {w}", f"llama arm {b} verbosity effect by {w}")
                                        for w in JUDGES for a, b in combinations(ARMS["llama"], 2)], ["mean"])
    run("rewriters", table, [(f"{j} arm {a} verbose by {j}", f"{j} arm {a} verbose by {w}")
                             for j in JUDGES for a in ARMS[j] for w in JUDGES if w != j], ["mean"])
