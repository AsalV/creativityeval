"""
The Python score: 1-5 per human-study use and judge, against the judge's own prior. No model calls.
interest = max(0, novelty - price) if reachable and the gate passes, else 0; score = 1 + min(4, int(interest / B * 5)).
Needs check_links.py answers. score() returns the table; analysis/build_tables.py saves it.
"""

import json
import math
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent            # the repo root: config.py, prompts.py, .env
sys.path[:0] = [str(ROOT), str(ROOT / "visualizers")]   # config.py, prompts.py; show_graph.py, show_judges.py

import aggregate as ag
from check_links import CREATIVE, ID, LINKS, chain, in_scope, reattach
from show_graph import clean_graph, read_graph

COLUMNS = ["novelty", "L", "unreachable", "has cycle", "gate", "failed links", "price", "interest", "score", "D1",
           "D2 similarity", "D2 count"]
_vectors = {}


def best_match(text, wordings):
    """(index, similarity) of the closest wording: aggregate.norm, then aggregate.embed (unit vectors, so dot = cosine)."""
    texts = [ag.norm(t) for t in [text, *wordings]]
    missing = [t for t in set(texts) if t not in _vectors]
    if missing:
        _vectors.update(zip(missing, ag.embed(missing)))
    sims = np.array([_vectors[t] for t in texts[1:]]) @ _vectors[texts[0]]
    i = int(np.argmax(sims))
    return i, float(sims[i])


def load_prior(judge, obj):
    """The judge's prior for one object: (draws, B, use nodes, (node id, wording) of every step, edge counts)."""
    P = json.loads(ag.newest_aggregate(judge, obj).read_text(encoding="utf-8"))
    extra = {m["name"]: m["wordings"] for m in P.get("merged_groups", []) if m["kind"] == "step"}
    steps = [(n["id"], w) for n in P["nodes"] if n["id"] != "obj" and not n["id"].startswith("use")
             for w in [n["concept"], *extra.get(n["concept"], [])]]
    counts = {}
    for e in P["edges"]:
        counts[(e["source"], e["target"])] = counts.get((e["source"], e["target"]), 0) + e["count"]
    N = P["n_draws"]
    return N, math.log2(2 * N + 2), [n for n in P["nodes"] if n["id"].startswith("use")], steps, counts


def score_use(use, graph, prior, answers):
    """The COLUMNS of one use that can be computed. graph: (nodes, edges) from clean_graph, or None if unreadable.
    answers: the use's link rows with their p_truth, or None."""
    if not graph:
        return {}                                                  # unreadable graph: everything empty
    N, B, use_nodes, steps, counts = prior
    nodes, edges = graph

    k, sim = best_match(use, [n["concept"] for n in use_nodes])
    matched = sim >= ag.CUTOFF_USE
    novelty = -math.log2(((use_nodes[k]["count"] if matched else 0) + 0.5) / (N + 1))
    G = nx.DiGraph([(e["source"], e["target"]) for e in edges])
    G.add_nodes_from(n["id"] for n in nodes)
    row = {"novelty": novelty, "D2 similarity": sim, "D2 count": use_nodes[k]["count"],
           "has cycle": not nx.is_directed_acyclic_graph(G)}

    E = chain({"nodes": nodes, "edges": edges})
    if E is None:                                                  # over the path limit: chain left empty
        return row
    L = len(E)
    row.update({"L": L, "unreachable": L == 0})
    if L == 0:
        row.update({"interest": 0.0, "score": 1})
        return row

    concept = {n["id"]: n["concept"] for n in nodes}
    end = {"obj": "obj", "use": use_nodes[k]["id"] if matched else None}
    bits = []
    for e in E:
        for x in (e["source"], e["target"]):
            if x not in end:
                i, s = best_match(concept[x], [w for _, w in steps]) if steps else (0, -1.0)
                end[x] = steps[i][0] if s >= ag.CUTOFF_STEP else None
        bits.append(-math.log2((counts.get((end[e["source"]], end[e["target"]]), 0) + 0.5) / (N + 1)))
    row["D1"] = float(np.mean(bits))

    if answers is not None and answers["p_truth"].notna().all():
        p = answers["p_truth"].astype(float).to_numpy()
        price = float(np.sum(-np.log2(p)) + math.log2(L))
        gate = bool((p >= 0.5).all())
        interest = max(0.0, novelty - price) if gate else 0.0
        row.update({"gate": gate, "failed links": int((p < 0.5).sum()), "price": price, "interest": interest,
                    "score": 1 + min(4, int(round(interest / B, 6) * 5))})
    return row


def score(judges, want):
    answers = reattach() if LINKS.exists() else None
    table = None
    for j in judges:
        priors, graphs, rows = {}, {}, []
        ans = {} if answers is None else {
            (o, c, l, int(n), gf): a for (o, c, l, n, gf), a in answers[answers["judge"] == j].groupby([*ID, "graph file"])}
        for _, u in in_scope(j, want).iterrows():
            obj = u["object"]
            if obj not in priors:
                priors[obj] = load_prior(j, obj)
            B = priors[obj][1]

            if u["graph file"] not in graphs:
                graphs[u["graph file"]] = json.loads(next(CREATIVE.rglob(u["graph file"])).read_text(encoding="utf-8"))
            g = read_graph(graphs[u["graph file"]]["graphs"][u["graph position"] - 1]["reply"])
            a = ans.get((*(u[c] for c in ID[:3]), int(u["use number"]), u["graph file"]))
            rows.append({**{c: u[c] for c in ID}, "use": u["use"],
                         **score_use(u["use"], clean_graph(g) if g else None, priors[obj], a)})

        t = pd.DataFrame(rows).reindex(columns=[*ID, "use", *COLUMNS])
        t.columns = [*ID, "use", *[f"{j} {c}" for c in COLUMNS]]
        nov = t[f"{j} novelty"].dropna()
        print(f"{j}: {len(t)} uses; share at novelty = B ({B:.2f} bits): {np.isclose(nov, B).mean():.1%}")
        table = t if table is None else table.merge(t, on=[*ID, "use"], how="outer")

    return table


if __name__ == "__main__":
    print("Run analysis/build_tables.py: it calls score() with the human-study uses and saves the table.")
