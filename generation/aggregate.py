"""
Merge the common-use graphs of one object, for one model, into one counted prior graph.

  1. Each raw draw (one raw output file) counts once.
  2. Wordings that mean the same are merged: sentence embeddings + cosine similarity, separately
     for uses and for steps (cutoffs below). The most frequent wording names each group.
  3. Each draw becomes a networkx graph on the merged groups; the count on every node and edge
     is the number of draws whose graph contains it. An edge is a pair of groups (source -> target);
     if the parser used different relations for it, the most common relation is its label and the
     full tally is kept under "relations".

Saved to Model_Outputs/common_aggregate/<model>_<object>_aggregate_<timestamp>.json (nodes, edges with counts,
and the merged groups so you can check them). Needs:  pip install networkx sentence-transformers
Edit the bottom of this file and run `python generation/aggregate.py`.
"""

import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent          # the repo root: config.py, prompts.py, .env
sys.path[:0] = [str(ROOT), str(ROOT / "visualizers")]   # config.py; show_graph.py

from config import AGGREGATES_DIR, COMMON_GRAPHS_DIR
from show_graph import read_graph

GRAPHS = COMMON_GRAPHS_DIR
OUT = AGGREGATES_DIR

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CUTOFF_USE = 0.75      # cosine similarity at or above this = same use       (not tuned yet)
CUTOFF_STEP = 0.60     # same, for steps 
STEP_MATCH_ANY_MEMBER = True   # steps: compare with every wording in a group, not just its first one


def norm(text):
    t = re.sub(r"[^a-z0-9 ]+", " ", str(text).lower())
    return re.sub(r"^(a|an|the) ", "", re.sub(r"\s+", " ", t).strip())


_encoder = None


def embed(texts):
    """Unit-length sentence embeddings, one row per text."""
    global _encoder
    if _encoder is None:
        from sentence_transformers import SentenceTransformer
        _encoder = SentenceTransformer(EMBEDDING_MODEL)
    return np.asarray(_encoder.encode(texts, normalize_embeddings=True))


def cluster(items, cutoff, any_member=False):
    """items: wordings (normalized), most frequent first. Each wording joins an earlier group if
    its similarity >= cutoff, otherwise starts its own group. Returns {wording: group leader}.
    any_member=False: compared only with each group's first (most frequent) wording.
    any_member=True:  compared with every wording already in a group, so it joins the group of
                      its closest match. Merges more, but groups can drift (A~B, B~C puts C with A)."""
    if not items:
        return {}
    vectors = embed(items)
    leader_of = {}
    for i, text in enumerate(items):
        pool = [j for j in range(i) if any_member or leader_of[items[j]] == items[j]]
        if pool:
            sims = vectors[pool] @ vectors[i]
            best = int(np.argmax(sims))
            if sims[best] >= cutoff:
                leader_of[text] = leader_of[items[pool[best]]]
                continue
        leader_of[text] = text
    return leader_of


def newest_aggregate(model, obj):
    """The newest aggregate file of this model for this object (names matched ignoring case), or None."""
    prefix = f"{model}_{obj.replace(' ', '_')}_aggregate_".lower()
    files = sorted(f for f in OUT.glob("*.json") if f.name.lower().startswith(prefix))
    return files[-1] if files else None


def aggregate(model, obj):
    """Merge every common-use graph file of `obj` that `model` wrote and graphed itself."""
    # one graph file per raw draw (if a draw was graphed twice, the latest graph file is used)
    draws, found = {}, set()
    for f in sorted(GRAPHS.rglob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        found.add((d["parser_model"], d["generator_model"], d["object"]))
        if (d["parser_model"] == model and d["generator_model"] == model
                and d["object"].lower() == obj.lower()):
            draws[d["raw_file"]] = (f.name, d)
    if not draws:
        print(f"No graph files in {GRAPHS} for model={model!r}, object={obj!r}.")
        print("Found (parser, generator, object):", sorted(found) or "nothing")
        return None

    # read every graph: per draw, a list of ([(kind, wording), ...] per node id, edges)
    unreadable = 0
    parsed = []
    for _, d in draws.values():
        draw_graphs = []
        for g in d["graphs"]:
            graph = read_graph(g["reply"])
            if not graph or not isinstance(graph.get("nodes"), list):
                unreadable += 1
                continue
            node = {}
            for n in graph["nodes"]:
                kind = "obj" if n["id"] == "obj" else "use" if str(n["id"]).lower().startswith("use") else "step"
                node[n["id"]] = (kind, norm(n["concept"]), n["concept"])
            edges = [(e["source"], e["relation"], e["target"]) for e in graph.get("edges", [])
                     if e.get("source") in node and e.get("target") in node]
            draw_graphs.append((node, edges))
        parsed.append(draw_graphs)

    # wording frequency (draws containing it), then merge similar wordings within each kind
    freq, shown = Counter(), {}
    for draw_graphs in parsed:
        seen = {(k, w) for node, _ in draw_graphs for k, w, _ in node.values() if k != "obj"}
        freq.update(seen)
        for node, _ in draw_graphs:
            for k, w, original in node.values():
                shown.setdefault((k, w), original)
    leader_of = {}
    for kind, cutoff in (("use", CUTOFF_USE), ("step", CUTOFF_STEP)):
        items = sorted((w for k, w in freq if k == kind), key=lambda w: (-freq[(kind, w)], w))
        for w, leader in cluster(items, cutoff, any_member=(kind == "step" and STEP_MATCH_ANY_MEMBER)).items():
            leader_of[(kind, w)] = (kind, leader)

    # one networkx graph per draw on the merged groups; add them up
    # An edge is a pair of groups (source -> target); the relation label is not part of its identity,
    # because the parser words the same link with different relations. The labels are kept as a tally.
    master = nx.DiGraph()
    for draw_graphs in parsed:
        g = nx.MultiDiGraph()
        for node, edges in draw_graphs:
            key = {i: ("obj", "") if kind == "obj" else leader_of[(kind, w)] for i, (kind, w, _) in node.items()}
            g.add_nodes_from(key.values())
            for s, relation, t in edges:
                if key[s] != key[t]:
                    g.add_edge(key[s], key[t], key=relation)
        for n in g.nodes:
            master.add_node(n, count=master.nodes[n]["count"] + 1 if n in master else 1)
        for a, b in set(g.edges()):
            if not master.has_edge(a, b):
                master.add_edge(a, b, count=0, relations=Counter())
            master[a][b]["count"] += 1
        for a, b, relation in g.edges(keys=True):
            master[a][b]["relations"][relation] += 1

    # readable ids: obj, use_1, ..., n1, ... ; each group is named by its most frequent wording
    ids, nodes, numbered = {}, [], Counter()
    for key in sorted(master.nodes, key=lambda k: (-master.nodes[k]["count"], k)):
        kind = key[0]
        numbered[kind] += 1
        ids[key] = "obj" if kind == "obj" else f"use_{numbered[kind]}" if kind == "use" else f"n{numbered[kind]}"
        concept = obj if kind == "obj" else shown[key]
        nodes.append({"id": ids[key], "concept": concept, "count": master.nodes[key]["count"]})
    edges = []
    for a, b, data in sorted(master.edges(data=True), key=lambda e: -e[2]["count"]):
        tally = sorted(data["relations"].items(), key=lambda kv: (-kv[1], kv[0]))
        edges.append({"source": ids[a], "target": ids[b], "relation": tally[0][0],   # most common label
                      "count": data["count"], "relations": dict(tally)})

    members = defaultdict(list)
    for (kind, w), (_, leader) in leader_of.items():
        if kind != "obj":
            members[(kind, leader)].append(shown[(kind, w)])
    groups = [{"kind": k, "name": shown[(k, l)], "wordings": sorted(set(m))}
              for (k, l), m in members.items() if len(set(m)) > 1]

    result = {"model": model, "object": obj, "n_draws": len(draws), "unreadable_graphs": unreadable,
              "cutoffs": {"use": CUTOFF_USE, "step": CUTOFF_STEP}, "embedding_model": EMBEDDING_MODEL,
              "source_files": [name for name, _ in draws.values()],
              "nodes": nodes, "edges": edges, "merged_groups": groups}
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"{model}_{obj.replace(' ', '_')}_aggregate_{stamp}.json"
    (OUT / name).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    before = {k: sum(1 for kk, _ in freq if kk == k) for k in ("use", "step")}
    after = {k: sum(1 for n in master.nodes if n[0] == k) for k in ("use", "step")}
    print(f"saved {name}: {len(draws)} draws" + (f", {unreadable} unreadable graphs skipped" if unreadable else ""))
    print(f"  uses:  {before['use']} wordings -> {after['use']} after merging")
    print(f"  steps: {before['step']} wordings -> {after['step']} after merging")
    print(f"  {len(edges)} edges. Merged groups (check these, then adjust the cutoffs at the top if needed):")
    for g in groups:
        print(f"  [{g['kind']}] {g['name']}  <-  {', '.join(w for w in g['wordings'] if w != g['name'])}")
    return result


if __name__ == "__main__":
    # aggregate(model, object) for each one you want.
    for obj in ["Shoe", "Spoon", "Pillow", "Candle", "Magnet"]:
        aggregate("gpt_terra", obj)