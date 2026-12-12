"""
The Python score (as python_score.py) for every verbosity graph.
check_claims() is PAID (Haiku, unanswered claims only; answers in Model_Outputs/link_checks/verbosity/).
Everything else is free. score() returns the table; analysis/build_tables.py uses it.
"""

import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent            # the repo root: config.py, prompts.py, .env
sys.path[:0] = [str(ROOT), str(ROOT / "visualizers")]   # config.py, prompts.py; show_graph.py, show_judges.py

import aggregate as ag
import prompts
from check_links import CLAIMS as MAIN_CLAIMS, LINK_CHECKER, SETTINGS, WORKERS, ask_and_save, chain
from config import HERE, LINK_CHECKS_DIR, PRICES, VERBOSITY_DIR
from python_score import COLUMNS, load_prior, score_use
from show_graph import clean_graph, read_graph

GRAPHS = VERBOSITY_DIR / "graphs"
OUT = HERE / "python_basis" / "verbosity"
LINKS, CLAIMS, SCORES = LINK_CHECKS_DIR / "verbosity" / "links.csv", LINK_CHECKS_DIR / "verbosity" / "claims.csv", OUT / "python_scores.csv"
KEY = ["judge", "version", "object", "position"]


def uses():
    """One row per verbosity graph: judge, version, object, position, use, graph file (the newest if repeated)."""
    rows = {}
    for f in sorted(GRAPHS.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        pos = int(re.search(r"_creative_.+?_(\d\d)_\d{8}-", d["raw_file"]).group(1))
        rows[(d["parser_model"], d["generator_model"], d["object"], pos)] = {
            "judge": d["parser_model"], "version": d["generator_model"], "object": d["object"], "position": pos,
            "use": d["graphs"][0]["use"], "graph file": f.name}
    return pd.DataFrame(rows.values())


def _graph(file):
    """The cleaned graph (nodes, edges) of a verbosity graph file, or None if unreadable. Used by extract_links and score."""
    g = read_graph(json.loads((GRAPHS / file).read_text(encoding="utf-8"))["graphs"][0]["reply"])
    return clean_graph(g) if g else None


def extract_links():
    """links.csv: one row per link of every verbosity graph's chain."""
    rows = []
    for _, u in uses().iterrows():
        g = _graph(u["graph file"])
        if not g:
            continue
        nodes, edges = g
        concept = {n["id"]: n["concept"] for n in nodes}
        for e in chain({"nodes": nodes, "edges": edges}) or []:
            claim = prompts.render_link_claim(concept[e["source"]], e["relation"], concept[e["target"]])
            rows.append({**{c: u[c] for c in KEY}, "use": u["use"], "graph file": u["graph file"], "source": concept[e["source"]],
                         "target": concept[e["target"]], "relation": e["relation"], "claim": claim,
                         "claim key": f"{u['object']}|{ag.norm(claim)}"})
    links = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    links.to_csv(LINKS, index=False, encoding="utf-8-sig")
    print(f"saved {LINKS}: {len(links)} links, {links['claim key'].nunique()} unique claims")
    return links


def _answers():
    """Every answered claim: the main run's claims.csv and this run's, one row per claim key. Used by check_claims and score."""
    parts = [pd.read_csv(p, encoding="utf-8-sig") for p in (MAIN_CLAIMS, CLAIMS) if p.exists() and p.stat().st_size]
    return pd.concat(parts).drop_duplicates("claim key", keep="last") if parts else pd.DataFrame(columns=["claim key", "p_truth"])


def check_claims(workers=WORKERS):
    """PAID. Asks Haiku every claim of links.csv not answered yet (in either claims file); appends to verbosity/claims.csv."""
    links = pd.read_csv(LINKS, encoding="utf-8-sig")
    todo = links[~links["claim key"].isin(set(_answers()["claim key"]))].drop_duplicates("claim key")
    reuse = links["claim key"].nunique() - len(todo)
    print(f"{links['claim key'].nunique()} unique claims: {reuse} already answered, {len(todo)} to ask x "
          f"{SETTINGS['link_repeats']} = {len(todo) * SETTINGS['link_repeats']} requests "
          f"(at most about ${len(todo) * SETTINGS['link_repeats'] * 409 / 1e6 * PRICES[LINK_CHECKER][1]:.2f}), {workers} at once")
    ask_and_save(todo, CLAIMS, workers, every=500)


def score(save=True):
    """python_scores.csv: the Python score of every verbosity graph (columns as in python_score.py, one row per use)."""
    links = pd.read_csv(LINKS, encoding="utf-8-sig").merge(_answers()[["claim key", "p_truth"]], on="claim key", how="left")
    by_use = {k: g for k, g in links.groupby(KEY)}
    priors, rows = {}, []
    for _, u in uses().iterrows():
        j, obj = u["judge"], u["object"]
        if (j, obj) not in priors:
            priors[(j, obj)] = load_prior(j, obj)
        rows.append({**{c: u[c] for c in KEY}, "use": u["use"],
                     **score_use(u["use"], _graph(u["graph file"]), priors[(j, obj)], by_use.get(tuple(u[c] for c in KEY)))})
    t = pd.DataFrame(rows).reindex(columns=[*KEY, "use", *COLUMNS])
    if save:
        SCORES.parent.mkdir(parents=True, exist_ok=True)
        t.to_csv(SCORES, index=False, encoding="utf-8-sig")
        print(f"saved {SCORES} ({len(t)} uses, {t['score'].notna().sum()} scored)")
    print(t.pivot_table(index="judge", columns="version", values="score", aggfunc="mean").round(3).to_string())
    return t


if __name__ == "__main__":
    extract_links()     # free
    check_claims()      # PAID: only the claims not already answered (prints the count and cost first)
    score()             # free
