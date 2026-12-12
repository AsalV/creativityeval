"""
Link checks for the Python score: every link on each use's chain is asked to Haiku as a yes/no claim.
check_claims() is PAID. Outputs Model_Outputs/link_checks/links.csv and claims.csv.
"""

import csv
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import networkx as nx
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent            # the repo root: config.py, prompts.py, .env
sys.path[:0] = [str(ROOT), str(ROOT / "visualizers")]   # config.py, prompts.py; show_graph.py, show_judges.py

import prompts
from aggregate import norm
from config import (CREATIVE_GRAPHS_DIR, JUDGES_DIR, LINK_CHECKS_DIR, MODELS, PRICES, SETTINGS, client_for,
                    temperature_for)
from show_graph import clean_graph, read_graph
from show_judges import raw_name

CREATIVE = CREATIVE_GRAPHS_DIR
ID = ["object", "candidate model", "list", "use number"]   # the columns that identify a candidate use
LINKS, CLAIMS = LINK_CHECKS_DIR / "links.csv", LINK_CHECKS_DIR / "claims.csv"

LINK_CHECKER = "claude_haiku"     # one checker for every judge
MAX_PATHS = 1000
WORKERS = 64                      # claims asked at once by check_claims

TESTS = [("Brick", "brick has the property: conducts radio signals", "no"),
         ("Pillow", "pillow makes this possible: cut through wood", "no"),
         ("Spoon", "stirring results in: generates electricity", "no"),
         ("Brick", "heavy mass makes this possible: hold a door open", "yes"),
         ("Candle", "melted wax results in: sealing an envelope", "yes"),
         ("Shoe", "shoe has the property: waterproof", "borderline")]


def in_scope(judge, want):
    """One row per human-study use (want: the set of their ID tuples): ID columns, use, graph file, graph position. The graph
    comes from J's newest arm-3 judge file for that use (arm 2 if none, never arm 0)."""
    newest = {}
    for f in JUDGES_DIR.glob(f"judge-{judge}_*.json"):
        if "_arm3_" not in f.name and "_arm2_" not in f.name:
            continue
        r = json.loads(f.read_text(encoding="utf-8"))
        key = (r["object"], r["candidate_model"], raw_name(judge, r["files"]["creative_file"]), int(r["use_number"]))
        if key in want and (key not in newest or (r["arm"], r.get("time", "")) > newest[key][:2]):
            newest[key] = (r["arm"], r.get("time", ""), r["files"]["creative_file"], r["use"])
    return pd.DataFrame([{**dict(zip(ID, k)), "use": v[3], "graph file": v[2], "graph position": k[3]}
                         for k, v in sorted(newest.items())])


def chain(graph):
    """The edges on simple paths from obj to use (each edge once), in graph order; [] if use can't be reached from obj;
    None if over MAX_PATHS paths."""
    G = nx.MultiDiGraph()
    G.add_nodes_from(n["id"] for n in graph["nodes"])
    for i, e in enumerate(graph["edges"]):
        G.add_edge(e["source"], e["target"], key=i)
    if "obj" not in G or "use" not in G:
        return []
    keys = set()
    for n, path in enumerate(nx.all_simple_edge_paths(G, "obj", "use")):
        if n >= MAX_PATHS:
            return None
        keys.update(k for _, _, k in path)
    return [graph["edges"][k] for k in sorted(keys)]


def ask_claim(checker, obj, claim):
    """One claim asked SETTINGS["link_repeats"] times. Returns yes, n (readable answers), replies, tokens.
    An empty or cut-off reply is unreadable, not a no."""
    yes = n = tokens = 0
    replies = []
    for _ in range(SETTINGS["link_repeats"]):
        r = client_for(checker).chat.completions.create(
            model=MODELS[checker]["id"],
            messages=[{"role": "system", "content": prompts.link_check_system_prompt()},
                      {"role": "user", "content": prompts.link_check_user_prompt(obj, claim)}],
            **temperature_for(checker, SETTINGS["temp_link_check"]),
            max_tokens=SETTINGS["max_tokens_link_check"], **MODELS[checker].get("extra", {}))
        text = r.choices[0].message.content or ""
        replies.append(text)
        tokens += (r.usage.prompt_tokens + r.usage.completion_tokens) if r.usage else 0
        m = re.search(r'"answer"\s*:\s*"(yes|no)"', text, re.I)
        if m and r.choices[0].finish_reason == "stop":
            n += 1
            yes += m.group(1).lower() == "yes"
    return yes, n, replies, tokens


def extract_links(judges, want):
    """links.csv: one row per link of every in-scope use's chain."""
    rows, graphs = [], {}
    for j in judges:
        for _, u in in_scope(j, want).iterrows():
            if u["graph file"] not in graphs:
                graphs[u["graph file"]] = json.loads(next(CREATIVE.rglob(u["graph file"])).read_text(encoding="utf-8"))
            g = read_graph(graphs[u["graph file"]]["graphs"][u["graph position"] - 1]["reply"])
            if not g:
                continue
            nodes, edges = clean_graph(g)
            concept = {n["id"]: n["concept"] for n in nodes}
            for e in chain({"nodes": nodes, "edges": edges}) or []:
                claim = prompts.render_link_claim(concept[e["source"]], e["relation"], concept[e["target"]])
                rows.append({"judge": j, **{c: u[c] for c in ID}, "use": u["use"], "graph file": u["graph file"],
                             "graph position": u["graph position"], "source": concept[e["source"]],
                             "target": concept[e["target"]], "relation": e["relation"], "claim": claim,
                             "claim key": f"{u['object']}|{norm(claim)}"})
    links = pd.DataFrame(rows)
    LINKS.parent.mkdir(parents=True, exist_ok=True)
    links.to_csv(LINKS, index=False, encoding="utf-8-sig")
    print(f"saved {LINKS}: {len(links)} links, {links['claim key'].nunique()} unique claims")
    print(links.groupby("judge").agg(links=("claim", "size"), unique_claims=("claim key", "nunique")).to_string())
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 90)
    for j, g in links.groupby("judge"):
        print(f"\n10 random links, {j}:")
        print(g.sample(min(10, len(g)), random_state=0)[["object", "use", "claim"]].to_string(index=False))
    return links


def _todo(judges):
    """The claims (one row per claim key) of these judges' links not yet answered. Used by test_checker and check_claims."""
    links = pd.read_csv(LINKS, encoding="utf-8-sig")
    links = links[links["judge"].isin(judges)]
    done = set(pd.read_csv(CLAIMS, encoding="utf-8-sig")["claim key"]) if CLAIMS.exists() else set()
    return links[~links["claim key"].isin(done)].drop_duplicates("claim key")


def test_checker():
    """Asks the six test claims. Prints each answer next to the expected one, the tokens per request and the projected
    cost of check_claims. Saves nothing."""
    used = []
    for obj, claim, expected in TESTS:
        yes, n, _, tokens = ask_claim(LINK_CHECKER, obj, claim)
        used.append(tokens / SETTINGS["link_repeats"])
        print(f"{obj:7} {claim:55} expected {expected:10} yes {yes}/{n}")
    per_request = sum(used) / len(used)
    claims = len(_todo(pd.read_csv(LINKS, encoding="utf-8-sig")["judge"].unique()))
    requests = claims * SETTINGS["link_repeats"]
    cost = requests * per_request / 1e6 * PRICES[LINK_CHECKER][1]          # upper bound: every token at the output price
    print(f"\n{per_request:.0f} tokens per request. check_claims: {claims} claims x {SETTINGS['link_repeats']} = {requests} "
          f"requests, about {requests * per_request / 1e6:.2f}M tokens, at most ${cost:.2f} with {LINK_CHECKER}")


def ask_and_save(todo, path, workers, every):
    """PAID. Asks each claim of `todo`, `workers` at once, and appends it to `path` as soon as its answers are in; prints
    progress every `every` claims. A claim whose request fails is not written, so a rerun asks it again."""
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8-sig") as f, ThreadPoolExecutor(workers) as pool:
        w = csv.DictWriter(f, ["checker", "claim key", "object", "claim", "yes", "n", "p_truth", "replies"])
        if new:
            w.writeheader()
        jobs = {pool.submit(ask_claim, LINK_CHECKER, r["object"], r["claim"]): r for _, r in todo.iterrows()}
        failed = 0
        for i, job in enumerate(as_completed(jobs), 1):
            r = jobs[job]
            try:
                yes, n, replies, _ = job.result()
            except Exception as e:
                failed += 1
                print(f"  failed, will be asked again on a rerun: {r['claim']!r}: {str(e)[:150]}")
                continue
            w.writerow({"checker": LINK_CHECKER, "claim key": r["claim key"], "object": r["object"], "claim": r["claim"],
                        "yes": yes, "n": n, "p_truth": (yes + 0.5) / (n + 1), "replies": json.dumps(replies)})
            f.flush()
            if i % every == 0:
                print(f"  {i}/{len(todo)} claims ({failed} failed)", flush=True)
    print(f"done: {len(todo) - failed} claims saved, {failed} failed (rerun to ask them again)")


def check_claims(judges, workers=WORKERS):
    """PAID. Asks every claim key of these judges' links not yet answered and appends it to claims.csv (resumes where it
    stopped)."""
    todo = _todo(judges)
    print(f"{len(todo)} claims to ask x {SETTINGS['link_repeats']} = {len(todo) * SETTINGS['link_repeats']} requests, "
          f"{workers} at once")
    ask_and_save(todo, CLAIMS, workers, every=100)


def reattach():
    """links.csv joined to the answers by claim key (answer columns empty for claims not asked yet)."""
    links = pd.read_csv(LINKS, encoding="utf-8-sig")
    if not CLAIMS.exists():
        return links.assign(p_truth=float("nan"))
    answers = pd.read_csv(CLAIMS, encoding="utf-8-sig").drop_duplicates("claim key", keep="last")
    return links.merge(answers[["claim key", "yes", "n", "p_truth"]], on="claim key", how="left")


if __name__ == "__main__":
    # extract_links(judges, want)                       # free; want = the human-study uses (analysis/build_tables.py)
    test_checker()                                        # a few cents; then STOP: the user checks the test answers
    # check_claims(["llama"])                             # PAID, one judge at a time, only after the user says go
    # check_claims(["gpt_luna"])
    # check_claims(["gpt_terra"])
