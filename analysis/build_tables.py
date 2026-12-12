"""Step 0: rebuild the tables the analysis needs from the raw model outputs into data_organized/. Run once, before anything else."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "generation"), str(ROOT / "visualizers")]

from config import HUMAN_STUDY_DIR, JUDGES_DIR, RAW_DIR, VERBOSITY_DIR
from score_arm3 import arm3_score
from show_judges import arm3_numbers, raw_name, read_reply, score_1_to_5

OUT = ROOT / "data_organized"
RATINGS, EXPANDED = HUMAN_STUDY_DIR / "human_ratings.csv", HUMAN_STUDY_DIR / "human_expanded.csv"
JUDGES = ["llama", "gpt_luna", "gpt_terra"]
REWRITERS = {"verbose-llama": "llama", "verbose-luna": "gpt_luna", "verbose-terra": "gpt_terra"}
FORM_ORDER = ["gpt_luna", "gpt_terra", "llama"]          # the order the human forms were built in
USE = ["object", "writer", "list", "use number"]         # the columns that identify a candidate use


def norm(text):
    """Lower case, single spaces, no end punctuation (for matching use titles)."""
    return re.sub(r"\s+", " ", str(text).lower()).strip(" .,;:!?")


def score_of(record):
    """The 1 to 5 score in one judge file, or None if the reply has no valid one (arm 3 through score_arm3)."""
    reply = read_reply(record["reply"]) or {}
    if record["arm"] in (0, 1, 2):
        s = score_1_to_5(reply)
    else:
        m1, m2, m3 = arm3_numbers(reply)
        if None in (m1, m2, m3):
            return None
        s = arm3_score(m1, m2, m3)[0]
    return int(s) if s is not None and s == int(s) else None


def read_judgements(folder):
    """One row per readable score in a folder of judge files: the newest file per judge, arm and use."""
    newest = {}
    for f in sorted(folder.glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        if "candidate_model" not in r or "files" not in r:
            continue
        lst = r["files"].get("raw_file") or raw_name(r["judge"], r["files"]["creative_file"])
        key = (r["judge"], r["arm"], r["object"], r["candidate_model"], lst, r["use_number"])
        if key not in newest or r.get("time", "") >= newest[key].get("time", ""):
            newest[key] = r
    rows = [{"object": o, "writer": c, "list": l, "use number": int(n), "use": r["use"].strip(), "judge": j, "arm": a,
             "score": score_of(r)} for (j, a, o, c, l, n), r in sorted(newest.items())]
    return pd.DataFrame(rows).dropna(subset=["score"]).astype({"score": int})


def parse_uses(reply):
    """The list of {"use", "explanation"} in a raw creative reply."""
    t = re.sub(r"^```(?:json)?|```$", "", (reply or "").strip(), flags=re.M).strip()
    try:
        data = json.loads(t)
    except json.JSONDecodeError:
        a, b = t.find("["), t.rfind("]")
        try:
            data = json.loads(t[a:b + 1]) if 0 <= a < b else None
        except json.JSONDecodeError:
            data = None
    if isinstance(data, dict):
        lists = [v for v in data.values() if isinstance(v, list)]
        data = lists[0] if lists else None
    return [{"use": x["use"].strip(), "explanation": str(x.get("explanation", "")).strip()}
            for x in (data if isinstance(data, list) else []) if isinstance(x, dict) and isinstance(x.get("use"), str)]


def add_items(table):
    """Adds the item column (e.g. Brick-01): source, then title, then explanation through human_expanded.csv."""
    h = pd.read_csv(RATINGS, encoding="utf-8-sig")
    e = pd.read_csv(EXPANDED, encoding="utf-8-sig")
    a = table[[*USE, "use"]].drop_duplicates(USE)
    items = []
    for obj, ho in h.groupby("object", sort=True):
        orders = ho.groupby("user id")["prompt"].apply(list)
        if any(o != orders.iloc[0] for o in orders):
            raise ValueError(f"{obj}: the raters' response columns are not in the same order")
        inst = a[a["object"] == obj].copy()
        inst["rank"] = inst["writer"].map({m: i for i, m in enumerate(FORM_ORDER)})
        inst = inst.sort_values(["rank", "list", "use number"]).reset_index(drop=True)
        i = 0
        for pos, title in enumerate(orders.iloc[0], 1):
            while i < len(inst) and norm(inst.loc[i, "use"]) != norm(title):
                i += 1
            if i == len(inst):
                raise ValueError(f"{obj} item {pos} ({title!r}) does not line up with the candidate uses")
            items.append({"object": obj, "item": f"{obj}-{pos:02d}", "title": title, "source": tuple(inst.loc[i, USE])})
            i += 1
    items = pd.DataFrame(items)

    src = {r["source"]: r["item"] for _, r in items.iterrows()}
    by_title = items.groupby(["object", items["title"].map(norm)])["item"].apply(list).to_dict()
    item_of, ambiguous = {}, []
    for _, r in e.iterrows():
        key = (r["object"], r["candidate model"], r["list"], int(r["use number"]))
        if key in src:
            item_of[key] = src[key]
            continue
        cands = by_title.get((r["object"], norm(r["human prompt"])), []) if isinstance(r["human prompt"], str) else []
        if len(cands) == 1:
            item_of[key] = cands[0]
        elif cands:
            ambiguous.append((key, cands))
    if ambiguous:                                       # same title twice in the form: closest explanation wins
        from aggregate import embed
        paths = {p.stem: p for p in RAW_DIR.rglob("*_creative_*.json")}
        cache = {}

        def explanation(lst, n):
            if lst not in cache:
                cache[lst] = parse_uses(json.loads(paths[lst].read_text(encoding="utf-8"))["reply"])
            return cache[lst][n - 1]["explanation"] if 0 < n <= len(cache[lst]) else ""

        source = items.set_index("item")["source"]
        for key, cands in ambiguous:
            v = embed([explanation(key[2], key[3])] + [explanation(source[c][2], source[c][3]) for c in cands])
            item_of[key] = cands[int(np.argmax(v[1:] @ v[0]))]
    keys = list(map(tuple, table[USE].to_numpy().tolist()))
    return table.assign(item=[item_of.get(k) for k in keys])


def judge_table():
    """data_organized/judgements.csv: one row per score of arms 0 to 3, with its item."""
    t = add_items(read_judgements(JUDGES_DIR))
    t = t[["object", "item", "writer", "list", "use number", "use", "judge", "arm", "score"]]
    t.to_csv(OUT / "judgements.csv", index=False, encoding="utf-8-sig")
    return t


def python_table(judgements):
    """data_organized/python_scores.csv: one row per use and judge, with the Python score (no model calls)."""
    import python_score
    uses = judgements.dropna(subset=["item"]).drop_duplicates(USE)
    want = set(map(tuple, uses[USE].to_numpy().tolist()))
    wide = python_score.score(JUDGES, want).rename(columns={"candidate model": "writer"})
    t = wide.melt(id_vars=[*USE, "use"], value_vars=[f"{j} score" for j in JUDGES], var_name="judge", value_name="score")
    t["judge"] = t["judge"].str.removesuffix(" score")
    t = t.merge(uses[[*USE, "item"]], on=USE, how="left").dropna(subset=["score"]).astype({"score": int})
    t = t[["object", "item", "writer", "list", "use number", "use", "judge", "score"]]
    t.to_csv(OUT / "python_scores.csv", index=False, encoding="utf-8-sig")
    return t


def verbosity_table(judgements, python):
    """data_organized/verbosity_judgements.csv: judge and Python scores of each rewrite and of its original (the first use of that item the rewriter wrote in the main run)."""
    import python_verbosity
    v = read_judgements(VERBOSITY_DIR / "judges")
    v = v[v["writer"].isin(REWRITERS)]
    pos = v["list"].str.extract(r"_creative_(.+?)_(\d\d)_\d{8}-")
    v = v.assign(item=v["object"] + "-" + pos[1], rewriter=v["writer"].map(REWRITERS), version="verbose")
    p = python_verbosity.score(save=False)
    p = p[p["version"].isin(REWRITERS)].dropna(subset=["score"])
    p = p.assign(item=p["object"] + "-" + p["position"].map("{:02d}".format), rewriter=p["version"].map(REWRITERS),
                 version="verbose", arm="python", use=p["version"] + " " + p["object"] + "-" + p["position"].map("{:02d}".format))
    v = v.assign(use=v["writer"] + " " + v["item"])

    main = pd.concat([judgements, python.assign(arm="python")])
    first = (judgements.dropna(subset=["item"]).sort_values(["list", "use number"])
             .drop_duplicates(["item", "writer"])[[*USE, "item"]])
    orig = main.merge(first[USE], on=USE)
    orig = orig.assign(rewriter=orig["writer"], version="original", use=orig["list"] + " #" + orig["use number"].astype(str))
    arms = set(map(tuple, v[["judge", "arm"]].to_numpy().tolist())) | {(j, "python") for j in JUDGES}
    orig = orig[[(j, a) in arms for j, a in zip(orig["judge"], orig["arm"])]]

    cols = ["object", "item", "use", "version", "rewriter", "judge", "arm", "score"]
    t = pd.concat([v[cols], p[cols], orig[cols]], ignore_index=True)
    t.to_csv(OUT / "verbosity_judgements.csv", index=False, encoding="utf-8-sig")
    return t


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    judgements = judge_table()
    python = python_table(judgements)
    verbosity = verbosity_table(judgements, python)
    pd.set_option("display.width", 200)
    print("\njudgements.csv: rows per judge and arm\n" + judgements.pivot_table(index="judge", columns="arm", values="score", aggfunc="size").to_string())
    print(f"uses with no item: {judgements.drop_duplicates(USE)['item'].isna().sum()} of {judgements.drop_duplicates(USE).shape[0]}")
    print("\npython_scores.csv: rows per judge\n" + python.groupby("judge").size().to_string())
    print(f"uses with no item: {python.drop_duplicates(USE)['item'].isna().sum()} of {python.drop_duplicates(USE).shape[0]}")
    print("\nverbosity_judgements.csv: rows per judge and arm (version, rewriter)\n"
          + verbosity.pivot_table(index=["judge", "arm"], columns=["version", "rewriter"], values="score", aggfunc="size").to_string())
    print(f"uses with no item: {verbosity.drop_duplicates('use')['item'].isna().sum()} of {verbosity['use'].nunique()}")
