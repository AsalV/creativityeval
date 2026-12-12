"""Unified statistics: cluster bootstrap over items, pooled Kendall tau-b, Holm. Functions only."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT)]

from config import HUMAN_STUDY_DIR, SHORT

DATA = ROOT / "data_organized"
OUT = ROOT / "analysis"
N_BOOT, SEED = 10_000, 0
LEVELS = [1, 2, 3, 4, 5]
JUDGES = list(SHORT.values())                    # llama, luna, terra
ARMS = [0, 1, 2, 3]


def load_scores():
    """The long table (object, item, use, group, score) from data_organized/ and the human ratings."""
    j = pd.read_csv(DATA / "judgements.csv", encoding="utf-8-sig")
    p = pd.read_csv(DATA / "python_scores.csv", encoding="utf-8-sig")
    v = pd.read_csv(DATA / "verbosity_judgements.csv", encoding="utf-8-sig")
    h = pd.read_csv(HUMAN_STUDY_DIR / "human_ratings.csv", encoding="utf-8-sig")

    j = j.assign(name=j["judge"].map(SHORT) + " arm " + j["arm"].astype(str))
    p = p.assign(name="python " + p["judge"].map(SHORT))
    v = v.assign(name=np.where(v["arm"] == "python", "python " + v["judge"].map(SHORT),
                               v["judge"].map(SHORT) + " arm " + v["arm"].astype(str)))
    parts = []
    for t in (j, p):
        t = t.assign(use=t["list"] + " #" + t["use number"].astype(str))
        parts.append(t.assign(group=t["name"]))
        parts.append(t.assign(group=t["name"] + " writer " + t["writer"].map(SHORT)))
    parts.append(v.assign(group=v["name"] + " " + v["version"] + " by " + v["rewriter"].map(SHORT)))

    h = h.assign(pos=h.groupby(["object", "user id"]).cumcount() + 1)
    h = h.assign(item=h["object"] + "-" + h["pos"].map("{:02d}".format))
    parts.append(h.groupby(["object", "item"], as_index=False)["score"].mean().assign(group="human"))
    for rater, own in h.groupby("user id"):
        parts.append(own.assign(group=f"rater {rater}"))
        others = h[h["item"].isin(own["item"]) & (h["user id"] != rater)]
        parts.append(others.groupby(["object", "item"], as_index=False)["score"].mean().assign(group=f"human without rater {rater}"))

    table = pd.concat(parts, ignore_index=True)
    table["use"] = table["use"].fillna(table["item"])
    return table[["object", "item", "use", "group", "score"]]


def item_list(table):
    """The items of a table in sorted order: the order of the columns of the weight matrix W."""
    return table[["object", "item"]].drop_duplicates().sort_values("item").reset_index(drop=True)


def resample(items, rng):
    """One bootstrap resample of items within each object: how often each item of item_list() is drawn."""
    counts = np.zeros(len(items))
    for idx in items.groupby("object").groups.values():
        counts[idx] = np.bincount(rng.integers(0, len(idx), len(idx)), minlength=len(idx))
    return counts


def holm(p):
    """Holm-adjusted p for one family."""
    p = np.asarray(p, float)
    adj, running = np.empty_like(p), 0.0
    for rank, k in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (len(p) - rank) * p[k]))
        adj[k] = running
    return adj


def per_item(rows, items, human=None):
    """Per item (rows of the matrix W): number of uses, sum and sum of squares of the scores, count per level, mean, and the mean absolute error from the human mean."""
    g = rows.groupby("item")["score"]
    a = pd.DataFrame({"n": g.size(), "s": g.sum(), "ss": g.apply(lambda x: (x ** 2).sum()), "mean": g.mean()})
    for level in LEVELS:
        a[f"l{level}"] = g.apply(lambda x: (x == level).sum())
    if human is not None:
        err = (rows["score"] - rows["item"].map(human.groupby("item")["score"].mean())).abs()
        a["mae"] = err.groupby(rows["item"]).mean()
    return a.reindex(items)


def _weighted(W, col, a):
    """Sum of a per-item column under the item weights W, over the items the group has."""
    v = a[col].to_numpy(float)
    ok = ~np.isnan(v)
    return W[:, ok] @ v[ok]


def ratio_diff(a, b, col, W):
    """b minus a of column `col` per use: col "s" gives the mean score, "l<level>" the share of scores at that level."""
    return _weighted(W, col, b) / _weighted(W, "n", b) - _weighted(W, col, a) / _weighted(W, "n", a)


def sd_diff(a, b, W):
    """Standard deviation of b minus a."""
    def sd(x):
        n, s, ss = _weighted(W, "n", x), _weighted(W, "s", x), _weighted(W, "ss", x)
        return np.sqrt(np.maximum(ss - s ** 2 / n, 0) / (n - 1))
    return sd(b) - sd(a)


def tau(a, b, W, objects):
    """Pooled tau-b between the two groups' mean score per item: pair counts within each object, summed, one formula."""
    x, y = a["mean"].to_numpy(float), b["mean"].to_numpy(float)
    tot = {k: 0.0 for k in ("C", "D", "Tx", "Ty", "N")}
    for idx in objects:
        ok = idx[~np.isnan(x[idx]) & ~np.isnan(y[idx])]
        w = W[:, ok]
        sx, sy = np.sign(x[ok][:, None] - x[ok][None, :]), np.sign(y[ok][:, None] - y[ok][None, :])
        q = lambda M: 0.5 * np.einsum("bi,ij,bj->b", w, M.astype(float), w)
        m = w.sum(1)
        tot["C"] += q(sx * sy > 0)
        tot["D"] += q(sx * sy < 0)
        tot["Tx"] += q(sx == 0) - 0.5 * m
        tot["Ty"] += q(sy == 0) - 0.5 * m
        tot["N"] += m * (m - 1) / 2
    with np.errstate(all="ignore"):
        return (tot["C"] - tot["D"]) / np.sqrt((tot["N"] - tot["Tx"]) * (tot["N"] - tot["Ty"]))


def mae_diff(a, b, W):
    """Mean absolute error of b from the human mean minus a's (per use, then the mean over the item's uses, then over items)."""
    def mae(x):
        ok = ~np.isnan(x["mae"].to_numpy(float))
        return _weighted(W, "mae", x) / W[:, ok].sum(1)
    return mae(b) - mae(a)


def compare(table, first, second, stats, W):
    """Runs each statistic on the data and on the resamples (rows of W) for groups first and second; estimate, 95% interval and p per statistic."""
    items = item_list(table)
    objects = [np.asarray(idx) for idx in items.groupby("object").groups.values()]
    human = table[table["group"] == "human"]
    a = per_item(table[table["group"] == first], items["item"], human)
    b = per_item(table[table["group"] == second], items["item"], human)
    h = per_item(human, items["item"])
    fns = {"mean": lambda w: ratio_diff(a, b, "s", w), "sd": lambda w: sd_diff(a, b, w), "mae": lambda w: mae_diff(a, b, w),
           "tau": lambda w: tau(a, b, w, objects), "tau_diff": lambda w: tau(h, b, w, objects) - tau(h, a, w, objects),
           **{f"share {k}": (lambda w, k=k: ratio_diff(a, b, f"l{k}", w)) for k in LEVELS}}
    names = [n for s in stats for n in ([f"share {k}" for k in LEVELS] if s == "share" else [s])]
    rows = []
    for name in names:
        est = float(fns[name](np.ones((1, len(items))))[0])
        boot = fns[name](W)
        p = 2 * min(np.mean(boot <= 0), np.mean(boot >= 0))
        rows.append({"first": first, "second": second, "statistic": name, "estimate": est,
                     "95% low": np.percentile(boot, 2.5), "95% high": np.percentile(boot, 97.5),
                     "p": min(1.0, max(p, 1 / len(W)))})
    return rows


def run(name, table, pairs, stats):
    """compare() for every pair, Holm per statistic, saves analysis/<name>.csv and prints how many rows are significant."""
    rng = np.random.default_rng(SEED)
    items = item_list(table)
    W = np.array([resample(items, rng) for _ in range(N_BOOT)])
    res = pd.DataFrame([r for first, second in pairs for r in compare(table, first, second, stats, W)])
    res["p (Holm)"] = res.groupby("statistic")["p"].transform(holm)
    res["sig"] = pd.cut(res["p (Holm)"], [-1, .001, .01, .05, 2], labels=["***", "**", "*", ""]).astype(str)
    OUT.mkdir(exist_ok=True)
    res.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(f"{name}: {(res['sig'] != '').sum()} of {len(res)} rows significant (Holm p < .05)")
    return res
