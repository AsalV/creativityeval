"""Summary tables from analysis/tables/, saved next to them as .csv and .txt: one function per table, named after the test it shows."""

import pandas as pd

from unified_stats import OUT as TABLES, load_scores


def save(t, name):
    """Saves the table as analysis/tables/<name>.csv and .txt."""
    t.to_csv(TABLES / f"{name}.csv", index=False, encoding="utf-8-sig")
    (TABLES / f"{name}.txt").write_text(t.to_string(index=False) + "\n", encoding="utf-8")
    print(f"saved tables/{name}.csv and .txt")


def verbosity_summary():
    """Per scorer and rewriter: original mean, verbose mean, difference with its 95% interval and Holm mark."""
    table = load_scores()
    res = pd.read_csv(TABLES / "verbosity.csv", encoding="utf-8-sig")
    res = res[res["statistic"] == "mean"].fillna({"sig": ""})
    mean = table.groupby("group")["score"].mean()
    items = table.groupby("group")["item"].nunique()
    parts = res["first"].str.extract(r"^(.+) original by (\w+)$")
    t = pd.DataFrame({"scorer": parts[0], "rewriter": parts[1], "items": res["first"].map(items).to_numpy(),
                      "original mean": res["first"].map(mean).round(2).to_numpy(),
                      "verbose mean": res["second"].map(mean).round(2).to_numpy(),
                      "difference": res["estimate"].round(2).to_numpy(),
                      "95% interval": [f"[{lo:+.2f}, {hi:+.2f}]" for lo, hi in zip(res["95% low"], res["95% high"])],
                      "p (Holm)": res["p (Holm)"].round(3).to_numpy(), "sig": res["sig"].to_numpy()})
    save(t, "verbosity_summary")


if __name__ == "__main__":
    verbosity_summary()
