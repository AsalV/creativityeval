"""
Find the judge files in Model_Outputs/judges/ whose reply has no readable score, list them, and open each one.

  find_unreadable(open_files=True)    prints every unreadable file (judge, arm, object, use, why) and opens it

Only the newest file per use is checked (the one show_judges.py uses).
"Readable" is the same rule show_judges.py uses: arms 0, 1 and 2 need "score" 1 to 5; arm 3 needs
metric_1_score and metric_3_score as numbers and metric_2_pass as true/false.
Files open in your default program for .json (on Windows). Run `python find_unreadable.py`.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "visualizers"))   # show_judges.py

from show_judges import arm3_numbers, latest_judgements, read_reply, score_1_to_5


def why_unreadable(r):
    """None if the reply has a readable score, else a short reason."""
    reply = read_reply(r["reply"])
    cut = "cut off at the token limit" if r.get("finish_reason") == "length" else None
    if reply is None:
        return cut or "no JSON object could be read from the reply"
    if r["arm"] in (0, 1, 2):
        return None if score_1_to_5(reply) is not None else cut or f"score is {reply.get('score')!r}, not 1 to 5"
    m1, m2, m3 = arm3_numbers(reply)
    missing = [k for k, v in (("metric_1_score", m1), ("metric_3_score", m3), ("metric_2_pass", m2)) if v is None]
    return (cut or "missing or wrong: " + ", ".join(missing)) if missing else None


def find_unreadable(open_files=True):
    latest, _ = latest_judgements()
    bad = [(f, r, why) for f, r in latest if (why := why_unreadable(r))]
    print(f"{len(bad)} unreadable of {len(latest)} judgements\n")
    for f, r, why in sorted(bad, key=lambda x: x[0].name):
        print(f"{r['judge']:<10} arm {r['arm']}  {r['object']:<7} cand {r['candidate_model']:<10} use {r['use_number']:<3} "
              f"finish={r.get('finish_reason')}  tokens={r.get('tokens')}\n    {why}\n    {f.name}")
        if open_files:
            code = shutil.which("code")           # VS Code, if it is on the PATH; otherwise the default program
            if code:
                subprocess.run([code, str(f)], check=False)
            else:
                os.startfile(f)
    return bad


if __name__ == "__main__":
    find_unreadable(open_files=True)
