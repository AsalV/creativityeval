"""
Arm 3's three numbers to a 1-5 score: share = 0 if m2 is false, else max(0, m1 + m3 - 1), cut into five equal bands.
score_arm3(file) prints and returns (score, share).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the repo root: config.py
from config import JUDGES_DIR

JUDGES = JUDGES_DIR


def arm3_score(m1, m2, m3):
    """The rule above. Returns (score, share) from the three Arm 3 numbers."""
    m1 = min(max(m1, 0), 1)                                  # keep both inside 0 to 1
    m3 = min(max(m3, 0), 1)
    share = max(0, m1 + m3 - 1) if m2 else 0                 # interest as a share of its maximum
    score = 1 + min(4, int(round(share, 6) * 5))             # five equal bands of 0.2 (round() guards float noise)
    return score, share


def score_arm3(file):
    path = Path(file)
    if not path.exists():
        path = JUDGES / file
    record = json.loads(path.read_text(encoding="utf-8"))

    # the judge's reply is JSON; cut it from the first { to the last } (drops a ```json fence, if any)
    text = record["reply"]
    try:
        reply = json.loads(text[text.find("{"): text.rfind("}") + 1])
        m1, m2, m3 = reply["metric_1_score"], reply["metric_2_pass"], reply["metric_3_score"]
        readable = type(m1) in (int, float) and type(m3) in (int, float) and isinstance(m2, bool)
    except (json.JSONDecodeError, KeyError, TypeError):
        readable = False
    if not readable:
        print(f"could not read the three numbers in {path.name}")
        return None

    score, share = arm3_score(m1, m2, m3)

    print(f"{path.name}")
    print(f"  use: {record.get('use', '?')}")
    print(f"  unexpectedness {m1:.2f}, steps sound: {'yes' if m2 else 'NO'}, cheapness {m3:.2f}")
    print(f"  interest = {share:.2f} of the maximum  ->  score {score}")
    return score, share


if __name__ == "__main__":
    # Put in the name of an Arm 3 file from judges/ (or a path) and run.
    score_arm3("judge-llama_cand-llama_arm3_brick_use1_20261117-203823.json")