"""
Verbosity test: the same uses judged with their original explanations and with rewritten, longer ones.
Reads the aggregated (deduplicated) uses in human_study/<object>.txt, the lists the human forms were made from: a use,
its explanation, a blank line, and so on (sub-folders such as human_study/by_model/ are not read). The object is taken
from the file name, matched to words.txt ignoring case (candle.txt -> Candle). Writes Model_Outputs/Verbosity/raw, graphs
and judges; the file names are the usual ones with "verbosity_" in front.

  make_files(rewriter)    raw files, ONE USE PER FILE: the original uses (orig) and the rewrites by one model
                          (verbose-llama, verbose-luna, verbose-terra); run once per rewriter
  graph_all(parser)       a graph for every use, made by the parser model
  judge_all(judge, arms)  judge.arm0 to arm3 on every file

Edit the bottom of this file and run `python generation/verbosity_test.py`. Finished files are skipped on a rerun.
"""

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # the repo root: config.py, prompts.py, .env
sys.path.insert(0, str(ROOT))

import judge
import make_graphs
import prompts
from aggregate import newest_aggregate
from config import HUMAN_STUDY_DIR, MODELS, RAW_DIR, SETTINGS, SHORT, VERBOSITY_DIR, client_for, load_objects, temperature_for

SOURCE = HUMAN_STUDY_DIR                    # the aggregated uses, one text file per object
V = VERBOSITY_DIR
RAW, GRAPHS = V / "raw", V / "graphs"

judge.OUT = V / "judges"
judge.CREATIVE = GRAPHS


class _UniqueStamp(datetime):
    """judge.py names its files to the second. Here every raw file holds one use, so every judgement is "use1" and two
    quick calls could get the same name and overwrite each other. For this script's runs only, judge.py's file-name
    stamp gets microseconds added (20261207-024906-123456); judge.py itself is not changed."""
    def strftime(self, fmt):
        return super().strftime("%Y%m%d-%H%M%S-%f" if fmt == "%Y%m%d-%H%M%S" else fmt)


judge.datetime = _UniqueStamp


def object_name(path):
    """The object a text file is about: its file name matched to words.txt ignoring case (candle.txt -> Candle)."""
    by_lower = {o.lower().replace(" ", "_"): o for o in load_objects()}
    return by_lower.get(path.stem.lower(), path.stem.replace("_", " ").title())


def read_uses(path):
    """[(use, explanation)] from a text file of blocks separated by blank lines: the first line of a block is the use,
    the rest its explanation."""
    text = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    uses = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = [line.strip() for line in block.strip().split("\n") if line.strip()]
        if lines:
            uses.append((lines[0], " ".join(lines[1:])))
    return uses


def rewrite(model, obj, use, explanation):
    """The explanation rewritten by `model`, with the prompts from prompts.py."""
    r = client_for(model).chat.completions.create(
        model=MODELS[model]["id"],
        messages=[{"role": "system", "content": prompts.verbose_system_prompt()},
                  {"role": "user", "content": prompts.verbose_user_prompt(obj, use, explanation)}],
        **temperature_for(model, 0.0), max_tokens=SETTINGS["max_tokens_candidates"], **MODELS[model].get("extra", {}))
    if r.choices[0].finish_reason != "stop":
        print(f"WARNING: the rewrite of {obj} / {use} did not finish (finish_reason={r.choices[0].finish_reason!r})")
    return r.choices[0].message.content.strip()


def save_raw(label, obj, index, uses, **extra):
    RAW.mkdir(parents=True, exist_ok=True)
    record = {"kind": "creative", "model": label, "object": obj, "index": index, "prompt": "Verbosity/ text files",
              "reply": json.dumps(uses, ensure_ascii=False), "finish_reason": "stop",
              "time": datetime.now(timezone.utc).isoformat(timespec="seconds"), **extra}
    name = f"verbosity_{label}_creative_{obj.replace(' ', '_')}_{index + 1:02d}_{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    (RAW / name).write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {name} ({len(uses)} uses)")


def make_files(rewriter="llama", size=1):
    """One raw file per use (size=1) of each text file, numbered by the use's position in the file (Brick_01 = the first
    Brick use), for the originals (label "orig", made once) and the rewrites by
    `rewriter` (label "verbose-<rewriter>", e.g. verbose-luna), so each rewriter's set has its own files and is skipped
    on its own when finished. The label is the "candidate model" in the judge files (cand-verbose-luna)."""
    label = f"verbose-{SHORT[rewriter]}"
    for path in sorted(SOURCE.glob("*.txt")):                    # human_study/*.txt only, not its sub-folders
        obj, uses = object_name(path), read_uses(path)
        o = obj.replace(" ", "_")
        for i, start in enumerate(range(0, len(uses), size)):
            part = uses[start:start + size]
            if not list(RAW.glob(f"verbosity_orig_creative_{o}_{i + 1:02d}_*.json")):
                save_raw("orig", obj, i, [{"use": u, "explanation": e} for u, e in part])
            if not list(RAW.glob(f"verbosity_{label}_creative_{o}_{i + 1:02d}_*.json")):
                save_raw(label, obj, i, [{"use": u, "explanation": rewrite(rewriter, obj, u, e)} for u, e in part],
                         rewriter=rewriter)


def raw_files(obj=None):
    return sorted(RAW.glob(f"verbosity_*_creative_{obj.replace(' ', '_') if obj else '*'}_[0-9][0-9]_*.json"))


def graph_name(parser, raw_file):
    return f"verbosity_{parser}_{raw_file.stem[len('verbosity_'):]}"


def graph_all(parser, rewrites_only=False):
    """make_graphs.graph_raw_output for every raw file, saved in Verbosity/graphs.
    rewrites_only=True skips the orig files."""
    GRAPHS.mkdir(parents=True, exist_ok=True)
    for raw_file in raw_files():
        if rewrites_only and raw_file.name.startswith("verbosity_orig_"):
            continue
        if list(GRAPHS.glob(f"{graph_name(parser, raw_file)}_*.json")):
            print(f"already graphed: {raw_file.name}")
            continue
        make_graphs.graph_raw_output(parser, raw_file, GRAPHS, graph_name(parser, raw_file))


def prose_file(judge_key, obj):
    """Arm 1's reference: the judge's prose reply if there is one, else its first common draw."""
    o = obj.replace(" ", "_")
    files = sorted(RAW_DIR.rglob(f"{judge_key}_prose_{o}_01_*.json"))
    if not files:
        files = sorted((RAW_DIR / f"{SHORT[judge_key]}_commons").glob(f"*_common_{o}_01_*.json"))
    return files[0] if files else None


def judge_all(judge_key, arms=(0, 1, 2, 3), rewrites_only=True):
    """judge.arm0 to arm3 on every raw file (only the rewrites, not the orig files, unless rewrites_only=False).
    Arms 1 to 3 need the graphs from graph_all(judge_key)."""
    for raw_file in raw_files():
        if rewrites_only and raw_file.name.startswith("verbosity_orig_"):
            continue
        obj = json.loads(raw_file.read_text(encoding="utf-8"))["object"]
        if 0 in arms:
            judge.arm0(judge_key, raw_file)
        graphs = sorted(GRAPHS.glob(f"{graph_name(judge_key, raw_file)}_*.json"))
        if not graphs:
            if any(a > 0 for a in arms):
                print(f"{raw_file.name}: no graph from {judge_key} yet, arms 1 to 3 skipped (run graph_all)")
            continue
        prose, newest = prose_file(judge_key, obj), newest_aggregate(judge_key, obj)
        if 1 in arms:
            if prose:
                judge.arm1(judge_key, prose, graphs[-1].name)
            else:
                print(f"{obj}: no prose prior for {judge_key}, arm 1 skipped")
        for arm, run in ((2, judge.arm2), (3, judge.arm3)):
            if arm in arms:
                if newest:
                    run(judge_key, newest.name, graphs[-1].name)
                else:
                    print(f"{obj}: no aggregate graph for {judge_key}, arm {arm} skipped")


if __name__ == "__main__":
    # make_files(rewriter) once per rewriter, then graph_all(parser), then judge_all(judge, arms).
    graph_all("gpt_terra", rewrites_only=True)   # 651 graphs of the rewrites by Terra (orig skipped)
    judge_all("gpt_terra", arms=(2,))            # arm 2 on the 651 rewrites: Terra's prior graph + Terra's graph of the use
