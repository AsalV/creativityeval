"""
Send the judge prompts. Every reply is saved as-is, one file per request, in judges/.

  arm1(judge, prose_file, creative_file)      prose judge: the judge's prose list of common uses (a raw
                                              common-use file) + each creative use -> 1 to 5
  arm2(judge, aggregate_file, creative_file)  graph judge: the prior graph + each candidate graph -> 1 to 5
  arm3(judge, aggregate_file, creative_file)  guided scores: same inputs as arm 2 -> three separate scores

  judge             a key from config.MODELS, e.g. "llama"
  prose_file        a file in raw_outputs/ (the prose common-use reply)
  aggregate_file    a file in common_aggregate/ (the prior graph)
  creative_file     a file in creative_graphs/ (the candidates, one graph per use)
  only=[1, 3]       optional: judge just these uses of the creative file (numbered from 1, as in show_graph)

The judge should be the same model that wrote the prior and graphed the candidates.
File names: judges/judge-<judge>_cand-<candidate model>_arm<N>_<object>_use<K>_<timestamp>.json
Each saved file lists the exact input files used, under "files".
Edit the bottom of this file and run `python generation/judge.py`.
"""

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent            # the repo root: config.py, prompts.py, .env
sys.path[:0] = [str(ROOT), str(ROOT / "visualizers")]   # config.py, prompts.py; show_graph.py, show_judges.py

import prompts
from config import AGGREGATES_DIR, CREATIVE_GRAPHS_DIR, JUDGES_DIR, MODELS, RAW_DIR, SETTINGS, client_for, temperature_for
from show_graph import clean_graph, read_graph

RAW = RAW_DIR
AGGREGATES = AGGREGATES_DIR
CREATIVE = CREATIVE_GRAPHS_DIR
OUT = JUDGES_DIR

_DONE = set()           # keys (judge, arm, creative file, use number) of the uses already judged
_SEEN = set()           # names of the judges/ files already read into _DONE
_FIRST_SCAN = True


def already_judged(judge, arm, creative_name, number):
    """True if a judge file for this exact use already exists in judges/.
    A use not yet known to be done makes judges/ be checked again right before its API call;
    only files not read yet are opened, so this stays fast."""
    global _FIRST_SCAN
    key = (judge, arm, creative_name, number)
    if key in _DONE:
        return True
    for f in OUT.glob("*.json"):
        if f.name in _SEEN:
            continue
        try:
            r = json.loads(f.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError, OSError):
            continue                        # half-written file: read it again on the next check
        _SEEN.add(f.name)
        creative = r.get("files", {}).get("creative_file")
        if creative:
            _DONE.add((r["judge"], r["arm"], creative, r["use_number"]))
    if _FIRST_SCAN:
        _FIRST_SCAN = False
        print(f"{len(_DONE)} judgements already saved; those uses will be skipped")
    return key in _DONE
# --------------------------------------------------------------------------- #
# Loading the inputs
# --------------------------------------------------------------------------- #
def find(folder, name):
    """A file by name (looked up in `folder`, including its subfolders) or by path."""
    path = Path(name)
    if path.exists():
        return path
    found = list(folder.rglob(path.name))
    return found[0] if found else folder / name


def prior_graph(aggregate_file):
    """The prior graph exactly as the graph judges see it: ids, concepts, relations and counts."""
    d = json.loads(find(AGGREGATES, aggregate_file).read_text(encoding="utf-8"))
    nodes = [{"id": n["id"], "concept": n["concept"], "count": n["count"]} for n in d["nodes"]]
    edges = [{"source": e["source"], "target": e["target"], "relation": e["relation"], "count": e["count"]}
             for e in d["edges"]]
    return d, {"nodes": nodes, "edges": edges}


def candidate_graph(reply):
    """A candidate's graph as the judge sees it (ids, concepts, relations), or None if unreadable."""
    graph = read_graph(reply)
    nodes, edges = clean_graph(graph) if graph else ([], [])
    return {"nodes": nodes, "edges": edges} if nodes else None


def candidates(creative_file, only=None):
    """The candidates in a creative-graphs file: (number, use, explanation, graph reply)."""
    path = find(CREATIVE, creative_file)
    d = json.loads(path.read_text(encoding="utf-8"))
    chosen = [(i, g) for i, g in enumerate(d["graphs"], 1) if only is None or i in only]
    return path, d, [(i, g["use"], g["explanation"], g["reply"]) for i, g in chosen]


# --------------------------------------------------------------------------- #
# Sending one request and saving it
# --------------------------------------------------------------------------- #
def send(judge, arm, obj, candidate, creative_path, number, system, user, files, use, explanation):
    """Send one judge request and save it. `candidate` is the model that wrote the creative uses;
    `files` is {label: file name} of the inputs the judge was given (saved so you can find them)."""
    if already_judged(judge, arm, creative_path.name, number):
        return
    r = client_for(judge).chat.completions.create(
        model=MODELS[judge]["id"],
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        **temperature_for(judge, SETTINGS["temp_arms"]),
        max_tokens=SETTINGS["max_tokens_arms"],
        **MODELS[judge].get("extra", {}),
    )
    record = {
        "judge": judge, "candidate_model": candidate, "arm": arm, "object": obj,
        "files": {"creative_file": creative_path.name, **files},
        "use_number": number, "use": use, "explanation": explanation,
        "system_prompt": system, "user_prompt": user,
        "reply": r.choices[0].message.content, "finish_reason": r.choices[0].finish_reason,
        "tokens": {"prompt": r.usage.prompt_tokens, "completion": r.usage.completion_tokens} if r.usage else None,
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    OUT.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"judge-{judge}_cand-{candidate}_arm{arm}_{obj.replace(' ', '_')}_use{number}_{stamp}.json"
    (OUT / name).write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {name}")
    _DONE.add((judge, arm, creative_path.name, number))
    _SEEN.add(name)


def warn_if_mismatch(judge, creative_data, prior_data=None):
    if creative_data["parser_model"] != judge:
        print(f"NOTE: these candidates were graphed by {creative_data['parser_model']}, not {judge}.")
    if prior_data and prior_data["model"] != judge:
        print(f"NOTE: this prior was written by {prior_data['model']}, not {judge}.")


# --------------------------------------------------------------------------- #
# The three arms
# --------------------------------------------------------------------------- #

def arm0(judge, raw_creative_file, only=None):
    """Arm 0, no-prior judge: each creative use and its explanation, with no reference at all.
    Reads the raw creative output (raw_outputs/), so no graphs are needed."""
    path = find(RAW, raw_creative_file)
    raw = json.loads(path.read_text(encoding="utf-8"))
    text = re.sub(r"^```(?:json)?|```$", "", raw["reply"].strip(), flags=re.M).strip()
    try:
        uses = json.loads(text)
    except json.JSONDecodeError:
        print(f"skipped {path.name}: reply is not a JSON list")
        return
    for number, u in enumerate(uses, 1):                      # numbered like the graphs: position in the list
        if only is None or number in only:
            send(judge, 0, raw["object"], raw["model"], path, number,
                 prompts.arm0_system_prompt(),
                 prompts.arm0_user_prompt(raw["object"], u["use"], u["explanation"]),
                 {"raw_file": path.stem}, u["use"], u["explanation"])
            
def arm1(judge, prose_file, creative_file, only=None):
    """Arm 1, prose judge: the prose list of common uses + each creative use and its explanation."""
    prose = json.loads(find(RAW, prose_file).read_text(encoding="utf-8"))
    path, d, cands = candidates(creative_file, only)
    warn_if_mismatch(judge, d)
    if prose["model"] != judge:
        print(f"NOTE: this prose reference was written by {prose['model']}, not {judge}.")
    if prose["finish_reason"] != "stop":
        print(f"NOTE: this prose reference ended with finish_reason={prose['finish_reason']!r}, so it may be cut off.")
    for number, use, explanation, _ in cands:
        send(judge, 1, d["object"], d["generator_model"], path, number,
             prompts.arm1_system_prompt(),
             prompts.arm1_user_prompt(d["object"], prose["reply"], use, explanation),
             {"prose_file": Path(prose_file).name}, use, explanation)


def _graph_arm(arm, judge, aggregate_file, creative_file, only):
    prior_data, prior = prior_graph(aggregate_file)
    path, d, cands = candidates(creative_file, only)
    warn_if_mismatch(judge, d, prior_data)
    system = prompts.arm2_system_prompt() if arm == 2 else prompts.arm3_system_prompt()
    make_user = prompts.arm2_user_prompt if arm == 2 else prompts.arm3_user_prompt
    for number, use, explanation, reply in cands:
        graph = candidate_graph(reply)
        if graph is None:
            print(f"skipped use {number} ({use}): its graph could not be read")
            continue
        send(judge, arm, d["object"], d["generator_model"], path, number, system,
             make_user(prompts.render_graph(prior), prompts.render_graph(graph)),
             {"aggregate_file": Path(aggregate_file).name}, use, explanation)


def arm2(judge, aggregate_file, creative_file, only=None):
    """Arm 2, graph judge: the prior graph + each candidate graph -> 1 to 5."""
    _graph_arm(2, judge, aggregate_file, creative_file, only)


def arm3(judge, aggregate_file, creative_file, only=None):
    """Arm 3, guided scores: the prior graph + each candidate graph -> three separate scores."""
    _graph_arm(3, judge, aggregate_file, creative_file, only)


if __name__ == "__main__":
    # Uses already judged are skipped, so re-running is safe.
    RUN_LLAMA = False                       # Llama is complete
    RUN_TERRA = False                       # Terra is complete
    TERRA_OBJECTS = ["Magnet"]

    def graph_files(judge, o):
        """The judge's graphs of every candidate list for object o, in any subfolder of creative_graphs/ except 5-uses/ (old tests)."""
        return sorted(f for f in CREATIVE.rglob(f"{judge}_*_creative_{o}_[0-9][0-9]_*.json") if "5-uses" not in f.parts)

    def arms_1_to_3(judge, commons_folder, objects):
        for obj in objects:
            o = obj.replace(" ", "_")
            aggregate_file = sorted(AGGREGATES.glob(f"{judge}_{o}_aggregate_*.json"))[-1].name
            prose_file = sorted((RAW / commons_folder).glob(f"*_common_{o}_01_*.json"))[0]   # full path, no .name
            for f in graph_files(judge, o):
                arm1(judge, prose_file, f.name)
                arm2(judge, aggregate_file, f.name)
                arm3(judge, aggregate_file, f.name)

    if RUN_LLAMA:
        for folder in ["llama_creative", "terra_creative", "luna_creative"]:
            for f in sorted((RAW / folder).glob("*_creative_*_[0-9][0-9]_*.json")):
                arm0("llama", f)
        arms_1_to_3("llama", "llama_commons", ["Magnet"])         # the only object with Arm 1-3 gaps

    if RUN_TERRA:
        arms_1_to_3("gpt_terra", "terra_commons", TERRA_OBJECTS)
