"""
Turn raw outputs into graphs: one graph per use.
Call it with a parser model and an object; it graphs every matching raw output for that object.
Each raw file gets one graph file, in Model_Outputs/common_graphs/<short>/ or creative_graphs/<short>_graphs/:
  <parser model>_<raw file name>_<timestamp>.json
Edit the bottom of this file and run `python generation/make_graphs.py`.
"""

import json
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # the repo root: config.py, prompts.py, .env
sys.path.insert(0, str(ROOT))

import prompts
from config import COMMON_GRAPHS_DIR, CREATIVE_GRAPHS_DIR, MODELS, RAW_DIR, SETTINGS, SHORT, client_for, temperature_for

RAW = RAW_DIR


def graph_one_use(parser_model, obj, use, explanation):
    """Ask `parser_model` for the graph of one use. Returns the reply text and why it stopped."""
    r = client_for(parser_model).chat.completions.create(
        model=MODELS[parser_model]["id"],
        messages=[{"role": "system", "content": prompts.parser_system_prompt()},
                  {"role": "user", "content": prompts.parser_user_prompt(obj, use, explanation)}],
        **temperature_for(parser_model, SETTINGS["temp_parser"]),
        max_tokens=SETTINGS["max_tokens_parser"],
        **MODELS[parser_model].get("extra", {}),
    )
    return r.choices[0].message.content, r.choices[0].finish_reason


def graph_raw_output(parser_model, raw_file, folder=None, stem=None):
    """Graph every use in one raw output file and save the result. `folder` and `stem` (the start of the file name)
    override where it goes (verbosity_test.py)."""
    raw = json.loads(raw_file.read_text(encoding="utf-8"))
    text = re.sub(r"^```(?:json)?|```$", "", raw["reply"].strip(), flags=re.M).strip()
    try:
        uses = json.loads(text)
    except json.JSONDecodeError:
        print(f"skipped {raw_file.name}: reply is not a JSON list")
        return

    graphs = []
    for u in uses:
        reply, finish = graph_one_use(parser_model, raw["object"], u["use"], u["explanation"])
        graphs.append({"use": u["use"], "explanation": u["explanation"], "reply": reply, "finish_reason": finish})
    if any(g["finish_reason"] == "length" for g in graphs):
        print(f"WARNING {raw_file.name}: a graph was CUT OFF by the token limit")

    short = SHORT.get(parser_model, parser_model)
    folder = folder or (COMMON_GRAPHS_DIR / short if raw["kind"] == "common" else CREATIVE_GRAPHS_DIR / f"{short}_graphs")
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"{stem or f'{parser_model}_{raw_file.stem}'}_{stamp}.json"
    record = {"parser_model": parser_model, "raw_file": raw_file.name, "object": raw["object"],
              "generator_model": raw["model"], "kind": raw["kind"], "graphs": graphs}
    (folder / name).write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {name} ({len(graphs)} graphs)")


def make_graphs(parser_model, obj, folder):
    """Graph every raw output of one object in one folder inside raw_outputs/.
    folder: the folder's name, e.g. "gpt_luna_commons" or "llama_creative".
    Skips raw files that already have a graph file from this parser."""
    where = RAW / folder
    if not where.is_dir():
        print(f"No folder {where}")
        return
    pattern = f"*_{obj.replace(' ', '_')}_[0-9][0-9]_*.json"
    for raw_file in sorted(where.glob(pattern)):
        kind = json.loads(raw_file.read_text(encoding="utf-8"))["kind"]
        done = COMMON_GRAPHS_DIR if kind == "common" else CREATIVE_GRAPHS_DIR
        if list(done.rglob(f"{parser_model}_{raw_file.stem}_*.json")):     # already has a graph file
            print(f"already graphed: {raw_file.name}")
            continue
        graph_raw_output(parser_model, raw_file)

if __name__ == "__main__":
    # make_graphs(parser_model, object, raw_outputs folder), e.g. ("gpt_luna", "Brick", "luna_commons").
    OBJECTS = ["Shoe", "Spoon", "Pillow", "Candle", "Magnet"]     # in the order you want them; no Brick

    for obj in OBJECTS:
        for folder in ["llama_creative", "terra_creative", "luna_creative"]:
            make_graphs("gpt_terra", obj, folder)
