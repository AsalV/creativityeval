"""
Ask a model for common uses or creative uses, n times per object, and save every reply as-is.

Edit the bottom of this file (under `if __name__ == "__main__":`) and run `python generation/generate.py`.

Each reply is saved as its own file: Model_Outputs/raw_outputs/<short>_commons/ or <short>_creative/
  <model>_<kind>_<object>_<iteration>_<timestamp>.json
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # the repo root: config.py, prompts.py, .env
sys.path.insert(0, str(ROOT))

import prompts
from config import MODELS, RAW_DIR, SETTINGS, SHORT, client_for, load_objects


def ask_model(model, obj, kind, n):
    """Send the `kind` prompt for `obj` to `model` n times; save each reply."""
    if kind == "common":
        prompt = prompts.prior_draw_prompt(obj)
        temperature, max_tokens = SETTINGS["temp_prior_draws"], SETTINGS["max_tokens_prior_draws"]
    else:
        prompt = prompts.candidate_prompt(obj)
        temperature, max_tokens = SETTINGS["temp_candidates"], SETTINGS["max_tokens_candidates"]

    folder = RAW_DIR / f"{SHORT.get(model, model)}_{'commons' if kind == 'common' else 'creative'}"
    folder.mkdir(parents=True, exist_ok=True)

    for i in range(n):
        r = client_for(model).chat.completions.create(
            model=MODELS[model]["id"],
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
            **MODELS[model].get("extra", {}),
        )
        record = {
            "kind": kind, "model": model, "object": obj, "index": i, "prompt": prompt,
            "reply": r.choices[0].message.content,
            "finish_reason": r.choices[0].finish_reason,
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        name = f"{model}_{kind}_{obj.replace(' ', '_')}_{i + 1:02d}_{stamp}.json"
        (folder / name).write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"saved {name}")


def common_uses(model, n=SETTINGS["prior_draws"]):
    """Prompt `model` n times for common uses of every object in words.txt."""
    for obj in load_objects():
        ask_model(model, obj, "common", n)


def creative_uses(model, n=SETTINGS["candidate_requests"]):
    """Prompt `model` n times for 5 creative uses of every object in words.txt."""
    for obj in load_objects():
        ask_model(model, obj, "creative", n)


if __name__ == "__main__":
    # common_uses(model, n) or creative_uses(model, n): set the model and n.
    common_uses("gpt_terra", n=20)
