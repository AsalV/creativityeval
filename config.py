"""
Project 41 run settings. Edit this file, not the pipeline code.

Everything a run depends on lives here: model ids, sample sizes, temperatures,
output limits, and prices (prices are only used for cost reports).
"""

from pathlib import Path

HERE = Path(__file__).resolve().parent
WORDS_FILE = HERE / "words.txt"          # one object per line

# Everything the models returned (the API calls), in one folder.
MODEL_OUTPUTS = HERE / "Model_Outputs"
RAW_DIR = MODEL_OUTPUTS / "raw_outputs"                 # raw replies: <short>_commons/, <short>_creative/
COMMON_GRAPHS_DIR = MODEL_OUTPUTS / "common_graphs"     # graphs of the common-use draws: <short>/
AGGREGATES_DIR = MODEL_OUTPUTS / "common_aggregate"     # the priors: one aggregate per judge and object
CREATIVE_GRAPHS_DIR = MODEL_OUTPUTS / "creative_graphs" # graphs of the candidate uses: <short>_graphs/
JUDGES_DIR = MODEL_OUTPUTS / "judges"                   # judge replies
UNREADABLE_DIR = MODEL_OUTPUTS / "judges_unreadable"    # judge replies with no readable score, moved aside
HUMAN_STUDY_DIR = HERE / "human_study"                  # the uses the human forms were built from (not a model output folder)
VERBOSITY_DIR = MODEL_OUTPUTS / "Verbosity"             # verbosity run: raw/, graphs/, judges/
LINK_CHECKS_DIR = MODEL_OUTPUTS / "link_checks"         # Haiku link-check answers (claims.csv, verbosity/claims.csv)
SHORT = {"llama": "llama", "gpt_luna": "luna", "gpt_terra": "terra"}   # subfolder name per model


# --------------------------------------------------------------------------- #
# Models. Keys are our short names; "id" is the Parley model id.
# "extra" holds provider settings sent with every call. If a provider rejects a
# setting, the client drops it for that model and records that it was dropped.
# --------------------------------------------------------------------------- #
MODELS = {
    "llama":        {"id": "llama-4-maverick-17b",  "extra": {}},
    "gpt_terra":    {"id": "gpt-5.6-terra",     "extra": {"reasoning_effort": "low"}},
    "gpt_luna":     {"id": "gpt-5.6-luna",      "extra": {"reasoning_effort": "low"}},  # TODO: Parley lists GPT-5.6 Luna, not GPT-6 Luna
    "gemini_pro":   {"id": "gemini-3.1-pro",    "extra": {"reasoning_effort": "low"}},  # TODO confirm id
    "gemini_flash": {"id": "gemini-3.8-flash",  "extra": {"reasoning_effort": "low"}},  # TODO: Parley lists 3.8 Flash, not 3.5
    "claude_haiku": {"id": "claude-haiku-5-5",  "extra": {}},   # the link checker (check_links.py)
}

# Models that reject any temperature except the default (1). For these we leave temperature out of the call.
NO_TEMPERATURE = {"gpt_terra", "gpt_luna", "claude_haiku"}   # claude_haiku: on Parley it always thinks, so default temperature

def temperature_for(model, t):
    """The temperature setting for a call: {} for models that only accept the default, else {"temperature": t}."""
    return {} if model in NO_TEMPERATURE else {"temperature": t}


_client = None


def client_for(model):
    """The API client for a model. Every model in MODELS goes through Parley's OpenAI-compatible endpoint (.env)."""
    global _client
    if _client is None:
        from dotenv import load_dotenv
        from openai import OpenAI
        load_dotenv(HERE / ".env")
        _client = OpenAI()
    return _client



# --------------------------------------------------------------------------- #
# Sample sizes and sampling settings for the full run
# --------------------------------------------------------------------------- #
SETTINGS = {
    "prior_draws": 20,          # Step 1b requests per judge and object
    "candidate_requests": 2,    # Step 2 requests per model and object (5 uses each)
    "link_repeats": 5,          # Step 4 asks per step

    # temperatures (open decisions; recorded with every call)
    "temp_prior_draws": 1.0,    # Step 1b: the model's own distribution
    "temp_candidates": 1.0,     # Step 2
    "temp_parser": 0.0,         # Step 3: parse deterministically
    "temp_link_check": 0.7,     # Step 4: above 0 so repeats can differ
    "temp_arms": 0.0,           # Step 5

    # output limits. Generous on purpose: they include hidden reasoning tokens
    # on some models, and a cut-off answer is flagged (finish_reason = "length").
    "max_tokens_prior_draws": 6000,
    "max_tokens_candidates": 4000,
    "max_tokens_parser": 3000,
    "max_tokens_link_check": 1500,
    "max_tokens_arms": 3000,
}


# --------------------------------------------------------------------------- #
# Prices in $ per million tokens (input, output). Only used for cost reports.
# Public list prices, Sept-Nov 2026; Parley may bill differently.
# --------------------------------------------------------------------------- #
PRICES = {
    "llama":        (0.17, 0.85),
    "gpt_terra":    (2.00, 12.00),
    "gpt_luna":     (0.20, 1.20),   # GPT-5.6 Luna; GPT-6 Luna is $0.10 / $0.50
    "gemini_pro":   (2.00, 12.00),
    "gemini_flash": (1.50, 9.00),   # price found for 3.5 Flash; check 3.8 Flash
    "claude_haiku": (0.10, 0.50),   # Claude Haiku 5.5, Anthropic list price (prompts up to 100K tokens)
}


def load_objects(path: Path = WORDS_FILE) -> list[str]:
    """Read words.txt: one object per line, blank lines and '#' comments ignored."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]