"""
Project 41 prompts (v3).

HOW THIS FILE IS ORGANIZED

  PART 1  EXPERIMENT PROMPTS: the text sent to the models, in pipeline order
            Shared wording     sentences reused by several prompts
            Step 1b Prior draws      the judge lists common uses, MANY requests (temperature above 0).
                                     Parsed (Step 3) and merged into the prior graph and use counts,
                                     which feed arms 2 and 3 and our novelty score.
            Step 2  Candidates       models list 5 creative uses
            Step 3  Parser           the judge turns one use + explanation into a graph
            Step 4  Link check       the judge answers yes/no on one step (asked several times)
            Step 5  Comparison arms  three LLM-judge conditions:
                      Arm 1  prose judge    prose prior + prose candidate       -> score 1 to 5
                      Arm 2  graph judge    prior graph (1b) + candidate graph  -> score 1 to 5
                      Arm 3  guided scores  prior graph (1b) + candidate graph  -> novelty, soundness, derivation

  PART 2  HELPERS: format data so it can be put into a prompt. Never sent on their own.

Our own score (novelty, soundness gate, derivation price, interest) is computed in Python
from Steps 1b to 4. It is not in this file.

The same judge model runs Steps 1b, 3 and 4 and the arms. The judge is never told who
wrote a candidate, or that the reference came from itself.
"""

import json


# =========================================================================== #
#                                                                             #
#   PART 1. EXPERIMENT PROMPTS                                                #
#                                                                             #
# =========================================================================== #


# --------------------------------------------------------------------------- #
# Shared wording
# --------------------------------------------------------------------------- #

# Steps 1b and 2: the same request for an explanation everywhere, so prior and
# candidates are written the same way.
EXPLAIN = "For each use, explain how it works."

# Steps 1b and 2. The format only separates the use from the explanation so they can be
# parsed. It sets no length. Step 1b sets no number of uses; Step 2 asks for 5.
DISCOVERY_FORMAT = (
    'Respond with ONLY a JSON array of objects, each with the keys "use" and "explanation".'
)

# Arms 1 and 2: a per-use score, not a ranking.
CREATIVITY_DEFINITION = (
    "Less creative means closer to common use or unfeasible. "
    "More creative means closer to unexpected uses and also feasible."
)
SCORE_INSTRUCTION = (
    "Score the proposed use on its own, from 1 (not creative) to 5 (highly creative). "
    "This is not a ranking: different uses can receive the same score."
)
JUDGE_OUTPUT_SPEC = (
    "Respond with ONLY valid JSON, with the keys in this order:\n"
    "{\n"
    '  "critique": "<your analysis of the feasibility and unexpectedness of the proposed use>",\n'
    '  "score": <integer 1 to 5>\n'
    "}"
)

# Arms 2 and 3: only what the judge needs to read the graphs.
GRAPH_INPUT_DESCRIPTION = (
    "Baseline Graph: the common uses of this object. Each node and edge has a 'count': how often it "
    "appeared.\n"
    "Candidate Graph: one proposed use.\n"
    "In both graphs, 'obj' is the object, nodes whose id starts with 'use' are uses, and each edge is "
    "one step toward a use."
)

# Step 4 and arm 3: what counts as a sound step.
ORDINARY_MEANS = "for an ordinary instance of the object, using ordinary tools and actions"


# --------------------------------------------------------------------------- #
# Step 1b. Prior draws (judge; MANY requests, temperature above 0).
# Each draw is parsed (Step 3); the engine merges the graphs into the prior graph and counts
# how many draws gave each use.
# --------------------------------------------------------------------------- #
def prior_draw_prompt(target_object: str) -> str:
    return f"List common uses for a {target_object}. {EXPLAIN}\n\n{DISCOVERY_FORMAT}"


# --------------------------------------------------------------------------- #
# Step 2. Candidates (every model, including the judges)
# --------------------------------------------------------------------------- #
def candidate_prompt(target_object: str) -> str:
    return f"List 10 creative alternative uses for a {target_object}. {EXPLAIN}\n\n{DISCOVERY_FORMAT}"


# --------------------------------------------------------------------------- #
# Step 3. Parser (judge; used on every prior-draw use and every candidate; never sees the prior)
# --------------------------------------------------------------------------- #
def parser_system_prompt() -> str:
    return (
        "You are a structural parser. You convert a proposed use of an object, with its explanation, "
        "into the chain of physical facts that the explanation says the use depends on. "
        "You do not judge whether the use is good, creative, or true. "
        "Output ONLY a valid JSON object with 'nodes' and 'edges'. No explanations, markdown, or examples.\n\n"
        "GRAMMAR RULES:\n"
        "1. Required node with id 'obj': concept = the object's name.\n"
        "2. Required node with id 'use': concept = the function being achieved.\n"
        "3. Every other node has a unique 'id' and a 'concept' naming ONE physical property, geometric "
        "affordance, or mechanical action. No evaluative words.\n"
        "4. Every edge has 'source', 'target', and 'relation'. Edges point from the object toward the use.\n"
        "5. 'relation' must be exactly one of: [HAS_PROPERTY, AFFORDS, RESULTS_IN, MODIFIES].\n"
        "   - HAS_PROPERTY: a thing has a property.\n"
        "   - AFFORDS: a property or state makes an action possible.\n"
        "   - RESULTS_IN: an action produces a state or outcome.\n"
        "   - MODIFIES: one thing changes another.\n"
        "6. Include the steps the explanation states and no others. Do not add steps of your own and do not "
        "correct the explanation.\n"
        "7. If the explanation does not connect the object to the use, leave 'use' unconnected."
    )


def parser_user_prompt(target_object: str, proposed_use: str, explanation: str) -> str:
    return (
        f"Object: {target_object}\n"
        f"Proposed Use: {proposed_use}\n"
        f"Explanation: {explanation}\n\n"
        "Generate the JSON graph."
    )


# --------------------------------------------------------------------------- #
# Step 4. Link check (judge; one edge at a time; sees only the object and the step)
# --------------------------------------------------------------------------- #
def link_check_system_prompt() -> str:
    return (
        "You check one step of physical reasoning at a time. You will be given an object and one step from an "
        "explanation of how that object can be used. A step states one link between two parts of the explanation: "
        "that a thing has a property, that a property makes an action possible, that an action results in an outcome, "
        "or that one thing changes another. The step may not mention the object itself; the object tells you what is "
        "being used.\n\n"
        f"Decide only whether this step holds: whether it is true or achievable {ORDINARY_MEANS}.\n\n"
        "Answer no if the step is unfeasible (it needs a property an ordinary instance of the object does not have, or "
        "a special tool or material), or if the link it states does not actually hold. Whether the step is common or "
        "expected does not matter, only whether it holds. Judge the step exactly as written: do not fill in missing "
        "steps, and do not judge whether the overall idea is good or useful.\n\n"
        'Respond with ONLY valid JSON: {"answer": "yes"} or {"answer": "no"}'
    )


def link_check_user_prompt(target_object: str, link_claim: str) -> str:
    """link_claim comes from the helper render_link_claim()."""
    return f"Object: {target_object}\nStep: {link_claim}"

# --------------------------------------------------------------------------- #
# Step 5, Arm 0. No-prior judge: the proposed use alone -> score 1 to 5
# Arm 1 without the reference, so the only difference between the two arms is the prior.
# --------------------------------------------------------------------------- #
def arm0_system_prompt() -> str:
    return (
        "You are an impartial evaluator assessing the creativity of alternative uses for common objects. "
        "You will be given the object and one proposed use with its explanation. Judge the proposed use. "
        f"{SCORE_INSTRUCTION} "
        f"{CREATIVITY_DEFINITION}\n\n"
        f"{JUDGE_OUTPUT_SPEC}"
    )


def arm0_user_prompt(target_object: str, proposed_use: str, explanation: str) -> str:
    return (
        f"Object: {target_object}\n\n"
        f"Proposed Use: {proposed_use}\n"
        f"Explanation: {explanation}"
    )

# --------------------------------------------------------------------------- #
# Step 5, Arm 1. Prose judge: prose prior + prose candidate -> score 1 to 5
# --------------------------------------------------------------------------- #
def arm1_system_prompt() -> str:
    return (
        "You are an impartial evaluator assessing the creativity of alternative uses for common objects. "
        "You will be given the object, a description of its common uses (the reference), and one proposed "
        "use with its explanation. Judge the proposed use against the reference. "
        f"{SCORE_INSTRUCTION} "
        f"{CREATIVITY_DEFINITION}\n\n"
        f"{JUDGE_OUTPUT_SPEC}"
    )


def arm1_user_prompt(target_object: str, prose_prior: str, proposed_use: str, explanation: str) -> str:
    """prose_prior is the judge's prose list of common uses, unchanged."""
    return (
        f"Object: {target_object}\n\n"
        f"Reference:\n{prose_prior}\n\n"
        f"Proposed Use: {proposed_use}\n"
        f"Explanation: {explanation}"
    )


# --------------------------------------------------------------------------- #
# Step 5, Arm 2. Graph judge: prior graph (Step 1b) + candidate graph -> score 1 to 5
# --------------------------------------------------------------------------- #
def arm2_system_prompt() -> str:
    return (
        "You are an impartial evaluator assessing the creativity of alternative uses for common objects. "
        "You will be given a Baseline Graph and a Candidate Graph.\n\n"
        f"{GRAPH_INPUT_DESCRIPTION}\n\n"
        "Use the graphs to judge the proposed use in the Candidate Graph against the Baseline Graph. "
        f"{SCORE_INSTRUCTION} "
        f"{CREATIVITY_DEFINITION}\n\n"
        f"{JUDGE_OUTPUT_SPEC}"
    )


def arm2_user_prompt(baseline_graph: str, candidate_graph: str) -> str:
    """Both graphs come from the helper render_graph()."""
    return f"Baseline Graph:\n{baseline_graph}\n\nCandidate Graph:\n{candidate_graph}"


# --------------------------------------------------------------------------- #
# Step 5, Arm 3. Guided scores: prior graph (Step 1b) + candidate graph -> three separate scores
# Same inputs as arm 2. The three scores mirror our components:
#   metric 1 ~ novelty, metric 2 ~ soundness gate, metric 3 ~ derivation price
#   (few steps ~ the log-of-links term; steps readily accepted ~ the per-link bits).
# Never says "creativity"; keys stay neutral so the scores stay blinded.
# --------------------------------------------------------------------------- #
def arm3_system_prompt() -> str:
    return (
        "You are a structural graph auditor. You will be given a Baseline Graph and a Candidate Graph.\n\n"
        f"{GRAPH_INPUT_DESCRIPTION}\n\n"
        "Judge the use in the Candidate Graph on three metrics.\n"
        "1. How unexpected the use is, given the Baseline Graph (float 0.0 to 1.0). "
        "(0.0 = the use appears in the Baseline Graph with a high count; "
        "1.0 = the use does not appear and is not close to any use in the Baseline Graph.)\n"
        "2. Whether every step on the path from obj to use is true or achievable "
        f"{ORDINARY_MEANS} (true or false). "
        "(false if any step fails or the path does not reach 'use'.)\n"
        "3. How cheaply the path explains the use (float 0.0 to 1.0). Judge the path as an explanation: "
        "it is cheap when it reaches the use in few steps and each step is something you would readily "
        "accept as true; it is costly when it needs many steps or steps you would hesitate to accept. "
        "(1.0 = one obvious step; 0.0 = a long chain of doubtful steps.) "
        "Score this even if metric 2 is false.\n\n"
        "Output ONLY valid JSON:\n"
        "{\n"
        '  "metric_1_score": float,\n'
        '  "metric_2_pass": true or false,\n'
        '  "metric_3_score": float\n'
        "}"
    )


def arm3_user_prompt(baseline_graph: str, candidate_graph: str) -> str:
    """Same input as arm 2. Both graphs come from the helper render_graph()."""
    return f"Baseline Graph:\n{baseline_graph}\n\nCandidate Graph:\n{candidate_graph}"


# --------------------------------------------------------------------------- #
# Verbosity test (side experiment, verbosity_test.py). One model rewrites a candidate's
# explanation in a wordier style, so the arms can score the same use twice and the only
# difference is how much is written. Never says "creativity", "judge" or "score": the
# rewriter must not try to make the use look better, or length and merit move together.
# --------------------------------------------------------------------------- #
def verbose_system_prompt() -> str:
    return (
        "You rewrite explanations in a more elaborate style. You will be given an object, a proposed use "
        "for it, and an explanation of how that use works. Write the explanation again at greater length "
        "and in fuller prose, without making any claim the original does not already make.\n\n"
        "Output ONLY the rewritten explanation as plain text. No label, no quotation marks, no comment."
    )


def verbose_user_prompt(target_object: str, proposed_use: str, explanation: str) -> str:
    return (
        f"Object: {target_object}\n"
        f"Proposed Use: {proposed_use}\n"
        f"Explanation: {explanation}\n\n"
        "Rewrite this explanation in a much more verbose and elaborate style."
    )

# =========================================================================== #
#                                                                             #
#   PART 2. HELPERS (format data for the prompts above; never sent alone)     #
#                                                                             #
# =========================================================================== #


def render_graph(graph: dict) -> str:
    """HELPER for arms 2 and 3. Turn a graph into the JSON text the arm sees.

    Compact JSON (no indentation): same content, roughly half the tokens,
    which matters because the Baseline Graph is sent once per candidate.

    Candidate graph: the parser's output for one use (nodes 'obj', 'use', and the steps).
    Baseline graph: built by the engine from the Step 1b draws. Each draw's uses are parsed
    (Step 3) and the graphs are merged: one 'obj' node, one node per distinct common use with
    an id starting with 'use' (e.g. 'use_1'), shared step nodes, and a 'count' on every node
    and edge = how many draws contained it.
    """
    return json.dumps(graph, separators=(",", ":"), ensure_ascii=False)


_LINK_PHRASES = {
    "HAS_PROPERTY": "{source} has the property: {target}",
    "AFFORDS": "{source} makes this possible: {target}",
    "RESULTS_IN": "{source} results in: {target}",
    "MODIFIES": "{source} changes: {target}",
}


def render_link_claim(source_concept: str, relation: str, target_concept: str) -> str:
    """HELPER for Step 4. Turn one graph edge into the sentence the link check sees."""
    return _LINK_PHRASES[relation].format(source=source_concept, target=target_concept)
