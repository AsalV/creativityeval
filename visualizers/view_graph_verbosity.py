# disclosure: these scripts are AI generated, as they are only for the purpose of seeing pre-existing files better
"""
Rewrite graph (left) vs the original graphs of the same use by the same writer (right), in the browser.
Writes and opens visualizers/graph_views/verbosity.html (needs internet for vis-network).
"""

import json
import re
import sys
import webbrowser
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent          # the repo root: config.py
sys.path[:0] = [str(ROOT), str(ROOT / "generation")]   # config.py; aggregate.py (embeddings, cutoffs)

from config import CREATIVE_GRAPHS_DIR, HERE, VERBOSITY_DIR
from human_ceiling import ID, _explanations, load_items
from show_graph import clean_graph, read_graph

CREATIVE = CREATIVE_GRAPHS_DIR
VGRAPHS = VERBOSITY_DIR / "graphs"
CSV = HERE / "analysis_csv" / "all_judgements.csv"
VIEWS = Path(__file__).resolve().parent / "graph_views"     # the pages are written here

PARSERS = {"llama": "Llama", "gpt_luna": "Luna"}
VERSIONS = {"verbose-llama": "rewritten by Llama", "verbose-luna": "rewritten by Luna",
            "verbose-terra": "rewritten by Terra", "orig": "original text, graphed again"}
WRITER = {"llama": "Llama", "gpt_luna": "Luna", "gpt_terra": "Terra"}
REWRITER = {"verbose-llama": "llama", "verbose-luna": "gpt_luna", "verbose-terra": "gpt_terra"}  # orig: no writer, all shown

PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>Verbosity graphs</title>
<script src="https://unpkg.com/vis-network@9.1.9/standalone/umd/vis-network.min.js"></script>
<style>
  body { margin: 0; font-family: system-ui, sans-serif; color: #1f2933; }
  #bar { padding: 10px 16px; border-bottom: 1px solid #d5dae0; font-size: 14px; }
  select { font-size: 14px; padding: 3px; max-width: 100%; }
  #panes { display: flex; }
  .pane { flex: 1; min-width: 0; border-right: 1px solid #d5dae0; }
  .head { padding: 8px 12px; height: 150px; overflow: auto; border-bottom: 1px solid #eef0f2; }
  .head h2 { font-size: 14px; margin: 0 0 6px; }
  .detail { font-size: 12px; white-space: pre-wrap; margin-top: 6px; }
  .meta { font-size: 11px; color: #7b8794; margin-top: 4px; }
  .graph { height: calc(100vh - 215px); }
  .key { display: inline-block; padding: 1px 8px; border-radius: 4px; margin-left: 8px; font-size: 12px; }
</style></head>
<body>
<div id="bar">
  Graphs made by <select id="parser"></select>
  &nbsp; Use <select id="item"></select>
  <span class="key" style="background:#1f2933;color:#fff">object</span>
  <span class="key" style="background:#cfeedd">use</span>
  <span class="key" style="background:#e4e7eb">step</span>
  <span class="key" style="border:1px dashed #7b8794">dashed = points back against the flow</span>
</div>
<div id="panes">
  <div class="pane"><div class="head"><h2>Rewrite</h2><select id="leftpick"></select>
    <div class="detail" id="leftdetail"></div><div class="meta" id="leftmeta"></div></div>
    <div class="graph" id="leftgraph"></div></div>
  <div class="pane"><div class="head"><h2>Original (<span id="nright"></span>)</h2><select id="rightpick"></select>
    <div class="detail" id="rightdetail"></div><div class="meta" id="rightmeta"></div></div>
    <div class="graph" id="rightgraph"></div></div>
</div>
<script>
const DATA = __DATA__;
const kind = id => id === "obj" ? "obj" : id.startsWith("use") ? "use" : "step";
const colors = { obj: {background: "#1f2933", border: "#1f2933"},
                 use: {background: "#cfeedd", border: "#2f8f5b"},
                 step: {background: "#e4e7eb", border: "#7b8794"} };
const wrap = (t, w = 22) => t.replace(new RegExp("(.{1," + w + "})(\\s+|$)", "g"), "$1\n").trim();

// same layout as show_graph.py: cycles broken (dashed back edges), each step one column right of its predecessor
function layout(m) {
  const chain = m.edges.map((e, i) => ({...e, i})).filter(e => kind(e.source) !== "use" && kind(e.target) !== "use");
  const chainNodes = m.nodes.filter(n => kind(n.id) !== "use").map(n => n.id);
  const outs = {}, state = {}, back = new Set();
  chain.forEach(e => (outs[e.source] = outs[e.source] || []).push(e));
  const dfs = u => { state[u] = 1;
    for (const e of outs[u] || []) { if (state[e.target] === 1) back.add(e.i); else if (!state[e.target]) dfs(e.target); }
    state[u] = 2; };
  dfs("obj"); chainNodes.forEach(id => { if (!state[id]) dfs(id); });
  const indeg = {}, next = {}, level = {};
  chainNodes.forEach(id => { indeg[id] = 0; level[id] = id === "obj" ? 0 : 1; });
  chain.filter(e => !back.has(e.i)).forEach(e => { indeg[e.target]++; (next[e.source] = next[e.source] || []).push(e.target); });
  const q = chainNodes.filter(id => indeg[id] === 0);
  while (q.length) { const u = q.shift();
    for (const t of next[u] || []) { level[t] = Math.max(level[t], level[u] + 1); if (--indeg[t] === 0) q.push(t); } }
  const last = Math.max(0, ...chainNodes.map(id => level[id]));
  m.nodes.forEach(n => { if (kind(n.id) === "use") level[n.id] = last + 1; });
  const cols = {}, pos = {};
  m.nodes.forEach(n => (cols[level[n.id]] = cols[level[n.id]] || []).push(n.id));
  for (const [lv, ids] of Object.entries(cols)) ids.forEach((id, i) => pos[id] = {x: lv * 260, y: (i - (ids.length - 1) / 2) * 66});
  return {pos, back};
}

const opts = {physics: false, interaction: {hover: true, tooltipDelay: 100},
              edges: {smooth: {type: "cubicBezier", forceDirection: "horizontal", roundness: 0.5}}};
const nets = {left: new vis.Network(document.getElementById("leftgraph"), {nodes: [], edges: []}, opts),
              right: new vis.Network(document.getElementById("rightgraph"), {nodes: [], edges: []}, opts)};

function draw(side, m) {
  document.getElementById(side + "detail").textContent = m ? m.detail : "No graph.";
  document.getElementById(side + "meta").textContent = m ? m.meta : "";
  if (!m || !m.nodes.length) { nets[side].setData({nodes: new vis.DataSet([]), edges: new vis.DataSet([])}); return; }
  const {pos, back} = layout(m);
  nets[side].setData({
    nodes: new vis.DataSet(m.nodes.map(n => ({id: n.id, x: pos[n.id].x, y: pos[n.id].y, fixed: true, shape: "box",
      label: wrap(n.concept), title: n.concept, color: colors[kind(n.id)],
      font: {color: kind(n.id) === "obj" ? "#fff" : "#1f2933", size: 13}}))),
    edges: new vis.DataSet(m.edges.map((e, i) => ({id: i, from: e.source, to: e.target, arrows: "to", label: e.relation,
      title: e.relation, dashes: back.has(i), color: {color: "#9aa5b1"}, width: 2,
      font: {size: 10, align: "middle", strokeWidth: 3, strokeColor: "#fff"}})))});
  nets[side].fit();
}

const $ = id => document.getElementById(id);
const fill = (sel, labels) => { sel.innerHTML = ""; labels.forEach((t, i) => { const o = document.createElement("option");
  o.value = i; o.textContent = t; sel.appendChild(o); }); };

Object.entries(DATA.parsers).forEach(([k, name]) => { const o = document.createElement("option"); o.value = k; o.textContent = name; $("parser").appendChild(o); });
fill($("item"), DATA.items.map(it => it.label));

function current() { return DATA.items[+$("item").value].graphs[$("parser").value]; }
let shown = [];          // the originals in the right drop-down: those written by the rewrite's model (all for orig)
function showRight() {
  const g = current(), left = g.left[+$("leftpick").value];
  const writer = left ? left.writer : null;
  shown = g.right.filter(m => !writer || m.writer === writer);
  fill($("rightpick"), shown.map(m => m.label));
  const who = writer ? DATA.writers[writer] : "any model";
  $("nright").textContent = "written by " + who + ": " + shown.length + " graph" + (shown.length === 1 ? "" : "s");
  draw("right", shown[0]);
  if (!shown.length) $("rightdetail").textContent = DATA.writers[writer] + " never wrote this use in the main run.";
}
function showItem() {
  const g = current();
  fill($("leftpick"), g.left.map(m => m.label));
  draw("left", g.left[0]);
  showRight();
}
$("parser").onchange = $("item").onchange = showItem;
$("leftpick").onchange = () => { draw("left", current().left[+$("leftpick").value]); showRight(); };
$("rightpick").onchange = () => draw("right", shown[+$("rightpick").value]);
showItem();
</script></body></html>
"""


def graph_map(g, label, meta):
    graph = read_graph(g["reply"])
    nodes, edges = clean_graph(graph) if graph else ([], [])
    detail = f"Use: {g['use']}\nExplanation: {g['explanation']}"
    if not nodes:
        detail += "\n\nThis graph could not be read. The model's reply was:\n" + str(g["reply"])
    if g.get("finish_reason") == "length":
        meta += ". CUT OFF by the token limit."
    return {"label": label, "detail": detail, "meta": meta, "nodes": nodes, "edges": edges}


def verbosity_graphs():
    """{(parser, version, object, position): (file, graph entry)}, the newest file of each."""
    out = {}
    for f in sorted(VGRAPHS.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        m = re.search(r"_creative_(.+?)_(\d\d)_\d{8}-", d["raw_file"])
        out[(d["parser_model"], d["generator_model"], m.group(1).replace("_", " "), int(m.group(2)))] = (f.name, d["graphs"][0])
    return out


def original_graph(cache, file, number):
    if file not in cache:
        path = next(CREATIVE.rglob(file), CREATIVE / file)
        cache[file] = json.loads(path.read_text(encoding="utf-8"))["graphs"]
    return cache[file][number - 1]


def view_graph_verbosity():
    data = load_items(verbose=False)
    items = data["items"].sort_values(["object", "pos"])
    a = pd.read_csv(CSV, encoding="utf-8-sig")
    members = data["members"].merge(a, on=ID, how="left").sort_values(["item", "candidate model", "list", "use number"])
    text = _explanations({(r["list"], int(r["use number"])) for _, r in members.iterrows()})
    vg, cache, problems = verbosity_graphs(), {}, []

    out = []
    for _, it in items.iterrows():
        obj, pos = it["object"], int(it["pos"])
        mem = members[members["item"] == it["item"]]
        entry = {"label": f"{obj} {pos:02d}. {it['title']} ({len(mem)} original{'s' if len(mem) != 1 else ''})", "graphs": {}}
        for p, pname in PARSERS.items():
            left = []
            for v, vname in VERSIONS.items():
                if (p, v, obj, pos) in vg:
                    file, g = vg[(p, v, obj, pos)]
                    left.append({**graph_map(g, vname, f"Graph by {pname}. File: {file}"), "writer": REWRITER.get(v)})
                else:
                    problems.append(f"no {pname} graph of {v} {obj} {pos:02d}")
            right, seen = [], set()
            for _, r in mem.iterrows():                    # sorted by writer, list, use number: as verbosity_analysis.py
                file, n = r[f"{p} creative graph file"], int(r["use number"])
                g = original_graph(cache, file, n)
                if g["use"].strip() != r["use"].strip():
                    problems.append(f"{file} graph {n} is {g['use']!r}, expected {r['use']!r}")
                g = {**g, "explanation": g.get("explanation") or text.get((r["list"], n), "")}
                source = " (the form's own text)" if r["how"] == "source" else ""
                first = " (first: paired in verbosity_analysis)" if r["candidate model"] not in seen else ""
                seen.add(r["candidate model"])
                right.append({**graph_map(g, f"written by {WRITER[r['candidate model']]} | {r['list']} use {n}{first}{source}",
                                          f"Graph by {pname}. Matched by {r['how']}. File: {file}"),
                              "writer": r["candidate model"]})
            entry["graphs"][p] = {"left": left, "right": right}
        out.append(entry)

    page = PAGE.replace("__DATA__", json.dumps({"parsers": PARSERS, "writers": WRITER, "items": out}).replace("</", "<\\/"))
    VIEWS.mkdir(exist_ok=True)
    path = VIEWS / "verbosity.html"
    path.write_text(page, encoding="utf-8")
    for x in problems:
        print("NOTE:", x)
    webbrowser.open(path.resolve().as_uri())
    print(f"opened {path} ({len(out)} uses)")


if __name__ == "__main__":
    view_graph_verbosity()
