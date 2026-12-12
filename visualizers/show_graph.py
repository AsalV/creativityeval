# disclosure: these scripts are AI generated, as they are only for the purpose of seeing pre-existing files better
"""
See the graphs in your browser, and pick which one from a drop-down.

  show_graph()                            opens the page, starting on the newest aggregate
  show_graph("some_file.json")            starts on that file (an aggregate, or a creative-graphs file)

The drop-down lists every aggregate in Model_Outputs/common_aggregate/ and every graph in creative_graphs/
(one entry per use, grouped by file). Run show_graph() again after making new files.
The page loads the vis-network library from the internet, so you need to be online.
Edit the bottom of this file and run `python visualizers/show_graph.py`.
"""

import json
import re
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # the repo root: config.py
sys.path[:0] = [str(ROOT), str(ROOT / "generation")]   # config.py; aggregate.py (embeddings, cutoffs)

from config import AGGREGATES_DIR, CREATIVE_GRAPHS_DIR

AGGREGATES = AGGREGATES_DIR
CREATIVE = CREATIVE_GRAPHS_DIR
VIEWS = Path(__file__).resolve().parent / "graph_views"     # the pages are written here

PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>Project 41 graphs</title>
<script src="https://unpkg.com/vis-network@9.1.9/standalone/umd/vis-network.min.js"></script>
<style>
  body { margin: 0; font-family: system-ui, sans-serif; color: #1f2933; }
  #bar { padding: 10px 16px; border-bottom: 1px solid #d5dae0; }
  #pick { font-size: 14px; padding: 4px; max-width: 100%; }
  #bar h1 { font-size: 16px; margin: 8px 0 4px; }
  #meta { font-size: 13px; color: #52606d; }
  #detail { font-size: 13px; margin-top: 4px; white-space: pre-wrap; }
  #controls { margin-top: 8px; font-size: 13px; }
  .key { display: inline-block; padding: 1px 8px; border-radius: 4px; margin-right: 8px; font-size: 12px; }
  #graph { height: calc(100vh - 150px); }
</style></head>
<body>
<div id="bar">
  <select id="pick"></select>
  <h1 id="title"></h1>
  <div id="meta"></div>
  <div id="detail"></div>
  <div id="controls">
    <span class="key" style="background:#1f2933;color:#fff">object</span>
    <span class="key" style="background:#cfeedd">use</span>
    <span class="key" style="background:#e4e7eb">step</span>
    <span class="key" style="border:1px dashed #7b8794">dashed = points back against the flow</span>
    <span id="slider-box">Show only items seen in at least
      <input id="min" type="range" min="1" max="1" value="1">
      <b id="minval">1</b> draw(s). Numbers are how many draws each item appeared in. Hover an edge for its relation.</span>
  </div>
</div>
<div id="graph"></div>
<script>
const MAPS = __MAPS__;
const START = __START__;

const kind = id => id === "obj" ? "obj" : id.startsWith("use") ? "use" : "step";
const colors = { obj: {background: "#1f2933", border: "#1f2933"},
                 use: {background: "#cfeedd", border: "#2f8f5b"},
                 step: {background: "#e4e7eb", border: "#7b8794"} };
const wrap = (t, w = 24) => t.replace(new RegExp("(.{1," + w + "})(\\s+|$)", "g"), "$1\n").trim();

let current = null, level = {}, backEdges = new Set(), nodesDS = null, edgesDS = null;

// Columns: break cycles (the edges that point back against the flow are dashed), then put each step
// one column to the right of its furthest-left predecessor, so every other arrow points right.
// The object is column 0 and all uses are in the last column. Positions are fixed.
function computeLevels(m) {
  const chain = m.edges.map((e, i) => ({...e, i}))
    .filter(e => kind(e.source) !== "use" && kind(e.target) !== "use")
    .sort((x, y) => (y.count || 0) - (x.count || 0));
  const chainNodes = m.nodes.filter(n => kind(n.id) !== "use").map(n => n.id);
  const outs = {};
  chain.forEach(e => (outs[e.source] = outs[e.source] || []).push(e));
  const state = {};
  backEdges = new Set();
  const dfs = u => {
    state[u] = 1;
    for (const e of outs[u] || []) {
      if (state[e.target] === 1) backEdges.add(e.i);
      else if (!state[e.target]) dfs(e.target);
    }
    state[u] = 2;
  };
  dfs("obj");
  chainNodes.forEach(id => { if (!state[id]) dfs(id); });

  const forward = chain.filter(e => !backEdges.has(e.i));
  const indegree = {}, next = {};
  level = {};
  chainNodes.forEach(id => { indegree[id] = 0; level[id] = id === "obj" ? 0 : 1; });
  forward.forEach(e => { indegree[e.target]++; (next[e.source] = next[e.source] || []).push(e.target); });
  const queue = chainNodes.filter(id => indegree[id] === 0);
  while (queue.length) {
    const u = queue.shift();
    for (const t of next[u] || []) {
      level[t] = Math.max(level[t], level[u] + 1);
      if (--indegree[t] === 0) queue.push(t);
    }
  }
  const lastStep = Math.max(0, ...chainNodes.map(id => level[id]));
  m.nodes.forEach(n => { if (kind(n.id) === "use") level[n.id] = lastStep + 1; });
}

function place(m, visible) {
  const columns = {};
  const ordered = m.nodes.filter(n => visible.has(n.id));
  if (m.kind === "aggregate")
    ordered.sort((a, b) => b.count - a.count || a.concept.localeCompare(b.concept));
  ordered.forEach(n => (columns[level[n.id]] = columns[level[n.id]] || []).push(n.id));
  const pos = {};
  for (const [lv, ids] of Object.entries(columns))
    ids.forEach((id, i) => pos[id] = {x: lv * 300, y: (i - (ids.length - 1) / 2) * 66});
  return pos;
}

const network = new vis.Network(document.getElementById("graph"),
  {nodes: new vis.DataSet([]), edges: new vis.DataSet([])}, {
  physics: false, interaction: {hover: true, tooltipDelay: 100},
  edges: {smooth: {type: "cubicBezier", forceDirection: "horizontal", roundness: 0.5}} });

function render(m) {
  current = m;
  const counts = m.kind === "aggregate";
  document.getElementById("title").textContent = m.title;
  document.getElementById("meta").textContent = m.meta;
  document.getElementById("detail").textContent = m.detail || "";
  document.getElementById("slider-box").style.display = counts ? "" : "none";
  const slider = document.getElementById("min");
  slider.value = 1;
  document.getElementById("minval").textContent = "1";
  if (!m.nodes.length) {
    network.setData({nodes: new vis.DataSet([]), edges: new vis.DataSet([])});
    return;
  }
  computeLevels(m);
  const maxCount = Math.max(1, ...m.nodes.map(n => n.count || 0), ...m.edges.map(e => e.count || 0));
  slider.max = maxCount;
  const start = place(m, new Set(m.nodes.map(n => n.id)));

  nodesDS = new vis.DataSet(m.nodes.map(n => ({
    id: n.id, x: start[n.id].x, y: start[n.id].y, fixed: true, shape: "box",
    label: wrap(n.concept) + (counts ? "\n(" + n.count + ")" : ""),
    color: colors[kind(n.id)], font: {color: kind(n.id) === "obj" ? "#fff" : "#1f2933", size: 13},
    borderWidth: counts ? 1 + 3 * n.count / maxCount : 1,
    title: n.concept + (counts ? ": " + n.count + " draw(s)" : "") })));
  edgesDS = new vis.DataSet(m.edges.map((e, i) => ({
    id: i, from: e.source, to: e.target, arrows: "to",
    label: counts ? String(e.count) : e.relation,
    font: {size: 10, align: "middle", strokeWidth: 3, strokeColor: "#fff"}, color: {color: "#9aa5b1"},
    width: counts ? 1 + 4 * e.count / maxCount : 2, dashes: backEdges.has(i),
    title: counts
      ? Object.entries(e.relations || {[e.relation]: e.count}).map(([r, c]) => r + ": " + c).join(", ")
        + " (link seen in " + e.count + " draw(s))"
      : e.relation })));
  network.setData({nodes: nodesDS, edges: edgesDS});
  network.fit();
}

document.getElementById("min").oninput = () => {
  const m = current, min = +document.getElementById("min").value;
  document.getElementById("minval").textContent = min;
  const visible = new Set(m.nodes.filter(n => n.id === "obj" || n.count >= min).map(n => n.id));
  const pos = place(m, visible);
  nodesDS.update(m.nodes.map(n => visible.has(n.id)
    ? {id: n.id, hidden: false, x: pos[n.id].x, y: pos[n.id].y} : {id: n.id, hidden: true}));
  edgesDS.update(m.edges.map((e, i) => ({id: i, hidden: e.count < min || !visible.has(e.source) || !visible.has(e.target)})));
  network.fit();
};

// the drop-down: one entry per map, grouped
const pick = document.getElementById("pick");
const groups = {};
MAPS.forEach((m, i) => {
  if (!groups[m.group]) {
    groups[m.group] = document.createElement("optgroup");
    groups[m.group].label = m.group;
    pick.appendChild(groups[m.group]);
  }
  const o = document.createElement("option");
  o.value = i;
  o.textContent = m.label;
  groups[m.group].appendChild(o);
});
pick.onchange = () => render(MAPS[+pick.value]);
pick.value = START;
render(MAPS[START]);
</script></body></html>
"""


def read_graph(reply):
    """The graph JSON from a model reply, or None if it can't be read."""
    t = re.sub(r"^```(?:json)?|```$", "", (reply or "").strip(), flags=re.M).strip()
    try:
        graph = json.loads(t)
    except json.JSONDecodeError:
        a, b = t.find("{"), t.rfind("}")
        try:
            graph = json.loads(t[a:b + 1]) if 0 <= a < b else None
        except json.JSONDecodeError:
            graph = None
    return graph if isinstance(graph, dict) else None


def clean_graph(graph):
    """Keep only well-formed nodes and edges (edges need both ends to exist)."""
    nodes = [{"id": str(n["id"]), "concept": str(n["concept"])}
             for n in graph.get("nodes", []) if isinstance(n, dict) and "id" in n and "concept" in n]
    ids = {n["id"] for n in nodes}
    edges = [{"source": str(e["source"]), "target": str(e["target"]), "relation": str(e.get("relation", ""))}
             for e in graph.get("edges", []) if isinstance(e, dict)
             and str(e.get("source")) in ids and str(e.get("target")) in ids]
    return nodes, edges


def load_maps():
    """Every aggregate and every creative graph, as one list."""
    maps = []
    aggregates = []
    for f in AGGREGATES.glob("*.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        uses = sum(1 for n in d["nodes"] if n["id"].startswith("use"))
        aggregates.append({
            "kind": "aggregate", "file": f.name, "mtime": f.stat().st_mtime,
            "group": "Common-use aggregates",
            "label": f"{d['object']} | {d['model']} | {d['n_draws']} draws | {f.stem}",
            "title": f"{d['model']}: {d['object']} (common uses, {d['n_draws']} draws)",
            "meta": (f"{uses} distinct uses, {len(d['nodes'])} nodes, {len(d['edges'])} edges. File: {f.name}"),
            "nodes": d["nodes"], "edges": d["edges"],
            "sort": (d["object"].lower(), d["model"], f.name)})
    maps += sorted(aggregates, key=lambda m: m["sort"])

    creative = []
    for f in CREATIVE.rglob("*.json"):                          # every <short>_graphs/ subfolder
        d = json.loads(f.read_text(encoding="utf-8"))
        group = (f"Creative uses | {d['object']} | written by {d['generator_model']} | "
                 f"graphed by {d['parser_model']} | {Path(d['raw_file']).stem}")
        for i, g in enumerate(d["graphs"], 1):
            graph = read_graph(g["reply"])
            nodes, edges = clean_graph(graph) if graph else ([], [])
            meta = f"Graph file: {f.name}"
            if g.get("finish_reason") == "length":
                meta += ". This graph was CUT OFF by the token limit."
            detail = f"Use: {g['use']}\nExplanation: {g['explanation']}"
            if not nodes:
                detail += "\n\nThis graph could not be read. The model's reply was:\n" + str(g["reply"])
            creative.append({
                "kind": "creative", "file": f.name, "group": group, "label": f"{i}. {g['use']}",
                "title": f"{d['generator_model']}: {d['object']}: {g['use']}",
                "meta": meta, "detail": detail, "nodes": nodes, "edges": edges,
                "sort": (d["object"].lower(), d["generator_model"], f.name, i)})
    maps += sorted(creative, key=lambda m: m["sort"])
    return maps


def show_graph(file=None):
    """Open the graph page. `file` (optional) is the file to start on: an aggregate or a
    creative-graphs file, by name. By default it starts on the newest aggregate."""
    maps = load_maps()
    if not maps:
        print(f"No files in {AGGREGATES} or {CREATIVE}. Run aggregate.py or make_graphs.py first.")
        return

    start = None
    if file is not None:
        name = Path(file).name
        start = next((i for i, m in enumerate(maps) if m["file"] == name), None)
        if start is None:
            print(f"Can't find {file}. Starting on the default instead.")
    if start is None:
        aggregates = [i for i, m in enumerate(maps) if m["kind"] == "aggregate"]
        start = max(aggregates, key=lambda i: maps[i]["mtime"]) if aggregates else 0

    for m in maps:
        m.pop("sort", None)
        m.pop("mtime", None)
    page = (PAGE.replace("__MAPS__", json.dumps(maps).replace("</", "<\\/"))
                .replace("__START__", str(start)))
    VIEWS.mkdir(exist_ok=True)
    out = VIEWS / "maps.html"
    out.write_text(page, encoding="utf-8")
    webbrowser.open(out.resolve().as_uri())
    print(f"opened {out} ({len(maps)} graphs)")


if __name__ == "__main__":
    # Uncomment one.
    show_graph()                                   # newest aggregate; pick others from the drop-down
    # show_graph("llama_brick_aggregate_20261115-141428.json")
    # pass