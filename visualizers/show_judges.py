# disclosure: these scripts are AI generated, as they are only for the purpose of seeing pre-existing files better
"""
Browse the judges' ratings: by use, by model, averages and near-duplicate uses.
Writes and opens visualizers/graph_views/judges.html.
"""

import json
import re
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # the repo root: config.py
sys.path[:0] = [str(ROOT), str(ROOT / "generation")]   # config.py; aggregate.py (embeddings, cutoffs)

from config import JUDGES_DIR
from score_arm3 import arm3_score
from show_graph import read_graph as read_reply    # the JSON object in a judge reply, or None

JUDGES = JUDGES_DIR
VIEWS = Path(__file__).resolve().parent / "graph_views"     # the pages are written here


def raw_name(judge, creative_file, arm=None):
    """The list a creative graph file came from: the file name without the parser's prefix and its own timestamp.
    Different judges graph the same list into different files, so this is what lets the same use match across judges.
    Arm 0 judges the raw list file itself, whose name already is the list."""
    n = creative_file[:-5] if creative_file.endswith(".json") else creative_file
    if arm == 0:
        return n
    if n.startswith(judge + "_"):
        n = n[len(judge) + 1:]
    return re.sub(r"_\d{8}-\d{6}$", "", n)


def number(x):
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def score_1_to_5(reply):
    """The score in an Arm 0, 1 or 2 reply if it is a number from 1 to 5, else None."""
    s = number(reply.get("score"))
    return s if s is not None and 1 <= s <= 5 else None


def arm3_numbers(reply):
    """(m1, m2, m3) of an Arm 3 reply, each None if missing or of the wrong type."""
    passed = reply.get("metric_2_pass")
    return number(reply.get("metric_1_score")), passed if isinstance(passed, bool) else None, number(reply.get("metric_3_score"))


def latest_judgements():
    """The newest judge file per (judge, candidate, arm, object, creative file, use) as [(path, record)], and how many
    older-format files were skipped."""
    latest, skipped = {}, 0
    for f in sorted(JUDGES.glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        if "candidate_model" not in r or "files" not in r:
            skipped += 1                          # saved before the candidate model was recorded
            continue
        key = (r["judge"], r["candidate_model"], r["arm"], r["object"], r["files"]["creative_file"], r["use_number"])
        if key not in latest or r["time"] >= latest[key][1]["time"]:
            latest[key] = (f, r)
    return list(latest.values()), skipped


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Project 41 judge ratings</title>
<style>
  :root { --bg:#ffffff; --fg:#1f2933; --muted:#52606d; --line:#d5dae0; --panel:#f5f7fa; --accent:#2563eb; --bad:#b42318; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#14181d; --fg:#e4e8ec; --muted:#9aa5b1; --line:#323a44; --panel:#1c2229; --accent:#60a5fa; --bad:#f97066; }
  }
  body { margin:0; background:var(--bg); color:var(--fg); font:14px/1.45 system-ui, sans-serif; }
  header { padding:12px 20px; border-bottom:1px solid var(--line); display:flex; flex-wrap:wrap; gap:12px 24px; align-items:center; }
  h1 { font-size:16px; margin:0; }
  button.tab { font:inherit; padding:6px 12px; border:1px solid var(--line); background:var(--panel); color:var(--fg); border-radius:6px; cursor:pointer; }
  button.tab.on { background:var(--accent); border-color:var(--accent); color:#fff; }
  select { font:inherit; padding:3px 6px; background:var(--panel); color:var(--fg); border:1px solid var(--line); border-radius:4px; }
  main { padding:16px 20px; max-width:1150px; }
  .controls { display:flex; flex-wrap:wrap; gap:10px 20px; margin-bottom:14px; align-items:center; }
  .note { color:var(--muted); font-size:13px; margin:8px 0; }
  table { border-collapse:collapse; width:100%; }
  th, td { border-bottom:1px solid var(--line); padding:7px 10px; text-align:left; vertical-align:top; }
  th { font-size:12px; color:var(--muted); font-weight:600; }
  tr.use { cursor:pointer; }
  tr.use:hover { background:var(--panel); }
  tr.detail td { background:var(--panel); font-size:13px; }
  .expl { color:var(--muted); font-size:13px; }
  .chip { display:inline-block; min-width:26px; text-align:center; padding:1px 7px; border-radius:4px; font-weight:600; margin-right:4px; }
  .raw { font-size:12px; color:var(--muted); line-height:1.4; margin-top:4px; }
  .raw b { font-weight:600; color:var(--fg); }
  .fail { color:var(--bad); font-weight:600; }
  .pass { font-weight:600; }
  .bad { color:var(--bad); font-weight:700; cursor:help; }
  .cut { color:var(--bad); font-size:12px; }
  .stack { display:flex; height:26px; border-radius:4px; overflow:hidden; min-width:260px; background:var(--panel); }
  .stack div { display:flex; align-items:center; justify-content:center; font-weight:600; font-size:12px; }
  .track { height:18px; background:var(--panel); border-radius:3px; min-width:140px; position:relative; }
  .fill { height:100%; background:var(--accent); border-radius:3px; opacity:.85; }
  .track span { position:absolute; left:6px; top:0; font-size:12px; line-height:18px; font-weight:600; }
  .legend span { margin-right:12px; font-size:13px; }
  td.cell { text-align:center; font-weight:600; }
  td.cell small { display:block; font-weight:400; font-size:11px; opacity:.8; }
  td.diag { outline:3px solid #f59e0b; outline-offset:-3px; }
  td.marg, th.marg { background:var(--panel); }
  pre { white-space:pre-wrap; margin:4px 0; font:inherit; }
  td.n { font-variant-numeric:tabular-nums; }
  [hidden] { display:none !important; }
</style></head>
<body>
<header>
  <h1>Judge ratings</h1>
  <div>
    <button class="tab on" data-tab="v1">1. Ratings by use</button>
    <button class="tab" data-tab="v2">2. Breakdown by model</button>
    <button class="tab" data-tab="v3">3. Averages</button>
    <button class="tab" data-tab="v6">4. Same uses</button>
  </div>
  <label>Object <select id="obj"></select></label>
</header>
<main>
  <section id="v1">
    <div class="controls">
      <label>Judge <select id="j1"></select></label>
      <label>Candidate model <select id="c1"></select></label>
    </div>
    <div id="t1"></div>
  </section>
  <section id="v2" hidden>
    <div class="controls">
      <label>Judge <select id="j2"></select></label>
      <label>Arm <select id="a2"></select></label>
    </div>
    <div id="t2"></div>
  </section>
  <section id="v3" hidden>
    <div class="controls">
      <label>Arm <select id="a3"></select></label>
      <label id="m3label">Show <select id="m3"></select></label>
    </div>
    <div id="t3"></div>
  </section>
  <section id="v6" hidden>
    <div class="controls">
      <label>Same use when similarity is at least <input id="cut6" type="number" min="0.3" max="1" step="0.05" style="width:70px"></label>
      <label>Show <select id="min6"></select></label>
    </div>
    <div id="t6"></div>
  </section>
</main>
<script>
const DATA = __DATA__;
const SIM = __SIM__;           // per object: use wordings and their pairwise similarity (null if not embedded)
const DEFAULT_CUTOFF = __CUTOFF__;
const ARM = {0: "Arm 0 no prior", 1: "Arm 1 prose judge", 2: "Arm 2 graph judge", 3: "Arm 3 guided scores"};
const ARMS = [0, 1, 2, 3];
const METRIC = {score: "Score (1 to 5)", m1: "Raw: unexpectedness (0 to 1)", m2: "Raw: soundness pass rate", m3: "Raw: cheapness (0 to 1)"};
const RAMP = ["#dbeafe", "#93c5fd", "#60a5fa", "#2563eb", "#1e3a8a"];
const INK = ["#1f2933", "#1f2933", "#1f2933", "#ffffff", "#ffffff"];
const $ = (id) => document.getElementById(id);
const uniq = (a) => [...new Set(a)].sort();
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const mean = (a) => a.length ? a.reduce((x, y) => x + y, 0) / a.length : null;

const judges = uniq(DATA.map((d) => d.judge));
const cands = uniq(DATA.map((d) => d.cand));
const objs = uniq(DATA.map((d) => d.obj));

function fill(sel, items) {
  $(sel).innerHTML = items.map(([v, label]) => `<option value="${esc(v)}">${esc(label)}</option>`).join("");
}
fill("obj", [["*", "All objects"], ...objs.map((o) => [o, o])]);
fill("j1", judges.map((j) => [j, j]));
fill("c1", cands.map((c) => [c, c]));
fill("j2", judges.map((j) => [j, j]));
fill("a2", ARMS.map((a) => [a, ARM[a]]));
fill("a3", ARMS.map((a) => [a, ARM[a]]));
fill("m3", Object.entries(METRIC));
if (cands.includes(judges[0])) $("c1").value = judges[0];

const subset = (f) => DATA.filter((d) => ($("obj").value === "*" || d.obj === $("obj").value) && f(d));
// the number to average: the 1-5 score, or (arm 3 only) one of its raw scores
function value(d, metric) {
  if (d.arm !== 3 || metric === "score") return d.score;
  const v = d[metric];
  return v === null ? null : (metric === "m2" ? (v ? 1 : 0) : v);
}
function shade(v, lo, hi) {
  const i = Math.max(0, Math.min(4, Math.floor(((v - lo) / (hi - lo)) * 5)));
  return `background:${RAMP[i]};color:${INK[i]}`;
}
const chip = (v, text, lo, hi) => `<span class="chip" style="${shade(v, lo, hi)}">${text}</span>`;
const badMark = (d) => `<span class="bad" title="${esc((d.reply || "").slice(0, 300))}">?</span>`;
const cutMark = (d) => d.cut ? ` <span class="cut">cut off</span>` : "";

// ---------------- tab 1: ratings by use ----------------
function armCell(d) {
  if (!d) return "-";
  if (d.bad) return badMark(d) + cutMark(d);
  if (d.arm !== 3) return chip(d.score, d.score, 1, 5) + cutMark(d);
  return chip(d.score, d.score, 1, 5) + cutMark(d)
    + `<div class="raw">Raw scores:<br>unexpectedness <b>${d.m1.toFixed(2)}</b><br>soundness <b class="${d.m2 ? "pass" : "fail"}">${d.m2 ? "pass" : "fail"}</b><br>cheapness <b>${d.m3.toFixed(2)}</b></div>`;
}
function render1() {
  const j = $("j1").value, c = $("c1").value;
  const groups = new Map();
  for (const d of subset((d) => d.judge === j && d.cand === c)) {
    const k = [d.obj, d.raw, d.n].join("|");             // d.raw: the same list in every arm (arm 0 judges the raw file)
    if (!groups.has(k)) groups.set(k, {obj: d.obj, file: d.raw, n: d.n, use: d.use, expl: d.explanation, arms: {}});
    groups.get(k).arms[d.arm] = d;
  }
  const rows = [...groups.values()].sort((a, b) => (a.obj + a.file).localeCompare(b.obj + b.file) || a.n - b.n);
  if (!rows.length) { $("t1").innerHTML = `<p class="note">No judgements by ${esc(j)} on ${esc(c)} uses for this object.</p>`; return; }
  let html = `<p class="note">Judge <b>${esc(j)}</b> rating <b>${esc(c)}</b>'s uses. Score 1 to 5 in every arm. Arm 3 also lists its raw scores. Click a row for the critique and the files used.</p>
    <table><tr><th>Object</th><th>Candidate use</th>${ARMS.map((a) => `<th>Arm ${a}</th>`).join("")}</tr>`;
  rows.forEach((r, i) => {
    html += `<tr class="use" data-i="${i}"><td>${esc(r.obj)}</td>
      <td><b>${r.n}. ${esc(r.use)}</b><div class="expl">${esc(r.expl)}</div></td>
      ${ARMS.map((a) => `<td>${armCell(r.arms[a])}</td>`).join("")}</tr>
      <tr class="detail" id="d${i}" hidden><td colspan="${2 + ARMS.length}">${ARMS.filter((a) => r.arms[a]).map((a) => {
        const d = r.arms[a];
        return `<div><b>${ARM[a]}</b> (${esc(d.file)})${d.bad ? "<pre>Unreadable reply: " + esc(d.reply) + "</pre>" : ""}
          ${d.critique ? "<pre>" + esc(d.critique) + "</pre>" : ""}
          <div class="expl">Files used: ${Object.entries(d.files).map(([k, v]) => esc(k) + " = " + esc(v)).join(" ; ")}</div></div><br>`;
      }).join("")}</td></tr>`;
  });
  $("t1").innerHTML = html + "</table>";
}
$("t1").addEventListener("click", (e) => {
  const tr = e.target.closest("tr.use");
  if (tr) { const d = $("d" + tr.dataset.i); d.hidden = !d.hidden; }
});

// ---------------- tab 2: breakdown by model ----------------
function render2() {
  const j = $("j2").value, a = +$("a2").value;
  const all = subset((d) => d.judge === j && d.arm === a);
  const good = all.filter((d) => !d.bad);
  const models = uniq(all.map((d) => d.cand));
  if (!models.length) { $("t2").innerHTML = `<p class="note">No ${ARM[a]} judgements by ${esc(j)} for this object.</p>`; return; }
  const nbad = all.length - good.length;
  const note = nbad ? `<p class="note">${nbad} unreadable replies are not counted.</p>` : "";
  const raw = a === 3;      // arm 3 also gets its three raw scores, labeled "raw"
  const bar = (v, pct) => `<div class="track"><div class="fill" style="width:${(v * 100).toFixed(0)}%"></div><span>${pct ? (v * 100).toFixed(0) + "%" : v.toFixed(2)}</span></div>`;
  let html = `<p class="note">Judge <b>${esc(j)}</b>, ${ARM[a]}: how many of each candidate model's uses got each score (1 to 5).${raw ? " Arm 3's score is converted from its three raw scores; their averages are in the last three columns." : ""}</p>${note}
    <p class="legend">${[1, 2, 3, 4, 5].map((s) => chip(s, s, 1, 5)).join(" ")}</p>
    <table><tr><th>Candidate model</th><th>Uses</th><th>Mean score</th><th>Score counts (1 to 5)</th>${raw ? `<th>${METRIC.m1} (mean)</th><th>${METRIC.m2}</th><th>${METRIC.m3} (mean)</th>` : ""}</tr>`;
  for (const c of models) {
    const rows = good.filter((d) => d.cand === c);
    const counts = [1, 2, 3, 4, 5].map((s) => rows.filter((d) => d.score === s).length);
    html += `<tr><td>${esc(c)}</td><td>${rows.length}</td><td>${rows.length ? mean(rows.map((d) => d.score)).toFixed(2) : "-"}</td>
      <td><div class="stack">${counts.map((n, i) => n ? `<div style="flex:${n};background:${RAMP[i]};color:${INK[i]}" title="score ${i + 1}: ${n}">${n}</div>` : "").join("")}</div></td>`
      + (raw ? `<td>${rows.length ? bar(mean(rows.map((d) => d.m1)), false) : "-"}</td>
      <td>${rows.length ? bar(mean(rows.map((d) => d.m2 ? 1 : 0)), true) : "-"}</td>
      <td>${rows.length ? bar(mean(rows.map((d) => d.m3)), false) : "-"}</td>` : "") + "</tr>";
  }
  $("t2").innerHTML = html + "</table>";
}

// ---------------- tab 3: averages over every pair ----------------
function render3() {
  const a = +$("a3").value, m = $("m3").value;
  $("m3label").hidden = a !== 3;
  const rawMetric = a === 3 && m !== "score";          // the raw scores run 0 to 1, the score 1 to 5
  const lo = rawMetric ? 0 : 1, hi = rawMetric ? 1 : 5;
  const rows = subset((d) => d.arm === a && !d.bad && value(d, m) !== null);
  if (!rows.length) { $("t3").innerHTML = `<p class="note">No ${ARM[a]} judgements for this object.</p>`; return; }
  const fmt = (v) => rawMetric && m === "m2" ? (v * 100).toFixed(0) + "%" : v.toFixed(2);
  const cellOf = (list, cls) => {
    if (!list.length) return `<td class="cell ${cls}">-</td>`;
    const v = mean(list.map((d) => value(d, m)));
    return `<td class="cell ${cls}" style="${shade(v, lo, hi)}">${fmt(v)}<small>n = ${list.length}</small></td>`;
  };
  const what = rawMetric ? METRIC[m] : "score (1 to 5)";
  let html = `<p class="note">${esc(what)}: average per pair, ${ARM[a]}. Rows are judges, columns are the models that wrote the uses. Outlined cells: a judge rating its own model's uses. The last row and column average everything in them (all ratings, not an average of averages).</p>
    <table><tr><th>Judge / Candidate</th>${cands.map((c) => `<th>${esc(c)}</th>`).join("")}<th class="marg">All candidates</th></tr>`;
  for (const j of judges) {
    html += `<tr><th>${esc(j)}</th>` + cands.map((c) => cellOf(rows.filter((d) => d.judge === j && d.cand === c), j === c ? "diag" : "")).join("")
      + cellOf(rows.filter((d) => d.judge === j), "marg") + "</tr>";
  }
  html += `<tr><th class="marg">All judges</th>` + cands.map((c) => cellOf(rows.filter((d) => d.cand === c), "marg")).join("") + cellOf(rows, "marg") + "</tr>";
  $("t3").innerHTML = html + "</table>";
}

// ---------------- tab 4: same uses ----------------
$("cut6").value = DEFAULT_CUTOFF;
fill("min6", [["2", "groups of 2 or more uses (within or across models)"], ["m2", "groups written by 2 or more models"], ["1", "every use, including single ones"]]);
const plain = (t) => String(t).toLowerCase().replace(/[^a-z0-9 ]+/g, " ").replace(/\s+/g, " ").trim();
function itemsFor(obj) {                              // one item per candidate use, with the score each judge and arm gave it
  const map = new Map();
  for (const d of DATA) {
    if (d.obj !== obj || d.bad || d.score === null) continue;
    const k = [d.cand, d.raw, d.n].join("|");        // d.raw: the same list, whichever judge graphed it
    if (!map.has(k)) map.set(k, {cand: d.cand, list: ((d.raw.match(/_(\d{2})_\d{8}-\d{6}/) || [])[1] || "?"), n: d.n, use: d.use, scores: {}});
    map.get(k).scores[d.judge + "|" + d.arm] = d.score;
  }
  return [...map.values()];
}
function similarity(obj, items) {                     // a function (i, j) -> similarity of two items
  const s = SIM && SIM[obj];
  if (!s) return (i, j) => plain(items[i].use) === plain(items[j].use) ? 1 : 0;
  const at = new Map(s.uses.map((u, i) => [u, i]));
  return (i, j) => items[i].use === items[j].use ? 1 : s.sim[at.get(items[i].use)][at.get(items[j].use)];
}
function groupUses(items, sim, cutoff) {              // average-linkage clustering: merge while the best average similarity >= cutoff
  const n = items.length;
  const D = Array.from({length: n}, (_, i) => Array.from({length: n}, (_, j) => i === j ? -1 : sim(i, j)));
  const size = new Array(n).fill(1), alive = new Array(n).fill(true), members = items.map((_, i) => [i]);
  for (;;) {
    let best = -1, bi = -1, bj = -1;
    for (let i = 0; i < n; i++) if (alive[i]) for (let j = i + 1; j < n; j++) if (alive[j] && D[i][j] > best) { best = D[i][j]; bi = i; bj = j; }
    if (best < cutoff || bi < 0) break;
    for (let k = 0; k < n; k++) if (alive[k] && k !== bi && k !== bj) {
      D[bi][k] = D[k][bi] = (size[bi] * D[bi][k] + size[bj] * D[bj][k]) / (size[bi] + size[bj]);
    }
    size[bi] += size[bj]; members[bi] = members[bi].concat(members[bj]); alive[bj] = false;
  }
  return members.filter((_, i) => alive[i]);
}
function render6() {
  const cutoff = parseFloat($("cut6").value) || DEFAULT_CUTOFF, mode = $("min6").value;
  const chosen = $("obj").value === "*" ? objs : [$("obj").value];
  let html = `<p class="note">Candidate uses that are the same or nearly the same, grouped within each object. ${SIM ? "Similarity is the cosine of sentence embeddings of the use text." : "Embeddings are not available, so only uses with identical wording are grouped (pip install sentence-transformers, then rerun show_judges.py)."}
    A group is built by merging while the average similarity stays at or above ${cutoff}; lower the number to group more loosely. Each row is one candidate use: the model that wrote it, then the score each judge gave it in each arm.</p>`;
  let shown = 0;
  for (const obj of chosen) {
    const items = itemsFor(obj);
    if (!items.length) continue;
    const sim = similarity(obj, items);
    const groups = groupUses(items, sim, cutoff).filter((g) => mode === "1" || (mode === "2" ? g.length >= 2 : new Set(g.map((i) => items[i].cand)).size >= 2))
      .sort((a, b) => b.length - a.length);
    if (!groups.length) continue;
    html += `<h3 style="font-size:15px;margin:22px 0 6px">${esc(obj)}: ${groups.length} group${groups.length === 1 ? "" : "s"}</h3>`;
    for (const g of groups) {
      shown++;
      const cols = uniq(g.flatMap((i) => Object.keys(items[i].scores))).sort((x, y) => { const [jx, ax] = x.split("|"), [jy, ay] = y.split("|"); return jx.localeCompare(jy) || ax - ay; });
      const rep = g.reduce((best, i) => { const avg = (i2) => g.length < 2 ? 0 : g.reduce((s, k) => s + (k === i2 ? 0 : sim(i2, k)), 0) / (g.length - 1); return avg(i) > avg(best) ? i : best; }, g[0]);
      const who = Object.entries(g.reduce((m, i) => (m[items[i].cand] = (m[items[i].cand] || 0) + 1, m), {})).map(([c, n]) => `${esc(c)} × ${n}`).join(", ");
      const rows = g.slice().sort((a, b) => items[a].cand.localeCompare(items[b].cand) || items[a].list.localeCompare(items[b].list) || items[a].n - items[b].n);
      html += `<p style="margin:14px 0 4px"><b>${esc(items[rep].use)}</b> <span class="expl">${g.length} use${g.length === 1 ? "" : "s"}: ${who}</span></p>
        <table><tr><th>Candidate</th><th>Use as written</th>${cols.map((c) => { const [j, a] = c.split("|"); return `<th>${esc(j)}<br>Arm ${a}</th>`; }).join("")}</tr>`;
      for (const i of rows) {
        const it = items[i];
        html += `<tr><td>${esc(it.cand)}<div class="expl">list ${esc(it.list)}, use ${it.n}</div></td><td>${esc(it.use)}</td>`
          + cols.map((c) => it.scores[c] === undefined ? "<td>-</td>" : `<td>${chip(it.scores[c], it.scores[c], 1, 5)}</td>`).join("") + "</tr>";
      }
      if (g.length > 1) {
        html += `<tr><td colspan="2"><b>Mean over these uses</b></td>` + cols.map((c) => {
          const v = g.map((i) => items[i].scores[c]).filter((x) => x !== undefined);
          return v.length ? `<td class="n"><b>${mean(v).toFixed(2)}</b></td>` : "<td>-</td>";
        }).join("") + "</tr>";
      }
      html += "</table>";
    }
  }
  $("t6").innerHTML = shown ? html : html + `<p class="note">No groups to show at this setting.</p>`;
}

// ---------------- wiring ----------------
const renderers = {v1: render1, v2: render2, v3: render3, v6: render6};
let current = "v1";
function show(tab) {
  current = tab;
  for (const t of Object.keys(renderers)) $(t).hidden = t !== tab;
  document.querySelectorAll("button.tab").forEach((b) => b.classList.toggle("on", b.dataset.tab === tab));
  renderers[tab]();
}
document.querySelectorAll("button.tab").forEach((b) => b.addEventListener("click", () => show(b.dataset.tab)));
["obj", "j1", "c1", "j2", "a2", "a3", "m3", "cut6", "min6"].forEach((id) => $(id).addEventListener("change", () => renderers[current]()));
show("v1");
</script>
</body></html>
"""


def use_similarity(data):
    """Cosine similarity between every pair of distinct use wordings, per object. Same embedding model as
    aggregate.py. Returns None if the embeddings can't be made (sentence-transformers missing)."""
    try:
        from aggregate import embed
        out = {}
        for obj in sorted({d["obj"] for d in data}):
            uses = sorted({d["use"] for d in data if d["obj"] == obj})
            if len(uses) < 2:
                continue
            v = embed(uses)
            out[obj] = {"uses": uses, "sim": [[round(float(x), 2) for x in row] for row in (v @ v.T)]}
        return out
    except Exception as e:
        print(f"  could not embed the uses ({type(e).__name__}); the Same uses tab will group only identical wordings. "
              "To add it: pip install sentence-transformers")
        return None


def show_judges():
    latest, skipped = latest_judgements()
    if skipped:
        print(f"skipped {skipped} older files that don't record the candidate model")
    if not latest:
        print(f"No usable judge files in {JUDGES}")
        return

    data, unreadable = [], 0
    for f, r in latest:
        reply = read_reply(r["reply"]) or {}
        d = {"file": f.name, "judge": r["judge"], "cand": r["candidate_model"], "arm": r["arm"], "obj": r["object"],
             "files": r["files"], "raw": raw_name(r["judge"], r["files"]["creative_file"], r["arm"]), "n": r["use_number"], "use": r["use"], "explanation": r["explanation"],
             "score": None, "critique": None, "m1": None, "m2": None, "m3": None,
             "cut": r.get("finish_reason") == "length", "bad": False, "reply": r["reply"]}
        if r["arm"] in (0, 1, 2):
            d["score"] = score_1_to_5(reply)
            d["critique"] = reply.get("critique")
            d["bad"] = d["score"] is None
        else:
            d["m1"], d["m2"], d["m3"] = arm3_numbers(reply)
            d["bad"] = None in (d["m1"], d["m2"], d["m3"])
            if not d["bad"]:
                d["score"], _ = arm3_score(d["m1"], d["m2"], d["m3"])      # the 1 to 5 score (see score_arm3.py)
        unreadable += d["bad"]
        data.append(d)

    print("embedding the uses for the Same uses tab ...")
    sim = use_similarity(data)
    try:
        from aggregate import CUTOFF_USE
    except Exception:
        CUTOFF_USE = 0.75
    VIEWS.mkdir(exist_ok=True)
    out = VIEWS / "judges.html"
    page = PAGE.replace("__SIM__", json.dumps(sim, ensure_ascii=False)).replace("__CUTOFF__", str(CUTOFF_USE))
    page = page.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    out.write_text(page, encoding="utf-8")
    print(f"{len(data)} judgements from {len(list(JUDGES.glob('*.json')))} files" + (f", {unreadable} unreadable replies" if unreadable else ""))
    webbrowser.open(out.resolve().as_uri())


if __name__ == "__main__":
    show_judges()