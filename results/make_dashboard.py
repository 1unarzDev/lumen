"""Build results/dashboard.html from results/*.csv, *_curves.npz and status.json (ENGINEERING_LOOP §6).

    make dashboard
"""
from __future__ import annotations

import csv
import glob
import html
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
METRICS = [("auc", "Anytime Q (AUC)"), ("auc_any", "Found, any class"), ("HOTA", "HOTA"), ("IDF1", "ID-F1"),
           ("GOSPA", "GOSPA (m)"), ("energy_wh", "Energy (Wh)")]
SERIES = ["--s1", "--s2", "--s3", "--s4", "--s5"]


def esc(s):
    return html.escape(str(s))


def table(rows):
    methods = sorted({r["method"] for r in rows}, key=lambda m: (m != "lumen", m))
    out = ['<div class="scroll"><table><thead><tr><th>Method</th><th class="n">Worlds</th>']
    out += [f'<th class="n">{esc(lbl)}</th>' for _, lbl in METRICS] + ["</tr></thead><tbody>"]
    best = {}
    for k, _ in METRICS:
        vals = {m: np.mean([float(r[k]) for r in rows if r["method"] == m]) for m in methods}
        best[k] = (min if k in ("GOSPA", "energy_wh") else max)(vals, key=vals.get)
    for m in methods:
        sub = [r for r in rows if r["method"] == m]
        out.append(f'<tr><td class="m">{esc(m)}</td><td class="n">{len(sub)}</td>')
        for k, _ in METRICS:
            v = np.array([float(r[k]) for r in sub])
            se = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
            cls = "n best" if best[k] == m else "n"
            out.append(f'<td class="{cls}">{v.mean():.3f}<span class="se">±{se:.3f}</span></td>')
        out.append("</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


def curve_svg(curves, t_end):
    W, H, L, B, T, R = 560, 220, 44, 30, 12, 12
    ymax = max(0.05, max(float(np.mean(c, 0).max()) for c in curves.values()) * 1.15)
    ymax = float(np.ceil(ymax * 20) / 20)
    sx = lambda i, n: L + (W - L - R) * i / max(n - 1, 1)
    sy = lambda v: T + (H - T - B) * (1 - v / ymax)
    g = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Anytime picture quality over mission time">']
    for k in range(5):
        v = ymax * k / 4
        g.append(f'<line x1="{L}" x2="{W-R}" y1="{sy(v):.1f}" y2="{sy(v):.1f}" class="grid"/>'
                 f'<text x="{L-6}" y="{sy(v)+4:.1f}" class="ax" text-anchor="end">{v:.2f}</text>')
    for k in range(5):
        x = L + (W - L - R) * k / 4
        g.append(f'<text x="{x:.1f}" y="{H-10}" class="ax" text-anchor="middle">{t_end*k/4:.0f} s</text>')
    legend = []
    for j, (m, c) in enumerate(sorted(curves.items(), key=lambda kv: (kv[0] != "lumen", kv[0]))):
        mean = np.mean(c, 0)
        n = len(mean)
        pts = " ".join(f"{sx(i, n):.1f},{sy(v):.1f}" for i, v in enumerate(mean))
        col = SERIES[j % len(SERIES)]
        g.append(f'<polyline points="{pts}" fill="none" stroke="var({col})" stroke-width="{2.4 if m=="lumen" else 1.6}"/>')
        g.append(f'<circle cx="{sx(n-1, n):.1f}" cy="{sy(mean[-1]):.1f}" r="3" fill="var({col})"/>')
        legend.append(f'<span class="key"><i style="background:var({col})"></i>{esc(m)}</span>')
    g.append("</svg>")
    return f'<div class="legend">{"".join(legend)}</div>' + "".join(g)


def ablation_table(rows):
    """Variant x method mean AUC (a sensor-combination ablation file)."""
    variants = list(dict.fromkeys(r["variant"] for r in rows))
    methods = sorted({r["method"] for r in rows}, key=lambda m: (m != "lumen", m))
    out = ['<div class="scroll"><table><thead><tr><th>Sensor suite</th>']
    out += [f'<th class="n">{esc(m)}</th>' for m in methods] + ["</tr></thead><tbody>"]
    for v in variants:
        out.append(f'<tr><td class="m">{esc(v)}</td>')
        for m in methods:
            a = np.array([float(r["auc"]) for r in rows if r["variant"] == v and r["method"] == m])
            out.append(f'<td class="n">{a.mean():.3f}<span class="se">n={len(a)}</span></td>' if len(a) else '<td class="n">–</td>')
        out.append("</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


def tuning_block():
    out = []
    for d in ("asv", "rov"):
        p = os.path.join(HERE, f"tuned_{d}.json")
        if not os.path.exists(p):
            continue
        tj = json.load(open(p))
        rows = "".join(f'<tr><td class="m">{esc(m)}</td><td class="n">{v["auc"]:.3f}</td><td class="n">{v["n_eval"]}</td>'
                       f'<td>{esc(", ".join(f"{k} {x}" for k, x in v["knobs"].items()) or "defaults")}</td></tr>'
                       for m, v in sorted(tj.items(), key=lambda kv: -kv[1]["auc"]))
        out.append(f'<section class="run"><header><h3>tuned knobs — {d.upper()}</h3><span class="pill ok">equal budget, tuning seeds</span></header>'
                   f'<div class="scroll"><table><thead><tr><th>Method</th><th class="n">AUC</th><th class="n">configs</th><th>best knobs</th></tr></thead>'
                   f'<tbody>{rows}</tbody></table></div></section>')
    return "".join(out)


def main():
    st = json.load(open(os.path.join(HERE, "status.json")))
    blocks = []
    invalid = st.get("invalid_runs", {})
    for path in sorted(glob.glob(os.path.join(HERE, "*.csv")), key=os.path.getmtime, reverse=True):
        name = os.path.basename(path)[:-4]
        rows = list(csv.DictReader(open(path)))
        if not rows or "method" not in rows[0] or "auc" not in rows[0]:
            continue
        if "variant" in rows[0]:
            blocks.append(f'<section class="run"><header><h3>{esc(name)}</h3><span class="pill ok">sensor ablation, default knobs</span></header>'
                          f'{ablation_table(rows)}</section>')
            continue
        if any(k not in rows[0] for k, _ in METRICS):
            continue
        cpath = os.path.join(HERE, f"{name}_curves.npz")
        svg = ""
        if os.path.exists(cpath):
            cz = np.load(cpath)
            curves = {k: cz[k] for k in cz.files}
            svg = curve_svg(curves, len(next(iter(curves.values()))[0]))
        stub = name.startswith("stub")
        tag = '<span class="pill warn">stub sensors — scaffolding, not a result</span>' if stub else '<span class="pill ok">real sensor models</span>'
        if name in invalid:
            tag += f'<span class="pill warn">invalid: {esc(invalid[name])}</span>'
        blocks.append(f'<section class="run"><header><h3>{esc(name)}</h3>{tag}</header>{table(rows)}'
                      f'<figure>{svg}<figcaption>Snapshot class-aware HOTA of the reported picture vs mission time, mean over worlds. Area under this curve is the headline.</figcaption></figure></section>')
    comp = "".join(f'<li><span class="pill s-{esc(c["state"]).replace(" ", "-")}">{esc(c["state"])}</span>'
                   f'<div><b>{esc(c["name"])}</b><small>{esc(c["note"])}</small></div></li>' for c in st["components"])
    perf = "".join(f'<tr><td>{esc(p["what"])}</td><td class="n">{esc(p["value"])}</td><td class="n">{esc(p["target"])}</td></tr>' for p in st["perf"])
    issues = "".join(f"<li>{esc(i)}</li>" for i in st["issues"])
    page = TEMPLATE.format(updated=esc(st["updated"]), milestone=esc(st["milestone"]), note=esc(st["milestone_note"]),
                           comp=comp, perf=perf, issues=issues,
                           runs=tuning_block() + "".join(blocks) or '<p class="empty">No result files yet. Runs write results/&lt;tag&gt;_&lt;domain&gt;.csv.</p>')
    open(os.path.join(HERE, "dashboard.html"), "w").write(page)
    print("wrote results/dashboard.html")


TEMPLATE = """<title>lumen Results</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
/* Layout: one reading column; status strip, component board, then one block per dev run (table + anytime curve). */
:root {{
  --bg: #eef1f4; --panel: #ffffff; --ink: #17202b; --muted: #5b6878; --line: #d5dce4;
  --accent: #c27a12; --ok: #2f7d4f; --warn: #a3590b; --idle: #7a8794;
  --s1: #c27a12; --s2: #3d6fb0; --s3: #6b8f3a; --s4: #8a5aa8; --s5: #4f9ea3;
  --display: "Instrument Sans", "Segoe UI", system-ui, sans-serif;
  --body: "Instrument Sans", "Segoe UI", system-ui, sans-serif;
  --mono: "IBM Plex Mono", ui-monospace, "SFMono-Regular", Menlo, monospace;
}}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{
  --bg: #0f151c; --panel: #161e27; --ink: #e3e9ef; --muted: #93a1b0; --line: #273341;
  --accent: #e3a043; --ok: #5fbf86; --warn: #e3a043; --idle: #7d8a97;
  --s1: #e3a043; --s2: #7aa7e0; --s3: #9cc46a; --s4: #b994d6; --s5: #7cc7cb; color-scheme: dark; }} }}
:root[data-theme="dark"] {{
  --bg: #0f151c; --panel: #161e27; --ink: #e3e9ef; --muted: #93a1b0; --line: #273341;
  --accent: #e3a043; --ok: #5fbf86; --warn: #e3a043; --idle: #7d8a97;
  --s1: #e3a043; --s2: #7aa7e0; --s3: #9cc46a; --s4: #b994d6; --s5: #7cc7cb; color-scheme: dark; }}
body {{ background: var(--bg); color: var(--ink); font-family: var(--body); font-size: 15px; line-height: 1.5; }}
main {{ max-width: 980px; margin: 0 auto; padding-block: 28px 56px;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px));
  display: grid; gap: 28px; }}
h1, h2, h3 {{ font-family: var(--display); text-wrap: balance; margin: 0; }}
h1 {{ font-size: 1.9rem; letter-spacing: -0.01em; }}
h2 {{ font-size: 1.05rem; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); font-weight: 600; }}
h3 {{ font-size: 1.1rem; font-family: var(--mono); font-weight: 500; }}
.top {{ display: grid; gap: 8px; }}
.top p {{ margin: 0; color: var(--muted); max-width: 70ch; }}
.ms {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }}
.ms b {{ font-family: var(--mono); color: var(--accent); }}
small, .ax, .se {{ font-family: var(--mono); }}
.board {{ list-style: none; margin: 0; padding: 0; display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 10px; }}
.board li {{ display: flex; gap: 10px; align-items: flex-start; background: var(--panel); border: 1px solid var(--line); border-radius: 6px; padding: 10px 12px; min-width: 0; }}
.board li div {{ display: grid; gap: 2px; min-width: 0; }}
.board small {{ color: var(--muted); font-size: 0.78rem; }}
.pill {{ font-family: var(--mono); font-size: 0.72rem; padding: 2px 8px; border-radius: 99px; border: 1px solid currentColor; white-space: nowrap; flex: none; }}
.s-built, .s-tested, .ok {{ color: var(--ok); }}
.s-in-progress, .warn {{ color: var(--warn); }}
.s-pending {{ color: var(--idle); }}
.scroll {{ overflow-x: auto; }}
table {{ border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }}
th, td {{ padding: 7px 10px; border-bottom: 1px solid var(--line); text-align: left; white-space: nowrap; }}
th {{ font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); font-weight: 600; }}
td.n, th.n {{ text-align: right; font-family: var(--mono); }}
td.best {{ color: var(--accent); font-weight: 500; }}
td.m {{ font-family: var(--mono); }}
.se {{ color: var(--muted); font-size: 0.75em; margin-left: 4px; }}
.run {{ background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 16px; display: grid; gap: 14px; min-width: 0; }}
.run header {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }}
figure {{ margin: 0; display: grid; gap: 6px; }}
figcaption {{ color: var(--muted); font-size: 0.85rem; }}
svg {{ width: 100%; max-width: 100%; height: auto; }}
svg .grid {{ stroke: var(--line); stroke-width: 1; }}
svg .ax {{ fill: var(--muted); font-size: 11px; }}
.legend {{ display: flex; flex-wrap: wrap; gap: 14px; font-family: var(--mono); font-size: 0.8rem; }}
.key i {{ display: inline-block; width: 14px; height: 3px; margin-right: 6px; vertical-align: middle; }}
.issues {{ margin: 0; padding-left: 1.2em; display: grid; gap: 6px; max-width: 75ch; }}
.empty {{ color: var(--muted); }}
section > h2 {{ margin-bottom: 10px; }}
</style>
<main>
  <div class="top">
    <h1>lumen results</h1>
    <div class="ms"><span class="pill warn">{milestone}</span><b>updated {updated}</b></div>
    <p>{note}</p>
  </div>
  <section><h2>System components</h2><ul class="board">{comp}</ul></section>
  <section><h2>Dev runs</h2><div style="display:grid;gap:16px">{runs}</div></section>
  <section><h2>Simulator speed</h2><div class="scroll"><table><thead><tr><th>Measure</th><th class="n">Now</th><th class="n">Target</th></tr></thead><tbody>{perf}</tbody></table></div></section>
  <section><h2>Open issues</h2><ul class="issues">{issues}</ul></section>
</main>
"""

if __name__ == "__main__":
    main()
