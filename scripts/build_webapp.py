"""
Build `webapp/index.html` — a single self-contained page with the results.

Data is inlined at build time from `submission_artifacts/`, so the page needs no
server, no network and no build step to view: open the file.

Chart colours are the validated reference categorical palette (slots 1-4),
checked with the data-viz validator in both modes:
  light  worst adjacent CVD dE 9.1, normal-vision dE 22.9, two slots below 3:1
         contrast -> relief supplied as a table view under every chart
  dark   worst adjacent CVD dE 8.4, normal-vision dE 19.8, all slots >= 3:1
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ART = "submission_artifacts"
OUT = "webapp/index.html"


def load(name, default=None):
    p = os.path.join(ART, name)
    if not os.path.exists(p):
        return default
    return json.load(open(p, encoding="utf-8"))


def collect():
    e1 = load("e1_static_analysis.json", {})
    e2 = load("e2_parity.json", {"rows": []})
    e3 = load("e3_collision_floor.json", {"rows": []})
    e4 = load("e4_controls.json", {"rows": []})
    e5 = load("e5_mixture_shift.json", {"rows": []})
    e6 = load("e6_zero_shot_vocab.json", {})
    e7 = load("e7_vocab_scaling.json", {"rows": []})
    e8 = load("e8_topk_trie.json", {})
    e9 = load("e9_free_decode.json", {"examples": []})
    e10 = load("e10_orthographic_explainability.json", {})
    ev = load("evidence.json", {"checks": [], "n_pass": 0, "n_checks": 0})

    # collisions by script, four configurations
    cols = e1.get("collisions_v5_scale", {})
    scripts, series = [], {}
    if cols:
        base = cols.get("prefix_P32", {}).get("per_script", {})
        scripts = [s for s, r in sorted(base.items(),
                                        key=lambda kv: -kv[1]["collision_rate"])
                   if r["n_tokens"] >= 500]
        for key, label in [("prefix_P32", "prefix, 32B"),
                           ("prefix_P48", "prefix, 48B"),
                           ("prefix_P64", "prefix, 64B"),
                           ("prefix_suffix_P32", "prefix+suffix, 32B")]:
            ps = cols.get(key, {}).get("per_script", {})
            series[label] = [100 * ps.get(s, {}).get("collision_rate", 0) for s in scripts]

    # parity, averaged over seeds
    agg = {}
    for r in e2.get("rows", []):
        agg.setdefault(r["name"], []).append(r)
    order = ["dense_untied", "dense_tied", "kron_in_dense_out",
             "rk_untied", "rk_tied", "rk_tied_nobias"]
    parity = [{"name": n,
               "bpb": sum(x["val_bpb"] for x in agg[n]) / len(agg[n]),
               "params": agg[n][0]["token_facing_params"],
               "note": agg[n][0]["note"],
               "seeds": len(agg[n])}
              for n in order if n in agg]

    return {
        "collision_scripts": scripts,
        "collision_series": series,
        "collision_overall": {k: cols.get(k, {}).get("collision_rate", 0)
                              for k in ("prefix_P32", "prefix_P48", "prefix_P64",
                                        "prefix_suffix_P32")},
        "truncation_32": cols.get("prefix_P32", {}).get("truncation_rate", 0),
        "v5_V": e1.get("v5_vocab_size", 0),
        "arithmetic": e1.get("parameter_arithmetic", {}),
        "flops": e1.get("head_flops", {}),
        "rank": e1.get("rank", {}),
        "parity": parity,
        "floor": e3.get("rows", []),
        "floor_baseline": e3.get("baseline_nats"),
        "controls": e4.get("rows", []),
        "mixture": [{k: v for k, v in r.items() if k != "history"}
                    for r in e5.get("rows", [])],
        "zeroshot": e6,
        "scaling": e7.get("rows", []),
        "topk": e8,
        "spell": e9.get("examples", [])[:8],
        "ortho": e10,
        "evidence": {"checks": [{"id": c["id"], "result": c["result"],
                                 "requirement": c["requirement"],
                                 "recomputed": c["recomputed"]}
                                for c in ev.get("checks", [])],
                     "n_pass": ev.get("n_pass", 0), "n_checks": ev.get("n_checks", 0)},
    }


HTML = r"""<!doctype html>
<html lang="en" data-theme="light">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Reverse Kronecker — ERA V5 Session 7</title>
<style>
:root{
  color-scheme:light;
  --plane:#f9f9f7; --surface:#fcfcfb;
  --ink:#0b0b0b; --ink2:#52514e; --muted:#898781;
  --grid:#e1e0d9; --axis:#c3c2b7; --border:rgba(11,11,11,.10);
  --s1:#2a78d6; --s2:#eb6834; --s3:#1baf7a; --s4:#eda100; --s8:#e34948;
  --good:#006300;
}
:root[data-theme="dark"]{
  color-scheme:dark;
  --plane:#0d0d0d; --surface:#1a1a19;
  --ink:#fff; --ink2:#c3c2b7; --muted:#898781;
  --grid:#2c2c2a; --axis:#383835; --border:rgba(255,255,255,.10);
  --s1:#3987e5; --s2:#d95926; --s3:#199e70; --s4:#c98500; --s8:#e66767;
  --good:#0ca30c;
}
*{box-sizing:border-box}
body{margin:0;background:var(--plane);color:var(--ink);
  font:15px/1.62 system-ui,-apple-system,"Segoe UI",sans-serif;
  -webkit-font-smoothing:antialiased}
.wrap{max-width:1080px;margin:0 auto;padding:40px 22px 90px}
header{border-bottom:2px solid var(--ink);padding-bottom:22px;margin-bottom:34px}
.kicker{font:600 11px/1 system-ui;letter-spacing:.13em;text-transform:uppercase;
  color:var(--s1);margin-bottom:12px}
h1{font-size:33px;line-height:1.15;margin:0 0 10px;letter-spacing:-.02em}
h2{font-size:20px;margin:52px 0 6px;letter-spacing:-.01em}
h2 .n{display:inline-block;min-width:30px;color:var(--muted);font-variant-numeric:tabular-nums}
h3{font-size:15px;margin:26px 0 6px}
p{margin:10px 0;color:var(--ink2);max-width:74ch}
.lede{font-size:17px;color:var(--ink)}
code,kbd{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.88em}
.eq{background:var(--surface);border:1px solid var(--border);border-radius:6px;
  padding:14px 16px;overflow-x:auto;font-family:ui-monospace,Menlo,monospace;
  font-size:13px;line-height:1.65;color:var(--ink);white-space:pre}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(168px,1fr));gap:12px;margin:26px 0}
.tile{background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:15px 16px}
.tile .v{font:650 27px/1.1 system-ui;font-variant-numeric:tabular-nums;letter-spacing:-.02em}
.tile .l{font-size:12px;color:var(--muted);margin-top:6px;line-height:1.45}
.card{background:var(--surface);border:1px solid var(--border);border-radius:10px;
  padding:18px 18px 12px;margin:18px 0}
.card h4{margin:0 0 2px;font-size:14px;font-weight:650}
.card .sub{font-size:12.5px;color:var(--muted);margin:0 0 14px}
.legend{display:flex;flex-wrap:wrap;gap:14px;margin:0 0 12px;font-size:12.5px;color:var(--ink2)}
.legend span{display:inline-flex;align-items:center;gap:6px}
.sw{width:11px;height:11px;border-radius:3px;display:inline-block}
svg{display:block;width:100%;height:auto;overflow:visible}
.gl{stroke:var(--grid);stroke-width:1}
.ax{stroke:var(--axis);stroke-width:1}
.tk{fill:var(--muted);font-size:11px;font-family:system-ui}
.vl{fill:var(--ink2);font-size:11px;font-variant-numeric:tabular-nums;font-family:system-ui}
.tog{background:none;border:1px solid var(--border);border-radius:5px;color:var(--ink2);
  font:12px system-ui;padding:4px 10px;cursor:pointer;margin-top:6px}
.tog:hover{background:var(--plane)}
table{border-collapse:collapse;width:100%;font-size:12.5px;margin-top:10px}
th,td{text-align:right;padding:5px 8px;border-bottom:1px solid var(--grid);
  font-variant-numeric:tabular-nums}
th:first-child,td:first-child{text-align:left;font-variant-numeric:normal}
th{color:var(--muted);font-weight:600;font-size:11px;text-transform:uppercase;letter-spacing:.05em}
.hidden{display:none}
.tip{position:fixed;pointer-events:none;background:var(--surface);color:var(--ink);
  border:1px solid var(--border);border-radius:6px;padding:7px 10px;font-size:12px;
  box-shadow:0 6px 22px rgba(0,0,0,.14);opacity:0;transition:opacity .1s;z-index:9;
  font-variant-numeric:tabular-nums}
.themetog{position:fixed;top:14px;right:14px;z-index:10}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}
@media(max-width:760px){.grid2{grid-template-columns:1fr}}
.pill{display:inline-block;font:600 10.5px/1 system-ui;letter-spacing:.06em;
  text-transform:uppercase;padding:4px 8px;border-radius:4px;border:1px solid var(--border)}
.pass{color:var(--good)}
.warnbox{border-left:3px solid var(--s2);background:var(--surface);padding:12px 16px;
  margin:16px 0;border-radius:0 6px 6px 0}
.warnbox b{color:var(--s2);font-size:10.5px;letter-spacing:.09em;text-transform:uppercase;
  display:block;margin-bottom:5px}
input[type=text]{background:var(--surface);border:1px solid var(--border);border-radius:6px;
  color:var(--ink);font:14px ui-monospace,Menlo,monospace;padding:8px 11px;width:100%;max-width:420px}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin:10px 0}
.chip{background:var(--surface);border:1px solid var(--border);border-radius:5px;
  padding:4px 9px;font:12px ui-monospace,Menlo,monospace;cursor:pointer;color:var(--ink2)}
.chip:hover{border-color:var(--s1);color:var(--ink)}
.mono{font-family:ui-monospace,Menlo,monospace;font-size:12.5px}
footer{margin-top:70px;padding-top:18px;border-top:1px solid var(--grid);
  font-size:12.5px;color:var(--muted)}
</style>
<body>
<button class="tog themetog" onclick="tt()">theme</button>
<div class="wrap">
<header>
  <div class="kicker">ERA V5 · Session 7 · Assignment problem 5</div>
  <h1>Reverse Kronecker: deleting the output head</h1>
  <p class="lede">“Kronecker is forward deterministic. How do I make a reverse of this? Then we can get rid of the final head as well, and have a vocab of 1M without any issues.”</p>
</header>

<p class="lede">The codec is not a hash. Each grid column carries at most one mark, so the code is a
lossless transcription of the token’s first <code>pos_dim</code> bytes and reading them back is exact.
The reverse therefore already exists — what has to be reversed is the <em>projection</em>.</p>

<div class="eq">s(t | h) = ⟨Uᵀh, κ(t)⟩ + b_t
         = α_L · Σ_p g[byte_p(t), p]  +  β_L · Σg  +  b_t        g = Uᵀh</div>

<p>A gather-and-sum over the token’s own bytes, mirroring the input path’s gather. No <code>d×V</code>
tensor is stored, read or optimised. Tied, one matrix serves both directions:
<strong>the reverse of Kronecker is weight tying performed in code space</strong> — which keeps the
property ordinary tying loses, because the tied tensor is 8,192×d rather than V×d.</p>

<div class="tiles" id="tiles"></div>

<h2><span class="n">01</span>The collision count Session 7 asked for</h2>
<p>Measured on a <b id="v5v"></b>-token India-first vocabulary built from real spell-checker
dictionaries. The risk §8 names is real, and it is overwhelmingly one language’s problem.</p>
<div class="card">
  <h4>Collision rate by script</h4>
  <p class="sub">Share of tokens sharing a code with another token. Latin is at zero in every configuration.</p>
  <div class="legend" id="lg1"></div>
  <div id="ch1"></div>
  <button class="tog" onclick="tv('t1')">table view</button>
  <div id="t1" class="hidden"></div>
</div>
<p><b>prefix+suffix costs nothing.</b> Identical <code>pos_dim</code>, identical <code>code_dim</code>,
identical parameter count — half the window taken from the front of the token and half from the back.
The tokens that collide are long inflected forms sharing a stem, so what distinguishes them sits at
the <em>end</em>, exactly where a prefix window is not looking.</p>

<h2><span class="n">02</span>Parameters stop depending on vocabulary</h2>
<div class="card">
  <h4>Token-facing parameters against vocabulary size</h4>
  <p class="sub">Measured by building both heads at each V. Log scale; both series are parameter counts, one axis.</p>
  <div class="legend" id="lg2"></div>
  <div id="ch2"></div>
  <button class="tog" onclick="tv('t2')">table view</button>
  <div id="t2" class="hidden"></div>
</div>
<div id="zs"></div>

<h2><span class="n">03</span>Parity, and what it costs</h2>
<div class="card">
  <h4>Held-out bits per byte</h4>
  <p class="sub">Every arm shares the backbone, the data order, the step count and a derived initialisation scale.</p>
  <div id="ch3"></div>
  <button class="tog" onclick="tv('t3')">table view</button>
  <div id="t3" class="hidden"></div>
</div>

<h2><span class="n">04</span>The falsifiable part</h2>
<p>Colliding tokens receive scores differing by a constant in <em>every</em> context, so the excess
cross-entropy has a closed form — a conditional mutual information, computed before training:</p>
<div class="eq">Δ_bias   = Σ_class P(class) · I(T ; C | class)
Δ_nobias = Δ_bias + Σ_class P(class) · [ log|class| − H(T|class) ]</div>
<p>The second line is exactly what the V-scalar bias vector buys back. Testing it needs collisions on
demand — and <code>pos_dim</code> is the wrong knob, because shrinking it also shrinks the projection.
<code>visible_bytes</code> narrows the window while the grid, the projection and the parameter count
stay fixed.</p>
<div class="card">
  <h4>Predicted floor against measured excess</h4>
  <p class="sub">Identical parameter count at every point. A measured excess below the predicted floor would falsify the derivation.</p>
  <div class="legend" id="lg4"></div>
  <div id="ch4"></div>
  <button class="tog" onclick="tv('t4')">table view</button>
  <div id="t4" class="hidden"></div>
</div>

<h2><span class="n">05</span>Is it spelling, or just a bottleneck?</h2>
<p>The shuffled-codec control keeps the sparsity, the density, the length statistics and the entire
collision structure, and permutes only which cell means which byte at which position.</p>
<div class="card"><div id="t5"></div></div>

<h2><span class="n">06</span>Where this breaks</h2>
<div class="warnbox"><b>Finding, not caveat</b>
The 256×32 grid looks like it could span 8,192 dimensions. It does not come close: UTF-8 gives the
Brahmic block about three distinct lead bytes and sixty continuation values, so the number of
<em>occupied</em> cells — the real ceiling on rank(A) — is in the hundreds. At d_model 96 that ceiling
is slack and the parity results above are untouched. At V5’s reference width of 8,096 it binds hard.</div>
<div class="card"><div id="t6"></div></div>
<div id="ortho"></div>

<h2><span class="n">07</span>The head is a byte decoder</h2>
<p>Read the argmax byte off each column of the output grid and pick the length maximising the
length-corrected score — no vocabulary is consulted at any point.</p>
<div class="card"><div id="t7"></div></div>
<div id="topk"></div>

<h2><span class="n">08</span>Try the codec</h2>
<p>Type any token in any script. The bytes are read, each marks one cell of the 256×<span id="pd">32</span>
grid at its value and its position, and the decoder reads them straight back out. Watch the byte count
per character change between scripts — that is the whole of §8 in one control.</p>
<div class="card">
  <input type="text" id="tokin" value="अंतर्राष्ट्रीयकरण" spellcheck="false">
  <div class="chips" id="chips"></div>
  <div id="scope"></div>
</div>

<h2><span class="n">09</span>Evidence</h2>
<p><code>python -m rk.verify submission_artifacts/</code> runs in a fresh process, takes a directory
path and nothing else, and re-derives each claim from the source vocabularies rather than reading the
claims back. <code>FAIL</code> is a permitted output.</p>
<div class="card"><div id="ev"></div></div>

<footer>
Proxy scale: d_model 96, 3 layers, ~1M training tokens. Parameter arithmetic and collision counts are
exact at any scale; loss comparisons are not, and must not be extrapolated past the width at which
rank(A) begins to bind. Chart palette validated with the data-viz validator in both modes; every chart
carries a table view.
</footer>
</div>
<div class="tip" id="tip"></div>
<script>
const D = __DATA__;
const $ = s => document.querySelector(s);
const C = ['--s1','--s2','--s3','--s4'];
const cv = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const fmt = n => n.toLocaleString('en-US');
const tip = $('#tip');
function tt(){ const r=document.documentElement;
  r.dataset.theme = r.dataset.theme==='dark'?'light':'dark'; draw(); }
function tv(id){ $('#'+id).classList.toggle('hidden'); }
function showTip(e,html){ tip.innerHTML=html; tip.style.opacity=1;
  tip.style.left=Math.min(e.clientX+14,innerWidth-230)+'px';
  tip.style.top=(e.clientY-10)+'px'; }
function hideTip(){ tip.style.opacity=0; }
function el(t,a,p){ const n=document.createElementNS('http://www.w3.org/2000/svg',t);
  for(const k in a) n.setAttribute(k,a[k]); if(p) p.appendChild(n); return n; }
function legend(host,items){ host.innerHTML = items.map((it,i)=>
  `<span><i class="sw" style="background:${cv(C[i%4])}"></i>${it}</span>`).join(''); }
function table(host,head,rows){ host.innerHTML='<table><thead><tr>'+
  head.map(h=>`<th>${h}</th>`).join('')+'</tr></thead><tbody>'+
  rows.map(r=>'<tr>'+r.map(c=>`<td>${c}</td>`).join('')+'</tr>').join('')+'</tbody></table>'; }

/* ---------------- grouped bars ---------------- */
function groupedBars(host, cats, series, opts){
  opts = opts||{};
  host.innerHTML='';
  const names=Object.keys(series), W=940, rowH=opts.rowH||30, padL=opts.padL||118,
        padR=60, padT=8, H=padT+cats.length*rowH+26;
  const svg=el('svg',{viewBox:`0 0 ${W} ${H}`,role:'img'},host);
  const max=opts.max||Math.max(...names.flatMap(n=>series[n]))*1.12||1;
  const x=v=>padL+(W-padL-padR)*v/max;
  for(let i=0;i<=4;i++){ const v=max*i/4;
    el('line',{x1:x(v),x2:x(v),y1:padT,y2:H-26,class:'gl'},svg);
    el('text',{x:x(v),y:H-10,class:'tk','text-anchor':'middle'},svg)
      .textContent=(opts.pct?v.toFixed(1)+'%':v.toFixed(1)); }
  el('line',{x1:padL,x2:padL,y1:padT,y2:H-26,class:'ax'},svg);
  const bh=Math.min(18,(rowH-6)/names.length);
  cats.forEach((c,ci)=>{
    const y0=padT+ci*rowH;
    el('text',{x:padL-10,y:y0+rowH/2+4,class:'vl','text-anchor':'end'},svg).textContent=c;
    names.forEach((n,si)=>{
      const v=series[n][ci], y=y0+3+si*(bh+2), w=Math.max(x(v)-padL,0);
      const r=el('rect',{x:padL,y:y,width:w,height:bh,fill:cv(C[si%4]),
        rx:Math.min(4,w/2),ry:4},svg);
      if(w>0.5){ el('rect',{x:padL,y:y,width:Math.min(4,w),height:bh,fill:cv(C[si%4])},svg); }
      r.addEventListener('mousemove',e=>showTip(e,
        `<b>${c}</b><br>${n}: ${v.toFixed(opts.dp==null?2:opts.dp)}${opts.pct?'%':''}`));
      r.addEventListener('mouseleave',hideTip);
      if(si===0&&v>0) el('text',{x:x(v)+6,y:y+bh-3,class:'vl'},svg)
        .textContent=v.toFixed(2)+(opts.pct?'%':'');
    });
  });
}

/* ---------------- line chart, optional log y ---------------- */
function lineChart(host, xs, series, opts){
  opts=opts||{}; host.innerHTML='';
  const W=940,H=300,padL=86,padR=54,padT=14,padB=40;
  const svg=el('svg',{viewBox:`0 0 ${W} ${H}`,role:'img'},host);
  const names=Object.keys(series);
  const all=names.flatMap(n=>series[n]).filter(v=>v!=null);
  const log=!!opts.log;
  let lo=opts.min!=null?opts.min:Math.min(...all), hi=Math.max(...all);
  if(log){ lo=Math.max(lo,1); }
  const pad=(hi-lo)*0.1||1; if(!log){ hi+=pad; lo-=pad; }
  const X=i=>padL+(W-padL-padR)*(xs.length<2?0.5:i/(xs.length-1));
  const Y=v=>{ if(log) return H-padB-(H-padT-padB)*(Math.log10(v)-Math.log10(lo))/(Math.log10(hi)-Math.log10(lo));
    return H-padB-(H-padT-padB)*(v-lo)/(hi-lo); };
  const ticks = log? [1e5,1e6,1e7,1e8].filter(t=>t>=lo/2&&t<=hi*2) :
    Array.from({length:5},(_,i)=>lo+(hi-lo)*i/4);
  ticks.forEach(t=>{ el('line',{x1:padL,x2:W-padR,y1:Y(t),y2:Y(t),class:'gl'},svg);
    el('text',{x:padL-9,y:Y(t)+4,class:'tk','text-anchor':'end'},svg)
      .textContent = log? fmt(t) : t.toFixed(opts.dp==null?3:opts.dp); });
  el('line',{x1:padL,x2:padL,y1:padT,y2:H-padB,class:'ax'},svg);
  el('line',{x1:padL,x2:W-padR,y1:H-padB,y2:H-padB,class:'ax'},svg);
  xs.forEach((xv,i)=>el('text',{x:X(i),y:H-padB+18,class:'tk','text-anchor':'middle'},svg)
    .textContent=xv);
  if(opts.xlabel) el('text',{x:(padL+W-padR)/2,y:H-6,class:'tk','text-anchor':'middle'},svg)
    .textContent=opts.xlabel;
  names.forEach((n,si)=>{
    const col=cv(C[si%4]);
    const pts=series[n].map((v,i)=>v==null?null:[X(i),Y(Math.max(v,log?1:v))]).filter(Boolean);
    el('path',{d:pts.map((p,i)=>(i?'L':'M')+p[0]+' '+p[1]).join(' '),fill:'none',
      stroke:col,'stroke-width':2,'stroke-linejoin':'round','stroke-linecap':'round'},svg);
    pts.forEach((p,i)=>{
      el('circle',{cx:p[0],cy:p[1],r:6,fill:cv('--surface')},svg);
      const c=el('circle',{cx:p[0],cy:p[1],r:4,fill:col},svg);
      const raw=series[n][i];
      c.addEventListener('mousemove',e=>showTip(e,
        `<b>${xs[i]}</b><br>${n}: ${log?fmt(raw):raw.toFixed(4)}`));
      c.addEventListener('mouseleave',hideTip);
    });
    const last=pts[pts.length-1];
    el('text',{x:last[0]+9,y:last[1]+4,class:'vl'},svg)
      .textContent = log? fmt(series[n][series[n].length-1]) :
                     series[n][series[n].length-1].toFixed(3);
  });
}

/* ---------------- the codec microscope ---------------- */
function scope(){
  const txt=$('#tokin').value;
  const P=32, bytes=Array.from(new TextEncoder().encode(txt));
  const used=bytes.slice(0,P);
  const host=$('#scope'); host.innerHTML='';
  const W=940, cell=Math.floor((W-150)/P), H=210;
  const svg=el('svg',{viewBox:`0 0 ${W} ${H+66}`},host);
  el('text',{x:0,y:14,class:'vl'},svg).textContent=
    `${bytes.length} UTF-8 bytes · ${Array.from(txt).length} characters · ` +
    `${(bytes.length/Math.max(Array.from(txt).length,1)).toFixed(1)} bytes per character` +
    (bytes.length>P? `  ·  ${bytes.length-P} bytes dropped` : '  ·  fits the window');
  // grid: 32 columns, byte value on a compressed vertical axis
  const y0=28, gh=150;
  for(let p=0;p<P;p++){
    const x=150+p*cell;
    el('rect',{x:x,y:y0,width:cell-2,height:gh,fill:'none',stroke:cv('--grid'),
      'stroke-width':1},svg);
  }
  el('text',{x:142,y:y0+10,class:'tk','text-anchor':'end'},svg).textContent='255';
  el('text',{x:142,y:y0+gh,class:'tk','text-anchor':'end'},svg).textContent='0';
  el('text',{x:142,y:y0+gh/2,class:'tk','text-anchor':'end'},svg).textContent='byte value';
  used.forEach((b,p)=>{
    const x=150+p*cell, y=y0+gh-(b/255)*gh;
    const r=el('rect',{x:x,y:Math.max(y-3,y0),width:cell-2,height:6,
      fill:cv(p<bytes.length?'--s1':'--s3'),rx:2},svg);
    r.addEventListener('mousemove',e=>showTip(e,
      `position ${p}<br>byte value ${b} (0x${b.toString(16)})`));
    r.addEventListener('mouseleave',hideTip);
  });
  if(bytes.length>P){
    el('rect',{x:150+P*cell,y:y0,width:8,height:gh,fill:cv('--s2'),rx:2},svg);
    el('text',{x:150+P*cell+14,y:y0+gh/2,class:'vl',fill:cv('--s2')},svg)
      .textContent='dropped';
  }
  el('text',{x:150,y:y0+gh+22,class:'tk'},svg).textContent='position 0';
  el('text',{x:150+(P-1)*cell,y:y0+gh+22,class:'tk','text-anchor':'end'},svg)
    .textContent='31';
  const dec=new TextDecoder('utf-8',{fatal:false}).decode(new Uint8Array(used));
  const exact = bytes.length<=P;
  el('text',{x:0,y:y0+gh+46,class:'vl'},svg).textContent=
    `decode(encode(t)) = "${dec}"   ${exact?'— exact round trip':'— truncated: this token can collide'}`;
  el('text',{x:0,y:y0+gh+62,class:'tk'},svg).textContent=
    `marks: ${used.length} of ${P*256} cells · code is fixed, never trained · ` +
    `projection is the only learned tensor`;
}

/* ---------------- render ---------------- */
function draw(){
  // tiles
  const a=D.arithmetic['v5_reference_131072x8096']||{}, b=D.arithmetic['vocab_1M_x8096']||{};
  const dn=(a.dense_untied||{}), rk=(a.reverse_kron_tied||{});
  const dn1=(b.dense_untied||{}), rk1=(b.reverse_kron_tied||{});
  const t=[];
  if(dn.total_params) t.push([fmt(dn.total_params), 'dense untied, token-facing parameters at V5’s reference shape']);
  if(rk.total_params) t.push([fmt(rk.total_params), `reverse Kronecker, tied — <b>${rk.x_smaller}× smaller</b>`]);
  if(dn1.train_state_gb) t.push([dn1.train_state_gb+' GB', 'dense AdamW state at a 1M vocabulary']);
  if(rk1.train_state_gb) t.push([rk1.train_state_gb+' GB', 'reverse Kronecker AdamW state at a 1M vocabulary']);
  const m=(D.collision_series['prefix, 32B']||[])[0];
  if(m!=null) t.push([m.toFixed(2)+'%', 'Malayalam collision rate at pos_dim 32 — Latin is 0%']);
  if(D.topk&&D.topk.exact_match_rate!=null)
    t.push([(D.topk.exact_match_rate*100).toFixed(0)+'%','exact top-k agreement with brute force, checked on every query']);
  $('#tiles').innerHTML=t.map(x=>`<div class="tile"><div class="v">${x[0]}</div><div class="l">${x[1]}</div></div>`).join('');
  $('#v5v').textContent=fmt(D.v5_V);

  // 1 collisions
  if(D.collision_scripts.length){
    const names=Object.keys(D.collision_series);
    legend($('#lg1'),names);
    groupedBars($('#ch1'),D.collision_scripts,D.collision_series,{pct:true,rowH:34});
    table($('#t1'),['script',...names],
      D.collision_scripts.map((s,i)=>[s,...names.map(n=>D.collision_series[n][i].toFixed(3)+'%')]));
  }
  // 2 scaling
  if(D.scaling.length){
    const xs=D.scaling.map(r=>fmt(r.V));
    const ser={'dense, untied':D.scaling.map(r=>r.dense.token_facing_params),
               'reverse Kronecker, tied':D.scaling.map(r=>r.reverse_kron.token_facing_params)};
    legend($('#lg2'),Object.keys(ser));
    lineChart($('#ch2'),xs,ser,{log:true,xlabel:'vocabulary size'});
    table($('#t2'),['V','dense params','reverse Kronecker params','ratio'],
      D.scaling.map(r=>[fmt(r.V),fmt(r.dense.token_facing_params),
        fmt(r.reverse_kron.token_facing_params),r.param_ratio_dense_over_rk+'×']));
  }
  // zero shot
  if(D.zeroshot&&D.zeroshot.swapped_vocab){
    const z=D.zeroshot;
    $('#zs').innerHTML=`<div class="warnbox" style="border-left-color:var(--s1)">
      <b style="color:var(--s1)">the capability with no dense analogue</b>
      Trained on <b>${fmt(z.trained_vocab)}</b> tokens, evaluated on <b>${fmt(z.swapped_vocab)}</b>
      containing <b>${fmt(z.unseen_token_types)}</b> token types never seen, with
      <b>${z.parameters_changed} parameters changed</b> — ${z.bpb_original_vocab.toFixed(3)} →
      ${z.bpb_swapped_vocab_zero_shot.toFixed(3)} bits/byte. A dense head cannot be evaluated this way
      at all: the new tokens have no rows, so the comparison is not “worse”, it is undefined.</div>`;
  }
  // 3 parity
  if(D.parity.length){
    const cats=D.parity.map(p=>p.name);
    groupedBars($('#ch3'),cats,{'bits per byte':D.parity.map(p=>p.bpb)},
      {rowH:28,min:0,dp:3});
    table($('#t3'),['arm','token-facing params','bits/byte','seeds','what it is'],
      D.parity.map(p=>[p.name,fmt(p.params),p.bpb.toFixed(4),p.seeds,p.note]));
  }
  // 4 floor
  if(D.floor.length){
    const xs=D.floor.map(r=>r.visible_bytes+'B');
    const ser={'predicted floor':D.floor.map(r=>r.predicted_floor_nats)};
    if(D.floor[0].measured_excess_nats!=null)
      ser['measured excess']=D.floor.map(r=>r.measured_excess_nats);
    legend($('#lg4'),Object.keys(ser));
    lineChart($('#ch4'),xs,ser,{xlabel:'bytes the codec may read (parameter count fixed)'});
    table($('#t4'),['visible bytes','collision rate','colliding mass','rank(A)',
      'predicted floor (nats)','measured excess (nats)'],
      D.floor.map(r=>[r.visible_bytes,(r.collision_rate*100).toFixed(2)+'%',
        (r.colliding_mass*100).toFixed(2)+'%',r.rank_A,
        r.predicted_floor_nats.toFixed(4),
        r.measured_excess_nats!=null?r.measured_excess_nats.toFixed(4):'—']));
  }
  // 5 controls
  if(D.controls.length)
    table($('#t5'),['arm','bits/byte','what it isolates'],
      D.controls.map(r=>[r.name,r.val_bpb.toFixed(4),r.note]));
  // 6 rank
  const rk_=Object.entries(D.rank||{});
  if(rk_.length)
    table($('#t6'),['config','d_model','occupied cells','rank(A)','reverse-head logit rank','dense-head logit rank','binding?'],
      rk_.map(([k,r])=>[k,fmt(r.d_model),r.occupied_cells,r.rank_A,r.reverse_head_logit_rank,
        fmt(r.dense_head_logit_rank),
        r.reverse_head_logit_rank<r.dense_head_logit_rank?'<b>yes</b>':'no']));
  if(D.ortho&&D.ortho.output_matrix){
    const o=D.ortho.output_matrix;
    $('#ortho').innerHTML=`<p>Fitting a <b>trained</b> dense output matrix into the orthographic
      subspace by least squares: residual <b>${o.residual_fraction_unweighted.toFixed(3)}</b>
      (${((1-o.residual_fraction_unweighted**2)*100).toFixed(1)}% of the variance explained),
      against <b>${o.random_basis_control.toFixed(3)}</b> for a random subspace of identical
      dimension (${((1-o.random_basis_control**2)*100).toFixed(1)}%). Spelling carries real
      information about a learned output geometry — several times more than chance, and not most of it.</p>`;
  }
  // 7 spelling
  if(D.spell.length)
    table($('#t7'),['target','argmax over vocabulary','spelled with no vocabulary'],
      D.spell.map(r=>[`<span class="mono">${esc(r.target)}</span>`,
        `<span class="mono">${esc(r.argmax_over_vocab)}</span>`,
        `<span class="mono">${esc(r.spelled_with_no_vocabulary)}</span>`]));
  if(D.topk&&D.topk.queries)
    $('#topk').innerHTML=`<p>Because the score factorises over byte positions, a prefix trie admits an
      <b>exact</b> branch-and-bound for top-k: descend best-first, prune any node whose bound falls
      below the k-th best so far. Agreement with a full argsort on
      <b>${(D.topk.exact_match_rate*100).toFixed(0)}% of ${D.topk.queries} queries</b>, checked on
      every query rather than a sample.</p>`;
  // 9 evidence
  const ev=D.evidence;
  if(ev.checks.length){
    $('#ev').innerHTML=`<p style="margin-top:0"><span class="pill pass">${ev.n_pass}/${ev.n_checks} pass</span></p>`+
      '<table><thead><tr><th>check</th><th>requirement</th><th>result</th></tr></thead><tbody>'+
      ev.checks.map(c=>`<tr><td><span class="mono">${c.id}</span></td>
        <td style="text-align:left;color:var(--muted)">${c.requirement}</td>
        <td><span class="pill ${c.result==='PASS'?'pass':''}">${c.result}</span></td></tr>`).join('')+
      '</tbody></table>';
  }
  scope();
}
function esc(s){ return (s==null?'':String(s)).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c])); }
$('#tokin').addEventListener('input',scope);
$('#chips').innerHTML=['अंतर्राष्ट्रीयकरण','अंतर्राष्ट्रीयता','കേരളത്തിലെ','తెలుగుభాష',' training',' trainer','भारत','9']
  .map(w=>`<span class="chip" onclick="document.querySelector('#tokin').value=${JSON.stringify(w)};scope()">${w}</span>`).join('');
draw();
</script>
</body></html>"""


def main():
    os.makedirs("webapp", exist_ok=True)
    data = collect()
    html = HTML.replace("__DATA__", json.dumps(data, ensure_ascii=False))
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(html)
    print(f"wrote {OUT} ({len(html)//1024} KB, data inlined)")


if __name__ == "__main__":
    main()
