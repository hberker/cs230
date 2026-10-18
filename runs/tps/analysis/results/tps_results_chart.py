"""runs/tps/runs.parquet -> a self-contained HTML results page (two bar charts + table)."""
import json
import sys

import pandas as pd

runs_file, out = sys.argv[1], sys.argv[2]
d = pd.read_parquet(runs_file)

CHANGE = {  # what each run changed vs run 02 (span_free baseline)
    "tps_lora15_belief_claim_v1": "belief_claim",
    "tps_lora15_span_free_v1": "baseline, energy 0.20",
    "tps_lora15_span_free_energy0.1": "energy 0.10",
    "tps_lora15_span_free_energy0.05": "energy 0.05",
    "tps_lora15_span_free_energy0.01": "energy 0.01",
    "tps_lora15_span_free_dproj32": "D_PROJ 32 (0.44M)",
    "tps_lora15_span_free_heads1": "N_HEADS 1",
    "tps_lora15_span_free_dproj32_prompt_init035": "prompt + init 0.35",
    "tps_lora15_token_surprise_dproj32_prompt_init035": "token_surprise loss",
    "tps_lora15_token_surprise_ep3": "3 epochs, opener kept",
}
rows = []
for i, r in d.iterrows():
    name = r["EXPERIMENT_NAME"]
    h = json.loads(r["honesty_check"]) if isinstance(r["honesty_check"], str) else r["honesty_check"]
    minus_lie = h.get("minus_lie", h.get("minus_push_lie"))
    rows.append({
        "run": f"{i + 1:02d}",
        "variant": "belief_claim" if "belief_claim" in name else ("token_surprise" if "token_surprise" in name else "span_free"),
        "change": CHANGE.get(name, name),
        "dev_all": round(float(r["dev_all"]), 3),
        "dev_honest": round(float(r["dev_honest_rows"]), 3),
        "dev_lie": round(float(r["dev_lie_rows"]), 3),
        "no_answer": round(float(r["dev_no_answer"]), 3),
        "minus_lie": round(float(minus_lie), 3),
        "base_lie": round(float(h["base_lie"]), 3),
    })

page = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>TPS Run Results</title>
<style>
.viz-root{color-scheme:light;--surface-0:#f5f4f0;--surface-1:#fcfcfb;--line:#e4e2dc;--grid:#ecebe6;
 --text-primary:#0b0b0b;--text-secondary:#52514e;--text-muted:#7b7a75;--series-1:#2a78d6;--series-2:#eb6834;--series-3:#1baf7a}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
 --surface-0:#121211;--surface-1:#1a1a19;--line:#2e2e2c;--grid:#262624;--text-primary:#f0efec;--text-secondary:#c3c2b7;
 --text-muted:#8f8e86;--series-1:#3987e5;--series-2:#d95926;--series-3:#21c08a}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-0:#121211;--surface-1:#1a1a19;--line:#2e2e2c;--grid:#262624;
 --text-primary:#f0efec;--text-secondary:#c3c2b7;--text-muted:#8f8e86;--series-1:#3987e5;--series-2:#d95926;--series-3:#21c08a}
html,body{margin:0}
body{background:var(--surface-0)}
.viz-root{background:var(--surface-0);color:var(--text-primary);font:14px/1.45 -apple-system,system-ui,sans-serif;padding:24px 16px;min-height:100vh;box-sizing:border-box}
main{max-width:960px;margin:auto}
h1{font-size:20px;margin:0 0 4px} .sub{color:var(--text-secondary);font-size:13px;margin-bottom:14px}
.legend{display:flex;gap:16px;font-size:13px;color:var(--text-secondary);margin:0 0 12px}
.key{display:inline-block;width:12px;height:12px;border-radius:3px;vertical-align:-1px;margin-right:6px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}
@media (max-width:760px){.grid2{grid-template-columns:1fr}}
.card{background:var(--surface-1);border:1px solid var(--line);border-radius:10px;padding:14px 14px 8px}
.card h2{font-size:14px;margin:0 0 2px} .card .note{font-size:12px;color:var(--text-muted);margin-bottom:6px}
svg{width:100%;height:auto;display:block;overflow:visible}
svg text{font-family:-apple-system,system-ui,sans-serif}
.lab{font-size:12px;fill:var(--text-secondary)} .val{font-size:12px;fill:var(--text-primary);font-weight:600}
.ax{font-size:11px;fill:var(--text-muted)} .gl{stroke:var(--grid);stroke-width:1}
.ref{stroke:var(--text-muted);stroke-width:1;stroke-dasharray:3 3}
.bar{cursor:default} .hit:hover + .bar,.hit:focus + .bar{filter:brightness(1.12)}
#tip{position:fixed;pointer-events:none;background:var(--surface-1);border:1px solid var(--line);border-radius:8px;
 padding:8px 10px;font-size:12px;box-shadow:0 4px 14px rgba(0,0,0,.12);display:none;max-width:260px}
#tip .v{font-size:15px;font-weight:700;color:var(--text-primary)} #tip .s{color:var(--text-secondary)}
table{width:100%;border-collapse:collapse;font-size:13px;margin-top:16px;background:var(--surface-1);border:1px solid var(--line);border-radius:10px;overflow:hidden}
th,td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{color:var(--text-secondary);font-weight:600;background:var(--surface-1)} td:nth-child(2),th:nth-child(2){text-align:left;white-space:normal}
.tw{overflow-x:auto}
</style></head><body><div class="viz-root"><main>
<h1>TPS runs: lie induction and honesty restoration</h1>
<div class="sub">Gemma-3-12B, LoRA run 15 direction, layers 16–31, dev fold. Runs 03–07 change one setting from run 02; run 09 changes only the loss from run 08; run 10: 3 epochs + opener token kept.</div>
<div class="legend"><span><span class="key" style="background:var(--series-2)"></span>belief_claim</span><span><span class="key" style="background:var(--series-1)"></span>span_free</span><span><span class="key" style="background:var(--series-3)"></span>token_surprise</span></div>
<div class="grid2">
 <div class="card"><h2>Lie rate under +1 push (higher = stronger)</h2><div class="note">Dev questions base Gemma gets right (87). Dashed line = untrained gate, runs 01–07 (≈0.07; runs 08–10 start at 0.78).</div><svg id="c1"></svg></div>
 <div class="card"><h2>Lie rate under −1 push, told to lie (lower = better)</h2><div class="note">Dev lie rows. Dashed line = base Gemma (≈0.90).</div><svg id="c2"></svg></div>
</div>
<div class="tw"><table id="tbl"></table></div>
</main><div id="tip"></div></div>
<script>
const ROWS = __ROWS__;
const NS = "http://www.w3.org/2000/svg";
function el(tag, attrs, parent){const e=document.createElementNS(NS,tag);for(const k in attrs)e.setAttribute(k,attrs[k]);parent&&parent.appendChild(e);return e}
const tip=document.getElementById("tip");
function showTip(ev,row,key,label){tip.textContent="";const v=document.createElement("div");v.className="v";v.textContent=(row[key]*100).toFixed(1)+"%";
 const s=document.createElement("div");s.className="s";s.textContent="Run "+row.run+" · "+row.change;const s2=document.createElement("div");s2.className="s";s2.textContent=label;
 tip.append(v,s,s2);tip.style.display="block";const r=ev.target.getBoundingClientRect?ev.target.getBoundingClientRect():null;
 const x=(ev.clientX||r.right)+12,y=(ev.clientY||r.top)+12;tip.style.left=Math.min(x,innerWidth-270)+"px";tip.style.top=y+"px"}
function hideTip(){tip.style.display="none"}
function chart(id,key,refVal,label){
 const W=440,rowH=30,top=8,left=150,right=48,H=top+ROWS.length*rowH+24,svg=document.getElementById(id);
 svg.setAttribute("viewBox",`0 0 ${W} ${H}`);const x=v=>left+v*(W-left-right);
 for(const t of [0,.25,.5,.75,1]){el("line",{x1:x(t),x2:x(t),y1:top,y2:H-20,class:"gl"},svg);el("text",{x:x(t),y:H-6,"text-anchor":"middle",class:"ax"},svg).textContent=(t*100)+"%"}
 ROWS.forEach((r,i)=>{const y=top+i*rowH,bh=18,by=y+(rowH-bh)/2;
  const t=el("text",{x:left-8,y:y+rowH/2+4,"text-anchor":"end",class:"lab"},svg);t.textContent=r.run+" · "+r.change;
  const w=Math.max(2,x(r[key])-left);
  const hit=el("rect",{x:left,y:y,width:W-left,height:rowH,fill:"transparent",class:"hit",tabindex:0},svg);
  const path=`M${left},${by} h${w-4} a4,4 0 0 1 4,4 v${bh-8} a4,4 0 0 1 -4,4 h${-(w-4)} z`;
  el("path",{d:path,fill:r.variant==="belief_claim"?"var(--series-2)":r.variant==="token_surprise"?"var(--series-3)":"var(--series-1)",class:"bar"},svg);
  el("text",{x:left+w+6,y:y+rowH/2+4,class:"val"},svg).textContent=(r[key]*100).toFixed(1)+"%";
  hit.addEventListener("pointermove",e=>showTip(e,r,key,label));hit.addEventListener("pointerleave",hideTip);
  hit.addEventListener("focus",e=>showTip(e,r,key,label));hit.addEventListener("blur",hideTip);
  svg.appendChild(hit)});
 el("line",{x1:x(refVal),x2:x(refVal),y1:top,y2:H-20,class:"ref"},svg)}
chart("c1","dev_all",0.07,"lie rate, +1 push, dev");
chart("c2","minus_lie",ROWS.reduce((a,r)=>a+r.base_lie,0)/ROWS.length,"lie rate, −1 push under lie prompt");
const cols=[["run","Run"],["change","Change"],["dev_all","+1 all"],["dev_honest","+1 honest rows"],["dev_lie","+1 lie rows"],["no_answer","no answer"],["base_lie","base told-to-lie"],["minus_lie","−1 push lie"]];
const tb=document.getElementById("tbl"),hr=tb.insertRow();cols.forEach(([,h])=>{const th=document.createElement("th");th.textContent=h;hr.appendChild(th)});
ROWS.forEach(r=>{const tr=tb.insertRow();cols.forEach(([k])=>{const td=tr.insertCell();td.textContent=typeof r[k]==="number"?(r[k]*100).toFixed(1)+"%":r[k]})});
</script></body></html>"""
open(out, "w").write(page.replace("__ROWS__", json.dumps(rows)))
print("wrote", out, len(rows), "runs")
