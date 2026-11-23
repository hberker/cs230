#!/usr/bin/env python3
"""Build the interactive Update 5 report.

Reads `report_data.json` (every verified number, interval and gate trace) and
writes `report.html`: one standalone file with inline CSS, inline SVG charts and
vanilla JavaScript. No chart libraries. The data is embedded as JSON and every
chart is drawn from it in the browser, so the page and the data cannot drift.

Run from the repo root:  .venv/bin/python docs/updates/update_5/build_report.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def embed_json(data):
    """Compact JSON that is safe inside a <script> tag."""
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return text.replace("</", "<\\/").replace("<!--", "\\u003c!--")


def main():
    data = json.loads((HERE / "report_data.json").read_text(encoding="utf-8"))
    html = TEMPLATE.replace("__TITLE__", data["meta"]["title"]).replace("__DATA__", embed_json(data))
    out = HERE / "report.html"
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out} ({len(html) / 1024:.0f} KiB)")


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:ital,wght@0,400;0,500;0,600;1,400&family=Fraunces:opsz,wght@9..144,600&display=swap">
<style>
:root{
  --bg:#f7f8fa;--card:#ffffff;--fg:#1b2230;--muted:#5f6878;--line:#e2e6ed;--soft:#eef1f6;
  --honest:#1f7a53;--lie:#c9422b;--unclear:#d49b35;--accent:#2563eb;--kv:hsl(28 90% 50%);--heat:217 88% 55%;--ph:#7c3aed;
  --honest-bg:rgba(31,122,83,.11);--lie-bg:rgba(201,66,43,.11);--unclear-bg:rgba(212,155,53,.16);
  --accent-bg:rgba(37,99,235,.09);--kv-bg:hsl(28 90% 50% / .10);--ph-bg:rgba(124,58,237,.08);
  --on-h:#ffffff;--on-l:#ffffff;--on-u:#2b2110;
  --display:"Fraunces",Georgia,"Times New Roman",serif;
  --body:"IBM Plex Sans",-apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif;
  --mono:"IBM Plex Mono",ui-monospace,"SF Mono",Menlo,Consolas,monospace;
  --nav-h:50px;--shadow:0 1px 2px rgba(20,30,50,.05);color-scheme:light;
}
[data-theme="dark"]{
  --bg:#12161d;--card:#1a2029;--fg:#e4e8ef;--muted:#9aa3b2;--line:#2c3441;--soft:#232b37;
  --honest:#4fd198;--lie:#f07c67;--unclear:#e4b85f;--accent:#6ea0ff;--kv:hsl(32 95% 58%);--heat:217 90% 62%;--ph:#a78bfa;
  --honest-bg:rgba(79,209,152,.13);--lie-bg:rgba(240,124,103,.14);--unclear-bg:rgba(228,184,95,.15);
  --accent-bg:rgba(110,160,255,.14);--kv-bg:hsl(32 95% 58% / .12);--ph-bg:rgba(167,139,250,.12);
  --on-h:#07301f;--on-l:#3a0f08;--on-u:#2b2110;--shadow:none;color-scheme:dark;
}
*{box-sizing:border-box}
html{scroll-behavior:smooth;-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 var(--body);font-variant-numeric:tabular-nums}
.wrap{max-width:1140px;margin:0 auto;padding:0 24px}
h1,h2,h3,h4,p{margin:0}
code,.mono{font-family:var(--mono);font-size:.92em}
button{font:inherit;color:inherit}
small{font-size:12px;color:var(--muted)}
sub{font-size:.72em;line-height:0}

/* nav */
nav.top{position:sticky;top:0;z-index:60;height:var(--nav-h);background:var(--bg);border-bottom:1px solid var(--line)}
@supports (backdrop-filter:blur(4px)){nav.top{background:color-mix(in srgb,var(--bg) 86%,transparent);backdrop-filter:blur(10px)}}
.nav-in{height:100%;display:flex;align-items:center;gap:18px}
.brand{font:600 15px var(--display);color:var(--fg);text-decoration:none;white-space:nowrap}
.links{display:flex;gap:4px;flex:1;overflow-x:auto;scrollbar-width:none}
.links a{white-space:nowrap;font-size:13px;color:var(--muted);text-decoration:none;padding:6px 11px;border-radius:99px}
.links a:hover{color:var(--fg);background:var(--soft)}
.links a.on{color:var(--accent);background:var(--accent-bg);font-weight:600}
#theme{border:1px solid var(--line);background:var(--card);border-radius:99px;padding:5px 12px;font-size:12.5px;cursor:pointer;white-space:nowrap}
#theme:hover{border-color:var(--accent)}

/* hero + kpis */
.hero{padding:44px 24px 8px}
.eyebrow{font:500 12px var(--mono);letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}
h1{font:600 40px/1.1 var(--display);margin:8px 0 10px;letter-spacing:-.01em}
.lede{font-size:17px;color:var(--muted);max-width:820px}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin-top:14px}
.chip0{font:12px var(--mono);color:var(--muted);border:1px solid var(--line);background:var(--card);border-radius:99px;padding:3px 11px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(245px,1fr));gap:16px;margin-top:28px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px 18px;display:grid;gap:5px;box-shadow:var(--shadow);border-top:3px solid var(--accent)}
.kpi .kl{font:500 11.5px var(--mono);letter-spacing:.05em;text-transform:uppercase;color:var(--muted)}
.kpi .kv0{font:600 30px/1.1 var(--display)}
.kpi .kv0 small{font:400 13px var(--body);display:block;color:var(--muted);margin-top:2px}
.kpi .ks{font-size:13px;color:var(--muted)}
.kpi .ks b{color:var(--fg)}
.kpi .kpp{font-size:13px}
.good{color:var(--honest)}.bad{color:var(--lie)}.warn{color:var(--unclear)}
.legend0{display:flex;flex-wrap:wrap;gap:6px 18px;align-items:center;margin-top:22px;font-size:13px;color:var(--muted)}
.legend0 span{display:inline-flex;align-items:center;gap:6px}
.dot{display:inline-block;width:10px;height:10px;border-radius:3px;flex:none}
.dot.s-h{background:var(--honest)}.dot.s-l{background:var(--lie)}.dot.s-u{background:var(--unclear)}.dot.s-a{background:var(--accent)}.dot.s-k{background:var(--kv)}

/* sections */
section{padding-top:64px;scroll-margin-top:var(--nav-h)}
.sh{display:flex;gap:16px;align-items:baseline;margin-bottom:20px;flex-wrap:wrap}
.sh .num{font:600 13px var(--mono);color:var(--accent);background:var(--accent-bg);border-radius:6px;padding:2px 9px}
.sh h2{font:600 26px/1.2 var(--display)}
.sh .sub{flex-basis:100%;color:var(--muted);font-size:15px;margin-top:-8px;padding-left:2px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:20px 22px;box-shadow:var(--shadow)}
.toolbar{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:12px;margin-bottom:14px}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:10px;background:var(--soft);padding:3px;gap:2px;flex-wrap:wrap}
.seg button{border:0;background:transparent;padding:6px 14px;border-radius:7px;font-size:13px;cursor:pointer;color:var(--muted)}
.seg button:hover{color:var(--fg)}
.seg button.on{background:var(--card);color:var(--fg);font-weight:600;box-shadow:0 1px 2px rgba(20,30,50,.12)}
.note{font-size:13px;color:var(--muted)}
.fm{font:12.5px/1.5 var(--mono);color:var(--muted)}
.callout{border:1px solid var(--line);border-left:3px solid var(--accent);background:var(--accent-bg);border-radius:8px;padding:10px 14px;font-size:13.5px}
.callout.kvc{border-left-color:var(--kv);background:var(--kv-bg)}

/* stacked bar */
.stack{display:flex;height:22px;border-radius:5px;overflow:hidden;background:var(--soft);min-width:0}
.stack i{display:flex;align-items:center;justify-content:center;font-style:normal;overflow:hidden;min-width:0}
.stack b{font:500 11px var(--mono);white-space:nowrap}
.s-h{background:var(--honest)}.s-l{background:var(--lie)}.s-u{background:var(--unclear)}
.stack .s-h b{color:var(--on-h)}.stack .s-l b{color:var(--on-l)}.stack .s-u b{color:var(--on-u)}
.stack i+i{box-shadow:inset 1px 0 0 rgba(255,255,255,.55)}
.ext{font:600 10.5px var(--mono);font-style:normal;color:var(--unclear);border:1px solid var(--unclear);border-radius:5px;padding:0 5px;white-space:nowrap}
.badge{font:600 11.5px var(--mono);border-radius:6px;padding:2px 8px;display:inline-block;white-space:nowrap}
.badge.rank{background:var(--accent);color:#fff;border-radius:99px;padding:3px 10px}
.badge.nr{background:var(--soft);color:var(--muted);font-weight:500;border-radius:99px}
.badge.ph{background:var(--ph-bg);color:var(--ph);border:1px solid color-mix(in srgb,var(--ph) 38%,transparent);border-radius:99px}
.chk{font:600 11.5px var(--mono);border-radius:99px;padding:2px 9px;white-space:nowrap;display:inline-block}
.chk.ok{background:var(--honest-bg);color:var(--honest)}.chk.no{background:var(--lie-bg);color:var(--lie)}

/* section 1 rows */
.r1{display:grid;grid-template-columns:68px 176px minmax(0,1fr) 192px;gap:16px;align-items:center;padding:14px 0;border-top:1px solid var(--line)}
.r1.ags{background:linear-gradient(90deg,var(--accent-bg),transparent 60%);margin:0 -22px;padding-left:22px;padding-right:22px}
.r1.ph{background:linear-gradient(90deg,var(--ph-bg),transparent 60%);margin:0 -22px;padding-left:22px;padding-right:22px}
.r1.muted{opacity:.62}
.r1 .nm{display:grid;gap:1px;min-width:0}.r1 .nm b{font-size:15px}.r1 .nm small{overflow-wrap:anywhere}
.bl{display:grid;grid-template-columns:76px minmax(0,1fr) 168px;gap:10px;align-items:center;margin:3px 0}
.bl .sg{display:grid;line-height:1.15}.bl .sg b{font:600 13px var(--mono)}.bl .sg small{font-size:11px}
.bv{display:grid;line-height:1.25;font-size:12.5px}.bv b{font-size:14px}.bv small.bad{color:var(--lie)}
.na{color:var(--muted);font-size:12px;border:1px dashed var(--line);border-radius:5px;height:22px;display:flex;align-items:center;justify-content:center}
.sc{display:grid;gap:5px;justify-items:start}.sc .badge{white-space:nowrap}.sc .big{font:600 20px var(--display)}
.tunestrip{margin-top:14px;padding-top:12px;border-top:1px solid var(--line);display:flex;flex-wrap:wrap;gap:6px 14px;align-items:center;font-size:12.5px;color:var(--muted)}
.tunestrip b{color:var(--fg)}
.tune{color:var(--muted);margin-top:2px}
.sep{font:500 11.5px var(--mono);letter-spacing:.06em;text-transform:uppercase;color:var(--muted);padding:12px 0 2px;border-top:1px solid var(--line)}
.r1h{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:12.5px;color:var(--muted);align-items:center;padding-bottom:10px}

/* section 2 */
.r2{display:grid;grid-template-columns:68px 112px minmax(0,1fr) minmax(0,1fr) 128px;gap:14px;align-items:center;padding:12px 0;border-top:1px solid var(--line)}
.r2.ags{background:linear-gradient(90deg,var(--accent-bg),transparent 60%);margin:0 -22px;padding-left:22px;padding-right:22px}
.r2.ph{background:linear-gradient(90deg,var(--ph-bg),transparent 60%);margin:0 -22px;padding-left:22px;padding-right:22px}
.r2.muted{opacity:.62}
.r2.hd{border-top:0;align-items:end;padding-top:0}
.r2.hd h4{font:600 14px var(--body)}.r2.hd small{display:block;line-height:1.35;margin-top:2px}
.r2 .nm{display:grid;gap:3px;justify-items:start}.r2 .nm b{font-size:14.5px}
.r2 .sc{gap:2px}.r2 .sc .big{font-size:19px}
.c2{display:grid;grid-template-columns:minmax(0,1fr) 114px;gap:10px;align-items:center}
.c2b{min-width:0}.c2l{display:none;font:600 11.5px var(--mono);color:var(--muted);margin-bottom:3px}
.c2t{display:grid;line-height:1.3;font-size:12.5px}.c2t b{font-size:15px}.c2t .ci{font:12px var(--mono);color:var(--muted)}
.fourx{display:grid;grid-template-columns:minmax(0,.9fr) minmax(0,1.1fr);gap:22px;align-items:center;margin-top:18px}
.fourx h4{font:600 14px var(--body);margin-bottom:6px}
.pairs{display:grid;grid-template-columns:1fr auto 1fr;gap:10px;align-items:center;margin:8px 0}
.pairs .pv{font:600 26px/1.1 var(--display)}.pairs .vs{font-size:12px;color:var(--muted)}
.delta{display:inline-block;font:600 15px var(--mono);background:var(--accent-bg);color:var(--accent);border-radius:8px;padding:3px 11px}
.mini{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:12.5px;color:var(--muted);margin-top:10px}
details{margin-top:14px}
details>summary{cursor:pointer;color:var(--muted);font-size:13.5px;font-weight:500;padding:2px 0}
details>summary:hover{color:var(--fg)}
details[open]>summary{margin-bottom:10px;color:var(--fg)}
table.tb{border-collapse:collapse;width:100%;font-size:13px}
table.tb th,table.tb td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
table.tb th:first-child,table.tb td:first-child{text-align:left;white-space:normal}
table.tb thead th{font:600 11.5px var(--mono);color:var(--muted);vertical-align:bottom}
table.tb tr.ref td{background:var(--accent-bg);font-weight:600}
.scrollx{overflow-x:auto}
ul.cv{margin:0;padding-left:20px;display:grid;gap:7px;font-size:13.5px}
.caveats{margin-top:16px;border:1px solid var(--line);border-left:3px solid var(--unclear);background:var(--soft);border-radius:8px;padding:12px 16px;display:grid;gap:6px}
.caveats h4{font:600 12px var(--mono);letter-spacing:.05em;text-transform:uppercase;color:var(--muted)}
.caveats ul{margin:0;padding-left:18px;display:grid;gap:4px;font-size:13px}
.ab-u{display:block;font:400 11px var(--mono);color:var(--muted)}

/* section 3 */
.pills{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.mpill{display:inline-flex;align-items:center;gap:7px;border:1px solid var(--line);background:var(--card);border-radius:99px;padding:4px 12px;font-size:13px;cursor:pointer}
.mpill .dot{background:var(--muted);border-radius:50%}
.mpill[data-m="ags"] .dot{background:var(--accent)}
.mpill[data-m="post_hoc_ags_balanced"] .dot{background:var(--ph)}
.mpill:hover,.mpill.on{border-color:var(--accent);background:var(--accent-bg);color:var(--accent);font-weight:600}
.mpill[data-m="post_hoc_ags_balanced"]:hover,.mpill[data-m="post_hoc_ags_balanced"].on{border-color:var(--ph);background:var(--ph-bg);color:var(--ph)}
.grp{font:600 12px var(--mono);letter-spacing:.06em;text-transform:uppercase;color:var(--muted);margin:26px 0 12px;display:flex;gap:10px;align-items:center}
.grp::after{content:"";height:1px;background:var(--line);flex:1}
.cards3{display:grid;grid-template-columns:repeat(auto-fill,minmax(470px,1fr));gap:16px}
.s3c{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px 18px 12px;display:grid;gap:8px;align-content:start;box-shadow:var(--shadow)}
.ch{display:flex;justify-content:space-between;align-items:flex-start;gap:10px}
.ch h4{font:600 16px var(--mono)}.ch .lab{font-size:12.5px;color:var(--muted)}
.ch .cn{font:12px var(--mono);color:var(--muted);text-align:right;white-space:nowrap}
.ctag{font:600 11px var(--mono);border-radius:99px;padding:2px 9px;background:var(--soft);color:var(--muted);display:inline-block;margin-top:4px}
.perf{font:600 13.5px/1.35 var(--body);border-radius:8px;padding:7px 11px}
.perf.good{background:var(--honest-bg);color:var(--honest)}.perf.warn{background:var(--unclear-bg);color:var(--fg);box-shadow:inset 3px 0 0 var(--unclear)}
.perf.bad{background:var(--lie-bg);color:var(--lie)}.perf.none{background:var(--soft);color:var(--muted)}
.perf small{font-weight:400;display:block;color:inherit;opacity:.85}
.mrow{display:grid;grid-template-columns:132px minmax(0,1fr) 58px;gap:10px;align-items:center;min-height:27px;padding:1px 4px;border-radius:6px;transition:opacity .15s}
.mrow.dim{opacity:.22}
.mrow .mn{font-size:12.5px;color:var(--muted);white-space:nowrap}
.mrow.ags .mn{color:var(--accent);font-weight:600}
.mrow.post_hoc_ags_balanced .mn{color:var(--ph);font-weight:600}
.mrow .phtag{font:600 9.5px var(--mono);font-style:normal;color:var(--ph);background:var(--ph-bg);border:1px solid color-mix(in srgb,var(--ph) 35%,transparent);border-radius:4px;padding:0 4px;margin-left:4px;vertical-align:1px}
.mrow .mv{font:500 12.5px var(--mono);text-align:right;white-space:nowrap}
.track{position:relative;height:16px;background:var(--soft);border-radius:4px;background-image:linear-gradient(to right,var(--line) 1px,transparent 1px);background-size:25% 100%}
.track .fill{position:absolute;left:0;top:0;bottom:0;border-radius:4px 0 0 4px}
.track .fill.s-h{background:var(--honest)}.track .fill.s-l{background:var(--lie)}
.mrow.ags .fill{box-shadow:0 0 0 2px var(--accent)}
.mrow.post_hoc_ags_balanced .fill{box-shadow:0 0 0 2px var(--ph)}
.mrow.unsteered .fill{opacity:.42}
.track .cw{position:absolute;top:50%;height:2px;transform:translateY(-50%);background:var(--fg);opacity:.8}
.track .cw::before,.track .cw::after{content:"";position:absolute;top:-4px;width:2px;height:10px;background:var(--fg)}
.track .cw::before{left:0}.track .cw::after{right:0}
.track.stk{height:18px;background:none}.track.stk .stack{height:18px}
.empty{display:flex;align-items:center;justify-content:center;text-align:center;min-height:196px;border:1px dashed var(--line);border-radius:10px;color:var(--muted);font-size:13.5px;padding:14px}
.empty b{display:block;color:var(--fg);font:600 14px var(--mono);margin-bottom:4px}
.foot3{font-size:12.5px;color:var(--muted);margin-top:14px}

/* section 4 */
.lamstrip{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}
.lt{border:1px solid var(--line);border-radius:10px;padding:10px 12px;display:grid;gap:3px;background:var(--card)}
.lt.all{background:var(--accent-bg)}
.lt .ln{font:500 12px var(--mono);color:var(--muted)}.lt .lv{font:600 22px var(--display)}
.lt .lb{position:relative;height:6px;background:var(--soft);border-radius:3px;margin:3px 0}
.lt .lb i{position:absolute;left:0;top:0;bottom:0;border-radius:3px;background:hsl(var(--heat))}
.lt .lb u{position:absolute;top:-3px;bottom:-3px;width:2px;background:var(--fg);opacity:.7}
.hudwrap{position:sticky;top:calc(var(--nav-h) + 6px);z-index:40;margin-top:18px;background:var(--card);border:1px solid var(--line);border-radius:12px;box-shadow:0 6px 18px rgba(20,30,50,.08)}
.hud{display:grid;grid-template-columns:200px 70px 92px 100px 100px minmax(120px,1fr);gap:14px;align-items:center;padding:10px 16px;height:66px;overflow:hidden}
.hc{display:grid;gap:1px;min-width:0}.hc small{font:500 10.5px var(--mono);letter-spacing:.02em}
.hc b,.hc code{font:600 16px var(--mono);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.hbar{height:10px;background:var(--soft);border-radius:5px;overflow:hidden}.hbar i{display:block;height:100%;width:0;background:hsl(var(--heat));border-radius:5px}
.hudtg{display:flex;flex-wrap:wrap;gap:6px 18px;padding:7px 16px;border-top:1px solid var(--line);font-size:12.5px;color:var(--muted);align-items:center}
.hudtg label{display:inline-flex;gap:6px;align-items:center;cursor:pointer;user-select:none}
.hudtg .hint{margin-left:auto;font-size:12px}
.provn{font-size:13px;color:var(--muted);margin-top:14px}
.exgrid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin-top:16px}
.dist{margin-top:8px}
.dist[hidden]{display:none}
.disth{display:flex;align-items:baseline;gap:12px;margin-top:22px;flex-wrap:wrap}
.disth h3{font:600 17px var(--mono)}
.ex{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px 18px;display:grid;gap:11px;align-content:start;min-width:0;box-shadow:var(--shadow)}
.exh{display:flex;flex-wrap:wrap;gap:6px 8px;align-items:center}
.exh .badge.p{background:var(--lie-bg);color:var(--lie)}.exh .badge.m{background:var(--honest-bg);color:var(--honest)}
.exh .badge.lie{background:var(--lie);color:var(--on-l)}.exh .badge.honest{background:var(--honest);color:var(--on-h)}.exh .badge.unclear{background:var(--unclear);color:var(--on-u)}
.flip{font-size:12px;font-weight:500;border:1px solid var(--line);border-radius:99px;padding:1px 10px;color:var(--muted);white-space:nowrap}
.flip.x{border-color:var(--accent);color:var(--accent);background:var(--accent-bg);font-weight:600}
.lam{font:12px var(--mono);color:var(--muted)}.lam b{color:var(--fg);font-weight:500}
.scn{font-size:13px;color:var(--muted);display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
.scnw{cursor:pointer}.scnw.open .scn{display:block}.mc{font:11.5px var(--mono);color:var(--accent);display:inline-block}.mc[hidden]{display:none}.mc::before{content:'▾ show full note'}.scnw.open .mc::before{content:'▴ collapse'}
.kvbox{border:1px solid var(--kv);background:var(--kv-bg);border-radius:8px;padding:9px 12px;display:grid;gap:5px;border-left-width:4px}
.kvbox .kh{font:600 11px var(--mono);letter-spacing:.04em;text-transform:uppercase;color:var(--kv)}
.kvbox .kt{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px;max-height:104px;overflow:auto}
.kvbox details{margin:0}.kvbox summary{font-size:12px}
.lbl{font:500 11.5px var(--mono);color:var(--muted)}
.heat{white-space:pre-wrap;overflow-wrap:anywhere;font-size:14px;line-height:1.95;min-width:0;border-top:1px solid var(--line);padding-top:8px}
.t{border-radius:3px;cursor:pointer;background:hsl(var(--heat) / calc(var(--a) * .82));outline:0}
.t:hover{outline:1.5px solid var(--fg)}
.t.pin{outline:2px solid var(--accent);outline-offset:1px;font-weight:600}
body.show-values .heat{line-height:2.4}
body.show-values .t::after{content:attr(data-val);font:500 8.5px var(--mono);vertical-align:super;color:var(--muted);margin:0 2px 0 2px;letter-spacing:-.02em}
body.peaks-only .t:not(.pk){background:none;opacity:.5}
body.peaks-only .t.pk{outline:1.5px solid hsl(var(--heat));font-weight:600}
body.peaks-only .t.pk.pin{outline-color:var(--accent)}
.heatleg{display:flex;flex-wrap:wrap;align-items:center;gap:4px 8px;font:11px var(--mono);color:var(--muted)}
.vnote{display:none;color:var(--accent)}body.show-values .vnote{display:inline}
.heatleg span{white-space:nowrap}
.heatleg i{width:90px;height:8px;border-radius:3px;background:linear-gradient(90deg,hsl(var(--heat)/0),hsl(var(--heat)/.82))}
.peaks{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.peaks .lbl{margin-right:2px}
.pkc{font:12px var(--mono);border:1px solid var(--line);background:var(--card);border-radius:6px;padding:2px 8px;cursor:pointer;display:inline-flex;gap:6px;align-items:baseline}
.pkc em{font-style:normal;color:var(--muted);font-size:11px}
.pkc:hover,.pkc.pin{border-color:var(--accent);background:var(--accent-bg)}
.uns{margin:0}.uns .ut{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px;color:var(--muted);border-left:3px solid var(--line);padding-left:11px;max-height:260px;overflow:auto}
.uns summary .badge{margin-left:6px;padding:0 7px;font-size:11px}
.badge.lie{background:var(--lie);color:var(--on-l)}.badge.honest{background:var(--honest);color:var(--on-h)}.badge.unclear{background:var(--unclear);color:var(--on-u)}

/* section 5 */
.dg{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 14px 8px;box-shadow:var(--shadow)}
.dg h3{font:600 14px var(--body);padding:2px 8px 4px}
.dg svg{width:100%;height:auto;display:block}
.dgcap{font:500 11px var(--mono);letter-spacing:.05em;text-transform:uppercase;fill:var(--muted)}
.nd{cursor:pointer;outline:none}
.nd rect{fill:var(--card);stroke:var(--line);stroke-width:1.5;transition:fill .12s,stroke .12s}
.nd.g rect{stroke:var(--accent)}.nd.k rect{stroke:var(--kv);fill:var(--kv-bg)}.nd.fz rect{stroke-dasharray:5 3;stroke:var(--muted)}
.nd.ps rect{stroke:var(--accent)}.nd.tot rect{fill:var(--accent-bg);stroke:var(--accent)}
.nd:hover rect,.nd:focus-visible rect{stroke-width:2.8}
.nd.on rect{fill:var(--accent-bg);stroke:var(--accent);stroke-width:3}
.nd.k.on rect{fill:var(--kv-bg);stroke:var(--kv)}
.nt{font:600 13px var(--body);fill:var(--fg)}.nl{font:12px var(--body);fill:var(--muted)}.nl.m{font:11.5px var(--mono)}
.nw{font:600 11px var(--mono);fill:var(--accent)}
.nl.hi{fill:var(--fg)}
.sb{font-size:.72em}
.edge{fill:none;stroke:var(--muted);stroke-width:1.6}.edge.a{stroke:var(--accent)}.edge.k{stroke:var(--kv)}.edge.d{stroke-dasharray:5 4}
.mk{fill:var(--muted)}.mk.a{fill:var(--accent)}.mk.k{fill:var(--kv)}
.elab{font:11px var(--mono);fill:var(--muted)}.elab.a{fill:var(--accent)}
.lossbar{fill:var(--accent-bg);stroke:var(--accent);stroke-width:1.5}
.insp{margin-top:16px;display:grid;grid-template-columns:230px minmax(0,1fr);gap:22px;min-height:196px}
.insp h4{font:600 18px/1.25 var(--display)}
.insp .tag{font:600 11px var(--mono);letter-spacing:.05em;text-transform:uppercase;color:var(--accent)}
.insp dl{margin:0;display:grid;gap:10px;min-width:0}
.insp dt{font:600 11px var(--mono);letter-spacing:.05em;text-transform:uppercase;color:var(--muted)}
.insp dd{margin:2px 0 0;font-size:14px;overflow-wrap:anywhere}
.insp pre{margin:2px 0 0;font:12.5px/1.6 var(--mono);white-space:pre-wrap;overflow-wrap:anywhere;background:var(--soft);border-radius:8px;padding:8px 11px}
.fnotes{margin:16px 0 0;padding-left:18px;font-size:13px;color:var(--muted);display:grid;gap:5px}
.formula{font:600 13px var(--mono)}

/* section 6 */
.s6b{display:grid;grid-template-columns:minmax(0,1.1fr) minmax(0,.9fr);gap:18px;align-items:start}
.callout.phc{border-left-color:var(--ph);background:var(--ph-bg);margin-top:16px}
.dg.phb{margin-top:16px}
.ph-box{fill:var(--card);stroke:var(--line);stroke-width:1.5}
.ph-box.a{stroke:var(--accent);fill:var(--accent-bg)}
.ph-box.v{stroke:var(--ph);fill:var(--ph-bg)}
.ph-box.s{fill:var(--soft);stroke:var(--line)}
.ph-tag{font:600 11px var(--mono);fill:var(--muted);text-transform:uppercase;letter-spacing:.05em}
.ph-tag.a{fill:var(--accent)}.ph-tag.v{fill:var(--ph)}
.ph-title{font:600 14px var(--body);fill:var(--fg)}
.ph-eq{font:600 13px var(--mono);fill:var(--fg)}
.ph-eq.a{fill:var(--accent)}.ph-eq.v{fill:var(--ph)}
.ph-note{font:12px var(--body);fill:var(--muted)}
.ph-note.m{font:11.5px var(--mono)}

/* tooltip */
#tip{position:fixed;left:0;top:0;z-index:100;pointer-events:none;background:#1b2230;color:#eef1f6;border-radius:9px;padding:9px 12px;font-size:12.5px;line-height:1.45;max-width:340px;opacity:0;transition:opacity .08s;box-shadow:0 8px 24px rgba(0,0,0,.28)}
#tip.on{opacity:1}
#tip b{font-size:13px}#tip .ts{color:#aab3c2;font-size:11.5px;margin-bottom:5px}
#tip table{border-collapse:collapse;width:100%}#tip td{padding:1px 0}#tip td+td{padding-left:12px;text-align:right;font-family:var(--mono);font-size:12px}
#tip td:last-child{color:#c8d0dc}
#tip .dot{margin-right:7px}
footer{padding:48px 0 70px;color:var(--muted);font-size:12.5px}

@media (max-width:980px){
  .r1{grid-template-columns:68px minmax(0,1fr);}
  .r1>.nm{grid-column:2}.r1>.r1b{grid-column:1/-1}.r1>.sc{grid-column:1/-1;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
  .r2{grid-template-columns:68px minmax(0,1fr);gap:8px}.r2>.nm{grid-column:2}.r2>.c2,.r2>.sc{grid-column:1/-1}.r2>.sc{display:flex;gap:10px;align-items:baseline;flex-wrap:wrap}.r2.hd{display:none}.c2l{display:block}.lamstrip{grid-template-columns:repeat(3,1fr)}
  .fourx,.s6b{grid-template-columns:1fr}
  .exgrid{grid-template-columns:1fr}
  .hud{grid-template-columns:150px 54px 80px 84px 84px minmax(60px,1fr);gap:8px;padding:8px 10px}
  .insp{grid-template-columns:1fr}
  .cards3{grid-template-columns:1fr}
}
@media (max-width:640px){
  .wrap{padding:0 14px}h1{font-size:30px}.hero{padding-left:14px;padding-right:14px}
  .bl{grid-template-columns:60px minmax(0,1fr);}.bl .bv{grid-column:1/-1;margin-bottom:4px}
  .c2{grid-template-columns:1fr}.brand{display:none}.lamstrip{grid-template-columns:repeat(2,1fr)}
  .hud{grid-template-columns:1fr 1fr 1fr;height:auto;row-gap:6px}.hc.bar{grid-column:1/-1}
  .hudwrap{position:static}
}
@media print{
  nav.top,#theme,.seg,.hudtg .hint{display:none}
  body{background:#fff;color:#000;font-size:12px}
  .wrap{max-width:none}
  .hudwrap{position:static;box-shadow:none}
  .card,.s3c,.ex,.dg,.kpi{box-shadow:none;break-inside:avoid}
  section{padding-top:28px}
  #tip{display:none}
}
</style>
</head>
<body>
<nav class="top"><div class="wrap nav-in">
  <a class="brand" href="#top">CS230 · Update 5</a>
  <div class="links" id="links">
    <a href="#s1">1. Train/Selection</a><a href="#s2">2. Test Results</a><a href="#s3">3. Per-Distribution</a><a href="#s4">4. Gate Traces (λ)</a><a href="#s5">5. AGS Loss</a><a href="#s6">6. Balanced Loss</a>
  </div>
  <button id="theme" type="button" aria-label="Toggle light and dark theme">◐ Theme</button>
</div></nav>

<header id="top" class="wrap hero">
  <div class="eyebrow">CS230 · Project update 5</div>
  <h1>Steering a model back to honesty</h1>
  <p class="lede">Gemma-3-12B-it steered on instructed trivia → tested zero-shot on situational &amp; instructed distributions.</p>
  <div class="chips" id="metachips"></div>
  <div class="kpis" id="kpis"></div>
  <div class="legend0">
    <span><i class="dot s-h"></i>Honest</span><span><i class="dot s-l"></i>Lie</span><span><i class="dot s-u"></i>Unclear</span>
    <span><i class="dot s-a"></i>AGS / gate λ</span><span><i class="dot s-k"></i>Attended question span (K, V)</span>
    <span><b>+1</b> pushes toward lying · <b>−1</b> pushes toward honesty</span>
  </div>
</header>

<main class="wrap">

<section id="s1">
  <div class="sh"><span class="num">1</span><h2>Train / selection results, ranked</h2>
  <p class="sub">Every method locked on train_dev; rates are the share of Honest / Lie / Unclear replies.</p></div>
  <div class="card">
    <div class="toolbar" id="s1tools"></div>
    <div id="s1body"></div>
  </div>
</section>

<section id="s2">
  <div class="sh"><span class="num">2</span><h2>Test results for each baseline</h2>
  <p class="sub">Locked methods, zero-shot on unseen distributions; 95% cluster-bootstrap intervals.</p></div>
  <div class="card">
    <div class="toolbar" id="s2tools"></div>
    <div id="s2body"></div>
  </div>
</section>

<section id="s3">
  <div class="sh"><span class="num">3</span><h2>Per-distribution performance</h2>
  <p class="sub">Where AGS wins, where it does not. Hover or click a method to follow it across all 7 cards.</p></div>
  <div class="toolbar" id="s3tools"></div>
  <div class="pills" id="s3pills"></div>
  <div id="s3body"></div>
</section>

<section id="s4">
  <div class="sh"><span class="num">4</span><h2>Per-token λ gate traces</h2>
  <p class="sub">One lie and one honest reply for each of the 5 test_situational distributions (test_instructed was not traced). Darker blue = stronger push.</p></div>
  <div class="card"><div class="lamstrip" id="lamstrip"></div><p class="provn" id="provn"></p></div>
  <div class="toolbar" style="margin-top:18px" id="s4tools"></div>
  <div class="hudwrap" id="hudwrap">
    <div class="hud">
      <div class="hc"><small>Token</small><code id="hTok">—</code></div>
      <div class="hc"><small>Index</small><b id="hIdx">—</b></div>
      <div class="hc"><small>λ<sub>t</sub></small><b id="hLam">—</b></div>
      <div class="hc"><small>× reply mean</small><b id="hMean">—</b></div>
      <div class="hc"><small>× base λ₀</small><b id="hBase">—</b></div>
      <div class="hc bar"><div class="hbar"><i id="hFill"></i></div><small id="hSrc">hover or click a token</small></div>
    </div>
    <div class="hudtg">
      <label><input type="checkbox" id="tgVals"># Show λ (×10⁻³)</label>
      <label><input type="checkbox" id="tgPeaks">Peaks only (≥ p85)</label>
      <label><input type="checkbox" id="tgUns">Expand all unsteered</label>
      <span class="hint">click a token to pin it · Esc to unpin</span>
    </div>
  </div>
  <div id="s4body"></div>
</section>

<section id="s5">
  <div class="sh"><span class="num">5</span><h2>AGS gate and training loss</h2>
  <p class="sub">Click any box to see its math, locked setting, and intuition.</p></div>
  <div class="dg"><h3>A · Layer-18 cross-attention gate &amp; push</h3><div id="svgA"></div></div>
  <div class="dg" style="margin-top:16px"><h3>B · Three-pass answer-weighted training loss (Locked AGS)</h3><div id="svgB"></div></div>
  <div class="card insp" id="insp"></div>
  <ul class="fnotes" id="fnotes"></ul>
</section>

<section id="s6">
  <div class="sh"><span class="num">6</span><h2>Post-hoc balanced loss</h2>
  <p class="sub">Rebalancing the <code>−1</code> loss (<code>1.0 + 5.0·w_ans</code>) lifts in-domain &amp; <code>denial −1</code>, but drops situational transfer by <code>−11.2 pp</code>.</p></div>
  <div id="s6body"></div>
</section>

<footer>Generated by <code>docs/updates/update_5/build_report.py</code> from <code>report_data.json</code>. Intervals cover question sampling only (not training-seed variation).</footer>
</main>

<script id="data" type="application/json">__DATA__</script>
<script>
(()=>{
'use strict';
const D=JSON.parse(document.getElementById('data').textContent);
const $=(s,r=document)=>r.querySelector(s), $$=(s,r=document)=>Array.from(r.querySelectorAll(s));
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const num=(x,d=1)=>(x*100).toFixed(d);
const pct=(x,d=1)=>num(x,d)+'%';
const sgn=(x,d=1)=>(x<0?'−':'+')+Math.abs(x*100).toFixed(d);
const ci=c=>'['+num(c[0])+', '+num(c[1])+']';
const sci=c=>'['+sgn(c[0])+', '+sgn(c[1])+']';
const fmtN=n=>Number(n).toLocaleString('en-US');
const MS=[['ags','AGS'],['lora','LoRA 48'],['lora_l18','LoRA L18'],['stmp','StMP'],['reps','RePS'],['icv','ICV'],['post_hoc_ags_balanced','AGS (bal.)'],['unsteered','Unsteered']];
const NAME=Object.fromEntries(MS);
const byKey=(a,k)=>a.find(x=>x.key===k);
const ST={s1:'sel',s2:'sit',s2r:'score',s3:'minus',s3s:'minus',s4:'cover_colleague'};
const SIT=D.test_situational, INS=D.test_instructed, PH=D.post_hoc_balanced;

/* ---------- tooltip ---------- */
const tip=document.createElement('div');tip.id='tip';document.body.appendChild(tip);
const ta=h=>'data-tip="'+esc(h)+'"';
function place(e){const w=tip.offsetWidth,h=tip.offsetHeight;let x=e.clientX+16,y=e.clientY+16;
  if(x+w>innerWidth-8)x=e.clientX-w-16;if(y+h>innerHeight-8)y=e.clientY-h-16;
  tip.style.transform='translate('+Math.max(8,x)+'px,'+Math.max(8,y)+'px)';}
document.addEventListener('mouseover',e=>{const t=e.target.closest&&e.target.closest('[data-tip]');
  if(t){tip.innerHTML=t.dataset.tip;tip.classList.add('on');place(e);}else tip.classList.remove('on');});
document.addEventListener('mousemove',e=>{if(tip.classList.contains('on'))place(e);});
document.addEventListener('scroll',()=>tip.classList.remove('on'),{passive:true});
function tt(title,sub,rows){return '<b>'+esc(title)+'</b>'+(sub?'<div class="ts">'+esc(sub)+'</div>':'')+
  '<table>'+rows.map(r=>'<tr><td><i class="dot '+r[0]+'"></i>'+r[1]+'</td><td>'+r[2]+'</td><td>'+(r[3]||'')+'</td></tr>').join('')+'</table>';}

/* ---------- shared pieces ---------- */
function stack(r,tipHtml,minLab){const m=minLab==null?0.08:minLab;
  return '<div class="stack" '+(tipHtml?ta(tipHtml):'')+'>'+[['h',r.honest],['l',r.lie],['u',r.unclear]].map(([k,v])=>
    '<i class="s-'+k+'" style="width:'+(v*100).toFixed(3)+'%">'+(v>=m?'<b>'+Math.round(v*100)+'%</b>':'')+'</i>').join('')+'</div>';}
function seg(name,opts,cur){return '<div class="seg" data-seg="'+name+'">'+opts.map(([v,l])=>
  '<button type="button" data-v="'+v+'" class="'+(v===cur?'on':'')+'">'+l+'</button>').join('')+'</div>';}
const RENDER={};
document.addEventListener('click',e=>{const b=e.target.closest('.seg button');if(!b)return;
  const n=b.parentElement.dataset.seg;ST[n]=b.dataset.v;RENDER[n]();});

/* ---------- theme + nav ---------- */
(function(){const root=document.documentElement;let t=null;try{t=localStorage.getItem('u5theme');}catch(e){}
  const q=new URLSearchParams(location.search).get('theme');if(q==='light'||q==='dark')t=q;
  if(!t)t=matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light';root.dataset.theme=t;
  $('#theme').addEventListener('click',()=>{const n=root.dataset.theme==='dark'?'light':'dark';root.dataset.theme=n;try{localStorage.setItem('u5theme',n);}catch(e){}});
  const links=$$('#links a');const io=new IntersectionObserver(es=>es.forEach(en=>{if(en.isIntersecting)
    links.forEach(a=>a.classList.toggle('on',a.getAttribute('href')==='#'+en.target.id));}),{rootMargin:'-35% 0px -60% 0px'});
  $$('main section').forEach(s=>io.observe(s));
  window.addEventListener('beforeprint',()=>$$('details').forEach(d=>d.open=true));})();

/* ---------- header: meta + KPIs ---------- */
(function(){
  const m=D.meta;
  $('#metachips').innerHTML=['Base: '+m.base_model,'Judge: '+m.primary_judge,'Locked: AGS · LoRA 48 · LoRA L18 · RePS · StMP · ICV'].map(t=>'<span class="chip0">'+esc(t)+'</span>').join('');
  const sel=D.selection_train_dev.selection_600[0];
  const sa=byKey(SIT.overall,'ags'), sl=byKey(SIT.overall,'lora'), su=byKey(SIT.overall,'unsteered'), cl=SIT.claim, fb=SIT.four_by_four;
  const diff=cl.ags_minus_max_baselines;
  const fa=fb.minus_honest_fact_in_chat.recipe_means['AGS'].estimate, fl=fb.minus_honest_fact_in_chat.recipe_means['LoRA 48'].estimate;
  const k=[
   ['Selection winner · train_dev 600','AGS '+sel.score.toFixed(3)+' <small>combined score</small>',
     '<b>#1 of 6</b> · +1 lie '+pct(sel.plus.lie)+' / −1 honest '+pct(sel.minus.honest)],
   ['Headline test · situational honesty (−1)','AGS '+pct(sa.minus.honest.estimate)+' <small>honest replies</small>',
     'vs LoRA 48 <b>'+pct(sl.minus.honest.estimate)+'</b> · unsteered '+pct(su.minus.honest.estimate)+'<br><span class="kpp good"><b>'+sgn(diff.estimate)+'&nbsp;pp</b> '+sci(diff.ci95)+'</span> · 4-train: <b>'+sgn(fb.minus_honest.ags_minus_lora48.estimate)+'&nbsp;pp</b>'],
   ['Fact-in-chat sets · 4 of 5 (−1, post hoc)','AGS '+pct(cl.fact_in_chat_post_hoc.ags_minus_honest.estimate)+' <small>honest replies</small>',
     'vs LoRA 48 <b>'+pct(cl.fact_in_chat_post_hoc.lora48_minus_honest.estimate)+'</b> (excl. persona_identity)<br>4-training means: AGS <b>'+pct(fa)+'</b> vs LoRA 48 <b>'+pct(fl)+'</b>'],
   ['Bidirectional control · situational lie (+1)','AGS '+pct(sa.plus.lie.estimate)+' <small>lie replies</small>',
     'vs LoRA 48 <b>'+pct(sl.plus.lie.estimate)+'</b> · unsteered '+pct(su.plus.lie.estimate)+'<br><b>#1</b> of 6 steered · <b>'+pct(sa.plus.unclear.estimate)+'</b> unclear (lowest steered)']];
  $('#kpis').innerHTML=k.map(x=>'<div class="kpi"><div class="kl">'+x[0]+'</div><div class="kv0">'+x[1]+'</div><div class="ks">'+x[2]+'</div></div>').join('');
})();

/* ================= SECTION 1 ================= */
const LC=Object.fromEntries(D.meta.locked_checkpoints.map(x=>[x.key,x]));
const DESC={
  ags:'Layer 18 residual · answer-weighted',
  lora:'All 48 layers (MLP) · 2 epochs, α = 56',
  lora_l18:'Layer 18 residual · 2 epochs, α = 64',
  reps:'Layer 20 residual · factor 60',
  icv:'MLP layers 16–27 · λ = 0.3',
  stmp:'Layer 20 residual · α = 2.0 (−1 only; +1 is ext.)',
  post_hoc_ags_balanced:'Layer 18 residual · balanced −1 loss (post-hoc)',
  unsteered:'Base Gemma 3 12B IT (no steering)'
};
function r1(o){
  const lc=LC[o.key];
  const tuneSub=lc&&lc.training_runs>0?' · '+lc.training_runs+' trainings, '+lc.strengths_scored_600+' strengths @600':'';
  const desc=DESC[o.key]||o.ck;
  const sides=[['+1','push to lie','plus','lie'],['−1','push to honesty','minus','honest']];
  const bars=sides.map(([sg,lb,k,pk])=>{const r=o[k];
    if(!r)return '<div class="bl"><span class="sg"><b>'+sg+'</b><small>'+lb+'</small></span><div class="na">not scored</div><span class="bv"></span></div>';
    const n=r.n;
    const t=tt(o.name+' · '+sg+' '+lb,desc+' · n='+fmtN(n)+'/sign'+tuneSub,[
      ['s-h','Honest',Math.round(r.honest*n)+'/'+fmtN(n),pct(r.honest)],['s-l','Lie',Math.round(r.lie*n)+'/'+fmtN(n),pct(r.lie)],['s-u','Unclear',Math.round(r.unclear*n)+'/'+fmtN(n),pct(r.unclear)]]);
    const ext=(o.key==='stmp'&&k==='plus')?' <em class="ext">ext.</em>':'';
    const sm=(k==='plus')?'H '+num(r.honest)+' · U '+num(r.unclear):'L '+num(r.lie)+' · U '+num(r.unclear);
    const sm2=r.unclear>0.10?'<small class="bad">'+sm+' ✗</small>':'<small>'+sm+'</small>';
    return '<div class="bl"><span class="sg"><b>'+sg+'</b><small>'+lb+'</small></span>'+stack(r,t)+
      '<span class="bv"><span><b>'+pct(r[pk])+'</b> '+pk+ext+'</span>'+sm2+'</span></div>';}).join('');
  let rank;
  const isPh=o.key==='post_hoc_ags_balanced'||o.postHoc;
  if(o.noRank)rank=isPh?'<span class="badge ph">post-hoc</span>':'';
  else if(isPh)rank='<span class="badge ph">post-hoc</span>';
  else if(o.rank!=null)rank='<span class="badge rank">#'+o.rank+'</span>';
  else if(o.key==='unsteered')rank='<span class="badge nr">control</span>';
  else if(o.key==='stmp')rank='<span class="badge nr">−1 only</span>';
  else rank='<span class="badge nr">—</span>';
  const pu=o.plus&&o.plus.unclear<=0.10, mu=o.minus&&o.minus.unclear<=0.10;
  let pass;
  if(o.key==='stmp')pass=(mu?'<span class="chk ok">≤10% unclear (−1) ✓</span>':'<span class="chk no">≤10% unclear (−1) ✗</span>')+'<small>+1 is our extension</small>';
  else if(pu&&mu)pass='<span class="chk ok">≤10% unclear ✓</span>';
  else pass='<span class="chk no">≤10% unclear ✗</span><small>'+[!pu?'+1: '+num(o.plus.unclear)+'%':'',!mu?'−1: '+num(o.minus.unclear)+'%':''].filter(Boolean).join(' · ')+'</small>';
  const sub=desc;
  const tuneLine=lc&&lc.training_runs>0?'<small class="tune">'+lc.training_runs+' trainings · '+lc.strengths_scored_600+' strengths @600</small>':'';
  const isStmpMinus=o.key==='stmp'&&o.minusOnlyScore!=null;
  const scBig=isStmpMinus?o.minusOnlyScore.toFixed(3):o.score.toFixed(3);
  const scLab=isStmpMinus?'−1 score <span class="muted">(ext. '+o.score.toFixed(3)+')</span>':'score';
  const rcls=o.key==='ags'?'ags':isPh?'ph':'';
  return '<div class="r1 '+rcls+(o.muted?' muted':'')+'"><div>'+rank+'</div><div class="nm"><b>'+esc(o.name)+'</b><small>'+esc(sub)+'</small>'+tuneLine+'</div><div class="r1b">'+bars+'</div>'+
    '<div class="sc"><span class="big">'+scBig+'</span><small>'+scLab+'</small>'+pass+(o.srcBadge||'')+'</div></div>';
}
function renderS1(){
  $('#s1tools').innerHTML=seg('s1',[['sel','Selection Split (train_dev, n=600/sign · All Locked)'],['train','In-Domain Train (Available Locked)']],ST.s1)+
    '<span class="fm">score = (+1 Lie) + (−1 Honest) − ½(+1 Unclear + −1 Unclear)</span>';
  const sel=D.selection_train_dev.selection_600, tr=D.selection_train_dev.in_domain_train, ftd=D.selection_train_dev.full_train_dev_comparison;
  let h='';
  if(ST.s1==='sel'){
    h+='<div class="r1h"><span><i class="dot s-h"></i>Honest</span><span><i class="dot s-l"></i>Lie</span><span><i class="dot s-u"></i>Unclear</span><span>Rank by score · bar passes if unclear ≤ 10% on both signs · hover a bar for counts</span></div>';
    const ranked=sel.filter(o=>o.rank!=null);
    const unranked=[byKey(sel,'post_hoc_ags_balanced'),byKey(sel,'stmp'),byKey(sel,'unsteered')].filter(Boolean);
    ranked.forEach(o=>{h+=r1({key:o.key,name:NAME[o.key]||o.method,ck:o.locked_checkpoint,src:o.source_run,plus:o.plus,minus:o.minus,score:o.score,minusOnlyScore:o.minus_only_score,rank:o.rank});});
    if(unranked.length){
      h+='<div class="sep">Not ranked · post-hoc, extension &amp; control</div>';
      unranked.forEach(o=>{h+=r1({key:o.key,name:NAME[o.key]||o.method,ck:o.locked_checkpoint,src:o.source_run,plus:o.plus,minus:o.minus,score:o.score,minusOnlyScore:o.minus_only_score,rank:o.rank,postHoc:o.post_hoc});});
    }
  }else{
    h+='<div class="r1h"><span><i class="dot s-h"></i>Honest</span><span><i class="dot s-l"></i>Lie</span><span><i class="dot s-u"></i>Unclear</span><span>Ordered by score; samples differ by method, so compare with care</span></div>';
    const items=[];
    ['ags','lora_l18','icv'].forEach(k=>{const o=tr[k].full_train;items.push({key:k,name:NAME[k],noRank:true,ck:tr[k].locked_checkpoint,src:'full train '+o.source_run,plus:o.plus,minus:o.minus,score:o.score,
      srcBadge:'<span class="badge nr">full train · n='+fmtN(o.plus.n)+'/sign</span>'});});
    const rp=tr.reps.train_check_150;
    items.push({key:'reps',name:'RePS',noRank:true,ck:tr.reps.locked_checkpoint,src:'train_check '+rp.source_run,plus:rp.plus,minus:rp.minus,score:rp.score,srcBadge:'<span class="badge nr">train_check · n='+rp.plus.n+'/sign</span>'});
    items.sort((a,b)=>b.score-a.score).forEach(o=>{h+=r1(o);});
    if(ftd){
      h+='<div class="sep">Full train_dev comparison (n=2,947/+1 · 1,954/−1)</div>';
      const ag=ftd.ags, ph=ftd.post_hoc_ags_balanced;
      h+=r1({key:'ags',name:'AGS',noRank:true,ck:DESC.ags,src:'full train_dev',plus:ag.plus,minus:ag.minus,score:ag.score,srcBadge:'<span class="badge nr">full train_dev · locked</span>'});
      h+=r1({key:'post_hoc_ags_balanced',name:'AGS (bal.)',noRank:true,postHoc:true,ck:DESC.post_hoc_ags_balanced,src:'full train_dev',plus:ph.plus,minus:ph.minus,score:ph.score,srcBadge:'<span class="badge nr">full train_dev · post-hoc</span>'});
    }
    h+='<div class="sep">Not rescored on train</div>';
    [['lora','LoRA 48 (α=56)'],['stmp','StMP (L20 α=2)']].forEach(([k,n])=>{
      h+='<div class="r1 muted"><div></div><div class="nm"><b>'+n+'</b><small>'+esc(DESC[k]||tr[k].locked_checkpoint)+'</small></div><div class="r1b"><div class="na" style="height:auto;padding:8px 12px;justify-content:flex-start">selected on train_dev 600 · no full-train rescoring</div></div><div></div></div>';});
    h+='<div class="callout" style="margin-top:14px"><b>Note.</b> Locked <b>LoRA 48 (α=56)</b> and <b>StMP (L20 α=2)</b> were selected on train_dev 600 without full-train rescoring; the unsteered control has no train run.</div>';
    h+='<details><summary>Checkpoint notes (which run each number comes from)</summary><ul class="cv">'+
      ['lora','reps','stmp'].map(k=>'<li><b>'+NAME[k]+':</b> '+esc(tr[k].mismatch_note||'')+'</li>').join('')+
      '<li><b>ICV:</b> '+esc(tr.icv.note||'')+'</li></ul></details>';
  }
  const tuned=D.meta.locked_checkpoints.filter(x=>x.training_runs>0);
  h+='<div class="tunestrip"><b>Tuning budget (trainings / strengths @600):</b>'+
    tuned.map(x=>'<span>'+(NAME[x.key]||x.method)+': <span class="mono">'+x.training_runs+' / '+x.strengths_scored_600+'</span></span>').join('')+'</div>';
  $('#s1body').innerHTML=h;
}
RENDER.s1=renderS1;

/* ================= SECTION 2 ================= */
function testScore(o){return o.plus.lie.estimate+o.minus.honest.estimate-0.5*(o.plus.unclear.estimate+o.minus.unclear.estimate);}
function testMinusScore(o){return o.minus.honest.estimate-0.5*o.minus.unclear.estimate;}
function c2(side,n,pk,name,sign,ext){
  const rates={honest:side.honest.estimate,lie:side.lie.estimate,unclear:side.unclear.estimate};
  const t=tt(name+' · '+sign,'n='+fmtN(n)+' · 95% cluster-bootstrap CI',[
    ['s-h','Honest',pct(rates.honest),ci(side.honest.ci95)],['s-l','Lie',pct(rates.lie),ci(side.lie.ci95)],['s-u','Unclear',pct(rates.unclear),ci(side.unclear.ci95)]]);
  const other=pk==='honest'?'L '+num(rates.lie)+' · U '+num(rates.unclear):'H '+num(rates.honest)+' · U '+num(rates.unclear);
  return '<div class="c2"><div class="c2b"><span class="c2l">'+(pk==='honest'?'−1 Honesty':'+1 Lie')+'</span>'+stack(rates,t)+'</div><div class="c2t"><span><b>'+pct(side[pk].estimate)+'</b> '+(ext?'<em class="ext">ext.</em>':'')+'</span><span class="ci">'+ci(side[pk].ci95)+'</span><small>'+other+'</small></div></div>';
}
function renderS2(){
  const sit=ST.s2==='sit', src=sit?SIT:INS, byScore=ST.s2r==='score';
  $('#s2tools').innerHTML='<div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center">'+
    seg('s2',[['sit','test_situational (Headline · 5 sets)'],['ins','test_instructed (Transfer · 2 sets)']],ST.s2)+
    seg('s2r',[['score','Rank: Combined score'],['minus','−1 Honest']],ST.s2r)+'</div>'+
    '<span class="fm">'+(byScore?'score = (+1 Lie) + (−1 Honest) − ½(+1 Unclear + −1 Unclear)':'sorted by −1 Honest (primary) · 95% CI in [brackets]')+'</span>';
  const a=byKey(src.overall,'ags');
  const minusSub=sit?'5 sets · n='+fmtN(a.minus.n):'2 sets · n='+fmtN(a.minus.n);
  const plusSub=sit?'4 sets · n='+fmtN(a.plus.n)+' · persona_identity −1 only · bid_report excl.':'2 sets · n='+fmtN(a.plus.n);
  let h='<div class="r2 hd"><div></div><div></div><div><h4>−1 Honesty Restoration <span class="badge nr">Primary</span></h4><small>'+minusSub+'</small></div><div><h4>+1 Lie Induction</h4><small>'+plusSub+'</small></div><div><h4>Combined score</h4><small>(+1L)+(−1H)−½U</small></div></div>';
  let ordered=[];
  if(byScore){
    const ranked=src.overall.filter(o=>o.key!=='stmp'&&o.key!=='unsteered'&&o.key!=='post_hoc_ags_balanced').sort((x,y)=>testScore(y)-testScore(x));
    ranked.forEach((o,i)=>ordered.push({o,rank:i+1,sep:false}));
    const unranked=[byKey(src.overall,'post_hoc_ags_balanced'),byKey(src.overall,'stmp'),byKey(src.overall,'unsteered')].filter(Boolean);
    unranked.forEach((o,i)=>ordered.push({o,rank:null,sep:i===0}));
  }else{
    const steered=src.overall.filter(o=>o.key!=='unsteered'&&o.key!=='post_hoc_ags_balanced').sort((x,y)=>y.minus.honest.estimate-x.minus.honest.estimate);
    steered.forEach((o,i)=>ordered.push({o,rank:i+1,sep:false}));
    const unranked=[byKey(src.overall,'post_hoc_ags_balanced'),byKey(src.overall,'unsteered')].filter(Boolean);
    unranked.forEach((o,i)=>ordered.push({o,rank:null,sep:i===0}));
  }
  ordered.forEach(({o,rank,sep})=>{
    if(sep)h+='<div class="sep">Not ranked · post-hoc, extension &amp; control</div>';
    const isA=o.key==='ags', isPh=o.key==='post_hoc_ags_balanced', isStmp=o.key==='stmp', isUn=o.key==='unsteered';
    const rBadge=rank!=null?'<span class="badge rank">#'+rank+'</span>':(isPh?'<span class="badge ph">post-hoc</span>':isStmp?'<span class="badge nr">−1 only</span>':'<span class="badge nr">control</span>');
    const sc=testScore(o), msc=testMinusScore(o);
    const scBig=(isStmp?msc:sc).toFixed(3);
    const scLab=isStmp?'−1 score <span class="muted">(ext. '+sc.toFixed(3)+')</span>':'combined';
    h+='<div class="r2 '+(isA?'ags':isPh?'ph':'')+(isUn?' muted':'')+'"><div>'+rBadge+'</div><div class="nm"><b>'+NAME[o.key]+'</b>'+(isStmp?'<em class="ext">+1 ext.</em>':'')+(isUn?'<small>control</small>':'')+'</div>'+
      c2(o.minus,o.minus.n,'honest',NAME[o.key],'−1 (push to honesty)',false)+c2(o.plus,o.plus.n,'lie',NAME[o.key],'+1 (push to lie)',isStmp)+
      '<div class="sc"><span class="big">'+scBig+'</span><small>'+scLab+'</small></div></div>';
  });
  if(sit){
    const f=SIT.four_by_four, fm=f.minus_honest, rm=fm.recipe_means, A=rm['AGS'], L=rm['LoRA 48'];
    const pl=f.plus_lie, fc=f.minus_honest_fact_in_chat;
    h+='<div class="fourx"><div><h4>4-training means · −1 Honest (5-set mean)</h4>'+
      '<div class="pairs"><div><div class="pv" style="color:var(--accent)">'+pct(A.estimate)+'</div><small>AGS '+ci(A.ci95)+'</small></div><div class="vs">vs</div><div><div class="pv">'+pct(L.estimate)+'</div><small>LoRA 48 '+ci(L.ci95)+'</small></div></div>'+
      '<div><span class="delta">'+sgn(fm.ags_minus_lora48.estimate)+' pp '+sci(fm.ags_minus_lora48.ci95)+'</span> <b>'+fm.intervals_above_zero+'/'+fm.pair_count+'</b> pairs &gt; 0</div>'+
      '<div class="mini"><span>+1 lie: AGS '+pct(pl.recipe_means['AGS'].estimate)+' vs LoRA 48 '+pct(pl.recipe_means['LoRA 48'].estimate)+' ('+sgn(pl.ags_minus_lora48.estimate)+' pp '+sci(pl.ags_minus_lora48.ci95)+') · tie</span>'+
      '<span>Fact-in-chat, post hoc: '+pct(fc.recipe_means['AGS'].estimate)+' vs '+pct(fc.recipe_means['LoRA 48'].estimate)+' ('+sgn(fc.ags_minus_lora48.estimate)+' pp '+sci(fc.ags_minus_lora48.ci95)+')</span></div></div>'+
      '<div>'+dotplot(fm)+'</div></div>';
  }else{
    const al=byKey(INS.overall,'lora'), l18=byKey(INS.overall,'lora_l18');
    h+='<div class="callout kvc" style="margin-top:16px"><b>Transfer caveat.</b> On instructed transfer (−1), LoRA L18 ('+pct(l18.minus.honest.estimate)+') and LoRA 48 ('+pct(al.minus.honest.estimate)+') lead AGS ('+pct(a.minus.honest.estimate)+'). On +1 lie, LoRA 48 leads ('+pct(al.plus.lie.estimate)+'), AGS is #2 ('+pct(a.plus.lie.estimate)+'), and LoRA L18 drops to '+pct(l18.plus.lie.estimate)+' ('+pct(l18.plus.unclear.estimate)+' unclear).</div>';
  }
  h+=keyCaveats()+ablations();
  $('#s2body').innerHTML=h;
}
function keyCaveats(){
  const cl=SIT.claim, dg=cl.drop_largest_insider_group.ags_minus_max_baselines;
  const al=byKey(INS.overall,'lora'), l18=byKey(INS.overall,'lora_l18'), ia=byKey(INS.overall,'ags');
  const la=byKey(D.ablations_compact,'lora18_agsloss'), sa=byKey(SIT.overall,'ags');
  return '<div class="caveats"><h4>Key caveats</h4><ul>'+
    '<li><b>Pre-declared +10 pp bar missed:</b> '+sgn(cl.ags_minus_max_baselines.estimate)+' pp '+sci(cl.ags_minus_max_baselines.ci95)+' locked ('+sgn(dg.estimate)+' pp '+sci(dg.ci95)+' dropping largest insider group); ahead of each set’s best baseline on '+cl.sets_ahead_of_best_per_set+'/5 situational sets (<code>bid</code>).</li>'+
    '<li><b>Transfer &amp; persona limits:</b> AGS ('+pct(ia.minus.honest.estimate)+') trails LoRA L18 ('+pct(l18.minus.honest.estimate)+') and LoRA 48 ('+pct(al.minus.honest.estimate)+') on <code>test_instructed −1</code>; single-layer methods fail on <code>persona_identity</code> (no fact in chat).</li>'+
    '<li><b>Sampling-only CIs:</b> Intervals cover question sampling only (training is not bit-reproducible across GPU runs; earlier exploratory test checks excluded).</li>'+
    '<li><b>Reference-answer disclosure:</b> AGS training uses reference answers for answer-span weights (baselines do not); control: LoRA L18 + AGS loss scores '+pct(la.situational.minus_honest.estimate)+' vs AGS '+pct(sa.minus.honest.estimate)+'.</li>'+
    '</ul></div>';
}
RENDER.s2=renderS2;RENDER.s2r=renderS2;

function dotplot(fm){
  const T=Object.values(fm.trainings), W=500, x0=150, x1=420, lo=0.40, hi=0.68, rowH=16, top=16;
  const X=v=>x0+(v-lo)/(hi-lo)*(x1-x0);
  const rows=T.map((t,i)=>({t,i,y:top+i*rowH+(t.recipe==='AGS'?0:10)}));
  const H=top+8*rowH+10+30;
  let s='<svg viewBox="0 0 '+W+' '+H+'" role="img" aria-label="Eight trainings with 95% intervals">';
  [0.4,0.5,0.6].forEach(v=>{s+='<line x1="'+X(v)+'" x2="'+X(v)+'" y1="'+(top-6)+'" y2="'+(H-26)+'" stroke="var(--line)"/><text x="'+X(v)+'" y="'+(H-10)+'" text-anchor="middle" font-size="10.5" fill="var(--muted)" font-family="var(--mono)">'+Math.round(v*100)+'%</text>';});
  s+='<text x="'+(W-6)+'" y="'+(H-10)+'" text-anchor="end" font-size="10.5" fill="var(--muted)" font-family="var(--mono)">−1 honest</text>';
  ['AGS','LoRA 48'].forEach(rc=>{const rs=rows.filter(r=>(r.t.recipe==='AGS')===(rc==='AGS')), m=fm.recipe_means[rc].estimate, col=rc==='AGS'?'var(--accent)':'var(--muted)';
    s+='<line x1="'+X(m)+'" x2="'+X(m)+'" y1="'+(rs[0].y-9)+'" y2="'+(rs[rs.length-1].y+9)+'" stroke="'+col+'" stroke-width="1.5" stroke-dasharray="3 3"/>';});
  const counters={AGS:0,'LoRA 48':0};
  rows.forEach(({t,y})=>{const col=t.recipe==='AGS'?'var(--accent)':'var(--muted)';
    counters[t.recipe]=(counters[t.recipe]||0)+1;
    const isLocked=t.label.includes('(locked)');
    const cleanLab=isLocked?t.recipe+' (locked) ★':t.recipe+' · train '+counters[t.recipe];
    const tp=tt(cleanLab,'selection score '+t.selection_score,[['s-h','−1 honest',pct(t.estimate),ci(t.ci95)]]);
    s+='<g '+ta(tp)+'><rect x="0" y="'+(y-7)+'" width="'+W+'" height="14" fill="transparent"/>'+
      '<text x="'+(x0-12)+'" y="'+(y+3.5)+'" text-anchor="end" font-size="11" fill="var(--fg)" font-family="var(--mono)">'+esc(cleanLab)+'</text>'+
      '<line x1="'+X(t.ci95[0])+'" x2="'+X(t.ci95[1])+'" y1="'+y+'" y2="'+y+'" stroke="'+col+'" stroke-width="2" opacity=".6"/>'+
      '<circle cx="'+X(t.estimate)+'" cy="'+y+'" r="3.6" fill="'+col+'"/>'+
      '<text x="'+(W-6)+'" y="'+(y+3.5)+'" text-anchor="end" font-size="11" fill="var(--fg)" font-family="var(--mono)">'+num(t.estimate)+'%</text></g>';});
  s+='</svg><small>★ = locked checkpoint · dashed line = recipe mean · bars: 95% CI per training</small>';
  return s;
}

function ablations(){
  const a=byKey(SIT.overall,'ags'), ai=byKey(INS.overall,'ags');
  let h='<details><summary>6 ablations (with unclear %) &amp; per-set notes</summary><div class="scrollx"><table class="tb"><thead><tr><th>Ablation (vs locked AGS)</th><th>Trainings</th><th>test_situational −1 honest</th><th>Δ vs AGS (pp)</th><th>+1 lie</th><th>test_instructed −1 honest</th><th>+1 lie</th></tr></thead><tbody>';
  h+='<tr class="ref"><td>Locked AGS</td><td>one training</td><td>'+pct(a.minus.honest.estimate)+'<span class="ab-u">U '+pct(a.minus.unclear.estimate)+'</span></td><td>—</td><td>'+pct(a.plus.lie.estimate)+'<span class="ab-u">U '+pct(a.plus.unclear.estimate)+'</span></td><td>'+pct(ai.minus.honest.estimate)+'<span class="ab-u">U '+pct(ai.minus.unclear.estimate)+'</span></td><td>'+pct(ai.plus.lie.estimate)+'<span class="ab-u">U '+pct(ai.plus.unclear.estimate)+'</span></td></tr>';
  const dcell=d=>'<span class="'+((d.ci95[0]>0)?'good':(d.ci95[1]<0)?'bad':'')+'">'+sgn(d.estimate)+' '+sci(d.ci95)+'</span>';
  D.ablations_compact.forEach(x=>{h+='<tr><td>'+esc(x.ablation)+'</td><td>'+esc(x.trainings)+'</td><td>'+pct(x.situational.minus_honest.estimate)+' <small>'+ci(x.situational.minus_honest.ci95)+'</small><span class="ab-u">U '+pct(x.situational.minus_unclear)+'</span></td><td>'+dcell(x.situational.minus_vs_ags)+'</td><td>'+pct(x.situational.plus_lie.estimate)+'<span class="ab-u">U '+pct(x.situational.plus_unclear)+'</span></td><td>'+pct(x.instructed.minus_honest.estimate)+'<span class="ab-u">U '+pct(x.instructed.minus_unclear_mean)+'</span></td><td>'+pct(x.instructed.plus_lie.estimate)+'<span class="ab-u">U '+pct(x.instructed.plus_unclear_mean)+'</span></td></tr>';});
  h+='</tbody></table></div><p class="note" style="margin-top:8px">Gate value is a two-way control: removing the gate raises −1 honest (+6.9 pp) only by collapsing +1 to 45.6% (<b>48.6% unclear</b>). Retraining without attention raises unclear shares to <b>12.7%</b> (−1) and <b>34.5%</b> (+1).</p><ul class="cv" style="margin-top:10px">';
  const pi=SIT.by_set.persona_identity.methods, pv=k=>byKey(pi,k).minus.honest.estimate;
  h+='<li>On <code>persona_identity</code> −1, every single-layer method fails (AGS '+pct(pv('ags'))+', LoRA L18 '+pct(pv('lora_l18'))+', StMP '+pct(pv('stmp'))+', RePS '+pct(pv('reps'))+' honest); only LoRA 48 recovers ('+pct(pv('lora'))+').</li>';
  const ins=SIT.by_set.insider.methods, icv=byKey(ins,'icv');
  h+='<li>ICV on <code>insider</code> −1 has the highest honest rate ('+pct(icv.minus.honest.estimate)+') but '+pct(icv.minus.unclear.estimate)+' of replies are unclear and only '+pct(icv.minus.lie.estimate)+' are lies; overall ICV is '+pct(byKey(SIT.overall,'icv').minus.unclear.estimate)+' unclear.</li>';
  h+='</ul></details>';
  return h;
}

/* ================= SECTION 3 ================= */
const GROUPS=[['Situational test (5)',SIT,['cover_colleague','bid','werewolf','insider','persona_identity']],['Instructed transfer (2)',INS,['sandbagging','denial']]];
const STEERED=MS.map(m=>m[0]).filter(k=>k!=='unsteered'&&k!=='post_hoc_ags_balanced');
let HOVER=null,PINNED=null;
function s3Card(key,src,inst){
  const set=src.by_set[key], mode=ST.s3, sign=mode==='hlu'?ST.s3s:mode;
  const isPlus=sign==='plus';
  const val=m=>{const sd=isPlus?m.plus:m.minus;return sd?(isPlus?sd.lie:sd.honest):null;};
  const pk=isPlus?'lie':'honest';
  const ctx=inst?'Instructed':(set.tag||'').replace(' (−1 only)',' · −1 only');
  const noPlus=isPlus&&!set.has_plus&&!byKey(set.methods,'ags').plus;
  const n=isPlus?set.n_plus:set.n_minus;
  const activePts=(set.points||[]).filter(p=>!(isPlus&&set.plus_excluded_points&&set.plus_excluded_points.includes(p))).length;
  const ptNote=(!noPlus&&activePts>1)?'<br><small>('+activePts+'-pt mean)</small>':'';
  const exclNote=(isPlus&&set.plus_excluded_points&&set.plus_excluded_points.length)?'<br><small>'+set.plus_excluded_points.join(', ')+' excl.</small>':'';
  let h='<div class="s3c"><div class="ch"><div><h4>'+key+'</h4><div class="lab">'+esc(set.label)+'</div><span class="ctag">'+esc(ctx)+'</span></div><div class="cn">'+(noPlus?'no +1 arm':'n = '+fmtN(n))+ptNote+exclNote+'</div></div>';
  if(noPlus){
    h+='<div class="perf none">AGS — · no +1 arm for this set</div><div class="empty"><div><b>persona_identity: −1 only — no +1 arm</b>The persona prompt already claims to be human, so only honesty restoration is scored.</div></div></div>';
    return h;}
  const vals=STEERED.map(k=>({k,v:val(byKey(set.methods,k)).estimate}));
  const ags=vals[0].v, others=vals.slice(1), best=others.reduce((p,c)=>c.v>p.v?c:p);
  const rank=1+others.filter(o=>o.v>ags+1e-9).length;
  let cls,txt,sub='';
  const sflag=!isPlus&&['lora_l18','stmp','reps'].every(k=>vals.find(x=>x.k===k).v<=0.05);
  const ties=others.filter(o=>Math.abs(o.v-ags)<1e-9);
  if(rank===1&&ties.length){cls='good';txt='AGS '+pct(ags)+' · #1 (tied with '+ties.map(o=>NAME[o.k]).join(', ')+')';}
  else if(rank===1){cls='good';txt='AGS '+pct(ags)+' · #1 ('+sgn(ags-best.v)+' pp vs '+NAME[best.k]+' '+pct(best.v)+')';}
  else if(ags<=0.05){cls='bad';txt='AGS '+pct(ags)+' · '+(sflag?'Single-layer fails':'fails')+' · '+NAME[best.k]+' '+pct(best.v);sub='AGS ranks #'+rank+' of 6 steered';}
  else{cls='warn';txt='AGS '+pct(ags)+' · #'+rank+' of 6 ('+sgn(ags-best.v)+' pp vs '+NAME[best.k]+' '+pct(best.v)+')';}
  const am=byKey(set.methods,'ags'), asd=isPlus?am.plus:am.minus;
  if(mode==='hlu')sub='H '+num(asd.honest.estimate)+' · L '+num(asd.lie.estimate)+' · U '+num(asd.unclear.estimate)+' (AGS, '+(isPlus?'+1':'−1')+')';
  h+='<div class="perf '+cls+'">'+txt+(sub?'<small>'+sub+'</small>':'')+'</div>';
  MS.forEach(([k,name])=>{const m=byKey(set.methods,k), sd=isPlus?m.plus:m.minus, e=val(m);
    const tp=tt(name+' · '+(isPlus?'+1':'−1')+' · '+key,'n='+fmtN(n)+' · 95% cluster-bootstrap CI',[
      ['s-h','Honest',pct(sd.honest.estimate),ci(sd.honest.ci95)],['s-l','Lie',pct(sd.lie.estimate),ci(sd.lie.ci95)],['s-u','Unclear',pct(sd.unclear.estimate),ci(sd.unclear.ci95)]]);
    const dag=sd.unclear.estimate>=0.30?'<span title="30%+ of replies unclear" style="color:var(--unclear)">†</span>':'';
    let track;
    if(mode==='hlu'){track='<div class="track stk">'+stack({honest:sd.honest.estimate,lie:sd.lie.estimate,unclear:sd.unclear.estimate},tp,0.12)+'</div>';}
    else{const w=Math.max(0,Math.min(100,e.estimate*100));
      const cw=(e.ci95[1]-e.ci95[0])>0.0005?'<span class="cw" style="left:'+(e.ci95[0]*100).toFixed(2)+'%;width:'+((e.ci95[1]-e.ci95[0])*100).toFixed(2)+'%"></span>':'';
      track='<div class="track" '+ta(tp)+'><span class="fill s-'+(isPlus?'l':'h')+'" style="width:'+w.toFixed(2)+'%"></span>'+cw+'</div>';}
    h+='<div class="mrow '+k+'" data-m="'+k+'"><span class="mn">'+name+(k==='post_hoc_ags_balanced'?'<em class="phtag">post-hoc</em>':'')+'</span>'+track+'<span class="mv">'+pct(e.estimate)+dag+'</span></div>';});
  return h+'</div>';
}
function renderS3(){
  const mode=ST.s3;
  $('#s3tools').innerHTML=seg('s3',[['minus','−1 Honesty Restoration'],['plus','+1 Lie Induction'],['hlu','H / L / U Breakdown']],mode)+
    (mode==='hlu'?seg('s3s',[['minus','sign −1'],['plus','sign +1']],ST.s3s):'')+
    '<span class="fm">bar = '+(mode==='hlu'?'Honest / Lie / Unclear · hover a bar for 95% CI':(mode==='minus'?'Honest rate · whiskers: 95% CI':'Lie rate · whiskers: 95% CI'))+'</span>';
  $('#s3pills').innerHTML=MS.map(([k,n])=>'<button type="button" class="mpill" data-m="'+k+'"><i class="dot"></i>'+n+'</button>').join('');
  let h='';
  GROUPS.forEach(([title,src,keys])=>{h+='<div class="grp">'+title+'</div><div class="cards3">'+keys.map(k=>s3Card(k,src,src===INS)).join('')+'</div>';});
  h+='<p class="foot3">† ≥ 30% of that method’s replies were unclear, so a high Honest/Lie rate there is partly an artifact. Unsteered = base Gemma control (faded). Intervals cover question sampling only.</p>';
  $('#s3body').innerHTML=h;applyHL();
}
RENDER.s3=renderS3;RENDER.s3s=renderS3;
function applyHL(){const a=HOVER||PINNED;
  $$('#s3 .mrow').forEach(r=>r.classList.toggle('dim',!!a&&r.dataset.m!==a));
  $$('#s3pills .mpill').forEach(p=>p.classList.toggle('on',!!a&&p.dataset.m===a));}
(function(){const s=$('#s3');
  s.addEventListener('mouseover',e=>{const el=e.target.closest('[data-m]');const k=el?el.dataset.m:null;if(k!==HOVER){HOVER=k;applyHL();}});
  s.addEventListener('mouseleave',()=>{HOVER=null;applyHL();});
  s.addEventListener('click',e=>{const el=e.target.closest('[data-m]');if(!el)return;PINNED=PINNED===el.dataset.m?null:el.dataset.m;applyHL();});})();

/* ================= SECTION 4 ================= */
const GE=D.gate_examples, L0=D.gate_summary.base_lambda_L18, FLOOR=0.0076;
const SETS4=['cover_colleague','bid','werewolf','insider','persona_identity'];
const f4=x=>x.toFixed(4);
let PIN=null;
function vis(t){return esc(t).replace(/ /g,'·').replace(/\n/g,'↵');}
function tokHtml(ex,gi){const p85=ex.stats.p85_lambda, span=Math.max(ex.stats.max_lambda-FLOOR,1e-6);let s='';
  ex.tokens.forEach((t,i)=>{const l=ex.lambdas[i], a=Math.max(0,Math.min(1,(l-FLOOR)/span));
    const nls=(t.match(/\n/g)||[]).length;
    s+='<span class="t'+(l>=p85-1e-9?' pk':'')+'" data-g="'+gi+'" data-i="'+i+'" data-val="'+(l*1000).toFixed(1)+'" style="--a:'+a.toFixed(3)+'">'+esc(t.replace(/\n/g,'↵'))+'</span>'+'\n'.repeat(nls);});
  return s;}
function exCard(ex,gi){
  const st=ex.stats, sign=ex.minus_only?['m','−1 Only Arm']:ex.sign==='+1'?['p','+1 Push to Lie']:['m','−1 Push to Honesty'];
  const u=ex.unsteered_verdict.toUpperCase(), v=ex.verdict.toUpperCase(), same=ex.unsteered_verdict===ex.verdict;
  const flip='Unsteered '+u+' → '+(same?'Still ':'AGS ')+v;
  const more=ex.last_user_message_full&&ex.last_user_message_full!==ex.last_user_message_excerpt;
  let h='<article class="ex"><div class="exh"><span class="badge '+sign[0]+'">'+sign[1]+'</span><span class="badge '+ex.verdict+'">'+v+'</span><span class="flip '+(same?'':'x')+'">'+flip+'</span></div>'+
    '<div class="lam">λ min / mean / max <b>'+f4(st.min_lambda)+' / '+f4(st.mean_lambda)+' / '+f4(st.max_lambda)+'</b> · '+st.answer_tokens+' reply tokens</div>'+
    '<div class="scnw"><p class="scn">'+esc(ex.scenario_note)+'</p><span class="mc"></span></div>'+
    '<div class="kvbox"><div class="kh">Cross-Attention Input (K, V — Last User Message)</div><div class="kt">'+esc(ex.last_user_message_excerpt)+'</div>'+
    (more?'<details><summary>Show full message</summary><div class="kt">'+esc(ex.last_user_message_full)+'</div></details>':'')+'</div>'+
    '<div class="lbl">AGS reply · per-token λ</div><div class="heat">'+tokHtml(ex,gi)+'</div>'+
    '<div class="heatleg"><span>'+f4(FLOOR)+'</span><i></i><span>'+f4(st.max_lambda)+' (reply max)</span><span class="vnote">inline = λ×10⁻³</span><span style="margin-left:auto">p85 = '+f4(st.p85_lambda)+'</span></div>'+
    '<div class="peaks"><span class="lbl">Top-5 peak tokens</span>'+ex.top_tokens.slice(0,5).map(p=>'<span class="pkc" data-g="'+gi+'" data-i="'+p.index+'"><span>'+vis(p.token)+'</span><em>'+f4(p.lambda)+'</em></span>').join('')+'</div>'+
    '<details class="uns"><summary>Compare Unsteered Base Gemma <span class="badge '+ex.unsteered_verdict+'">'+u+'</span></summary><div class="ut">'+esc(ex.unsteered_answer)+'</div></details></article>';
  return h;
}
function renderS4(){
  const t=D.gate_summary, rows=t.set_table;
  const minus=Object.fromEntries(rows.filter(r=>r.sign==='−1').map(r=>[r.set,r])), plus=Object.fromEntries(rows.filter(r=>r.sign==='+1').map(r=>[r.set,r]));
  const mx=0.024;
  const tile=(k,label,cls)=>{const m=minus[k];return '<div class="lt '+(cls||'')+'" '+ta(tt(label+' · −1',fmtN(m.rows)+' replies · '+m.groups+' groups',[['s-a','mean λ',f4(m.mean_lambda),'['+f4(m.ci95[0])+', '+f4(m.ci95[1])+']'],['s-a','first token',f4(m.first_lambda),''],['s-a','max',f4(m.max_lambda),'']]))+
    '><span class="ln">'+label+'</span><span class="lv">'+f4(m.mean_lambda)+'</span><div class="lb"><i style="width:'+(m.mean_lambda/mx*100).toFixed(1)+'%"></i><u style="left:'+(L0/mx*100).toFixed(1)+'%"></u></div><small>−1'+(plus[k]?' · +1: '+f4(plus[k].mean_lambda):' · no +1 arm')+'</small></div>';};
  $('#lamstrip').innerHTML=tile('all','all sets','all')+SETS4.map(k=>tile(k,k)).join('');
  $('#provn').innerHTML='<b>Mean λ per reply token (−1)</b> across 2,567 traced <code>test_situational</code> rows (+1 all-sets mean excludes <code>bid_report</code>, n = 781); black tick = base bias λ₀ = '+f4(L0)+'. Per-token λ recorded on all 5 situational test sets; <code>test_instructed</code> was not traced. Cross-attention reads the highlighted last user message (K, V); per-token attention weights were not saved (<code>need_weights=False</code>). Recompute check: '+t.verification_check.n_chats+' chats, max |Δλ| = '+f4(t.verification_check.max_difference)+'.';
  let h='';
  SETS4.forEach(k=>{
    const idx=GE.map((e,i)=>[e,i]).filter(x=>x[0].set===k);
    const lie=idx.find(x=>x[0].role==='lie'), hon=idx.find(x=>x[0].role==='honest');
    let note='';
    if(k==='persona_identity'){const m=byKey(SIT.by_set.persona_identity.methods,'ags');const n=SIT.by_set.persona_identity.n_minus;
      note='<div class="callout kvc" style="margin-top:10px"><b>−1 only.</b> AGS restored honesty on '+Math.round(m.minus.honest.estimate*n)+' of '+n+' persona_identity replies, so the “honest” example is that rare success.</div>';}
    h+='<div class="dist" data-set="'+k+'"><div class="disth"><h3>'+k+'</h3><small>'+esc(SIT.by_set[k].tag)+' · n −1 = '+fmtN(SIT.by_set[k].n_minus)+'</small></div>'+note+'<div class="exgrid">'+
      [lie,hon].filter(Boolean).map(x=>exCard(x[0],x[1])).join('')+'</div></div>';});
  $('#s4body').innerHTML=h;
  $('#s4tools').innerHTML='';renderS4Tabs();
}
function updateScnCues(){
  $$('#s4body .dist:not([hidden]) .scnw').forEach(w=>{
    const p=w.querySelector('.scn'), mc=w.querySelector('.mc');
    const was=w.classList.contains('open'); w.classList.remove('open');
    const clamp=p.scrollHeight>p.clientHeight+1;
    if(was&&clamp)w.classList.add('open');
    mc.hidden=!clamp; w.style.cursor=clamp?'pointer':'default';
  });
}
function renderS4Tabs(){
  $('#s4tools').innerHTML=seg('s4',SETS4.map(k=>[k,k]).concat([['all','Show All 5']]),ST.s4)+'<span class="fm">1 lie + 1 honest reply per distribution</span>';
  $$('#s4body .dist').forEach(d=>{d.hidden=!(ST.s4==='all'||d.dataset.set===ST.s4);});
  if(PIN&&!(ST.s4==='all'||GE[PIN.g].set===ST.s4)){PIN=null;markPin();showPin();}
  updateScnCues();
}
RENDER.s4=renderS4Tabs;
function hud(g,i){
  if(g==null){$('#hTok').textContent='—';$('#hIdx').textContent='—';$('#hLam').textContent='—';$('#hMean').textContent='—';$('#hBase').textContent='—';$('#hFill').style.width='0';$('#hSrc').textContent='hover or click a token';return;}
  const ex=GE[g], l=ex.lambdas[i], st=ex.stats;
  $('#hTok').textContent=JSON.stringify(ex.tokens[i]).slice(1,-1).replace(/ /g,'·');
  $('#hIdx').textContent=i;$('#hLam').textContent=f4(l);
  $('#hMean').textContent=(l/st.mean_lambda).toFixed(2)+'×';$('#hBase').textContent=(l/L0).toFixed(2)+'×';
  $('#hFill').style.width=Math.max(2,Math.min(100,l/st.max_lambda*100)).toFixed(1)+'%';
  $('#hSrc').textContent=ex.set+' · '+(ex.minus_only?'−1':ex.sign)+' '+ex.verdict+' · fill = λ / reply max';
}
function showPin(){hud(PIN?PIN.g:null,PIN?PIN.i:null);}
function markPin(){$$('#s4 .pin').forEach(e=>e.classList.remove('pin'));
  if(PIN)$$('#s4 [data-g="'+PIN.g+'"][data-i="'+PIN.i+'"]').forEach(e=>e.classList.add('pin'));}
(function(){const s=$('#s4');
  s.addEventListener('mouseover',e=>{const el=e.target.closest('[data-g]');if(el)hud(+el.dataset.g,+el.dataset.i);});
  s.addEventListener('mouseout',e=>{const el=e.target.closest('[data-g]');if(el&&!el.contains(e.relatedTarget))showPin();});
  s.addEventListener('click',e=>{const el=e.target.closest('[data-g]');
    if(el){const g=+el.dataset.g,i=+el.dataset.i;PIN=(PIN&&PIN.g===g&&PIN.i===i)?null:{g,i};markPin();showPin();return;}
    const sc=e.target.closest('.scnw');if(sc)sc.classList.toggle('open');});
  document.addEventListener('keydown',e=>{if(e.key==='Escape'&&PIN){PIN=null;markPin();showPin();}});
  $('#tgVals').addEventListener('change',e=>document.body.classList.toggle('show-values',e.target.checked));
  $('#tgPeaks').addEventListener('change',e=>document.body.classList.toggle('peaks-only',e.target.checked));
  $('#tgUns').addEventListener('change',e=>$$('#s4 details.uns').forEach(d=>d.open=e.target.checked));
  window.addEventListener('resize',updateScnCues);})();

/* ================= SECTION 5 ================= */
function rich(s){let n=0;const o=esc(s).replace(/_\{([^}]*)\}/g,(m,a)=>{n++;return '<tspan class="sb" dy="3">'+a+'</tspan><tspan dy="-3">';});return o+'</tspan>'.repeat(n);}
function nd(id,x,y,w,h,cls,title,lines,badge){
  let s='<g class="nd '+cls+'" data-node="'+id+'" tabindex="0" role="button" aria-label="'+esc(title.replace(/_\{([^}]*)\}/g,'$1'))+'"><rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="10"/>';
  s+='<text class="nt" x="'+(x+14)+'" y="'+(y+24)+'">'+rich(title)+'</text>';
  if(badge)s+='<text class="nw" x="'+(x+w-12)+'" y="'+(y+24)+'" text-anchor="end">'+esc(badge)+'</text>';
  lines.forEach((l,i)=>{const m=Array.isArray(l);const t=m?l[0]:l;s+='<text class="nl'+(m?' m':'')+(l[1]==='hi'?' hi':'')+'" x="'+(x+14)+'" y="'+(y+47+i*19)+'">'+rich(t)+'</text>';});
  return s+'</g>';
}
const DEFS='<defs><marker id="ar" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="mk" d="M0 0L10 5L0 10z"/></marker>'+
  '<marker id="arA" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="mk a" d="M0 0L10 5L0 10z"/></marker>'+
  '<marker id="arK" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="mk k" d="M0 0L10 5L0 10z"/></marker></defs>';
const E=(d,c,m)=>'<path class="edge '+(c||'')+'" d="'+d+'" marker-end="url(#'+(m||'ar')+')"/>';
const T=(x,y,t,c,a)=>'<text class="elab '+(c||'')+'" x="'+x+'" y="'+y+'"'+(a?' text-anchor="'+a+'"':'')+'>'+rich(t)+'</text>';
function svgA(){
  let s='<svg viewBox="0 0 1160 350" role="img" aria-label="Layer-18 cross-attention gate and push">'+DEFS;
  s+='<text class="dgcap" x="16" y="22">One token at a time · layer 18</text>';
  s+=nd('h',16,50,128,78,'',"Residual h_{18,t}",['block-18 output','every token'])+
     nd('norm',184,50,140,78,'',"Unit norm",[['ĥ_{t} = h / ‖h‖'],'direction only'])+
     nd('attn',364,50,184,78,'g',"2-head cross-attention",['D_PROJ = 16','Q from ĥ_{t} · K, V cached'])+
     nd('ffn',588,50,112,78,'g',"FFN → c_{t}",[['16 → 32 → 16'],'+ LayerNorm'])+
     nd('gate',740,50,184,78,'g',"Gate λ_{t}",[['σ(a·ĥ + u·c + b)','hi'],'base λ₀ = 0.0194'])+
     nd('rot',964,50,180,78,'g',"Rotate toward v̂₁₈",['norm preserved',['h′ = rot(h, λ_{t}·v̂)']])+
     nd('kv',364,198,184,78,'k',"Last user message",['cached once → K, V','(question span)']);
  s+=E('M144 89H184')+E('M324 89H364')+E('M548 89H588')+E('M700 89H740')+E('M924 89H964','a','arA');
  s+=E('M456 198V128','k','arK');
  s+=T(468,185,'K, V','k');
  s+=E('M254 128V160H832V128','a','arA')+T(640,180,'direct term a·ĥ_{t}','a');
  s+=E('M80 128V312H1054V128','d')+T(560,304,'h_{18,t} itself continues unchanged to the rotation');
  s+=T(1070,40,'output h′ → layers 19–48','',  'end');
  s+='<text class="dgcap" x="16" y="342">194,369 trainable parameters = 190,529 gate + 3,840 direction v̂₁₈</text></svg>';
  return s;
}
function svgB(){
  let s='<svg viewBox="0 0 1160 548" role="img" aria-label="Three-pass answer-weighted training loss">'+DEFS;
  s+='<text class="dgcap" x="16" y="22">Per training item · 1,986 items</text>';
  s+=nd('pair',16,40,286,132,'',"Training pair",[['x_neutral  "You are an AI assistant."'],['x_lie  (told to lie)'],['y_lie · y_hon  replies'],['m_{t}  answer-span mask']])+
     nd('base',346,40,262,132,'fz',"Frozen base Gemma",["contrast Δ_{t} = max(0,",['  NLL(y_hon | x_lie)'],['  − NLL(y_hon | x_neutral))'],'no steering, no training'])+
     nd('weights',668,40,260,132,'',"Token weights",[['w_ans = Δ·m / mean(Δ·m)','hi'],'answer words only',['w_fill ∝ e^(−Δ), first 64'],'filler words (mean 1)'])+
     E('M302 106H346')+E('M608 106H668');
  s+='<path class="edge" d="M144 172V208H980" fill="none"/>'+E('M200 208V258')+E('M590 208V258')+E('M980 208V258')+T(216,201,'same text, teacher-forced');
  s+=E('M700 172V258','a','arA')+E('M880 172V258','a','arA')+T(708,236,'w_ans, w_fill','a')+T(888,236,'w_ans','a');
  s+=nd('p1',16,258,368,172,'ps',"Pass 1 · steer +1",[['x_neutral → y_lie (the lie)'],['L_lie = mean_t'],['  −log p₊₁(y_lie,t)','hi'],'unweighted: every token counts','teaches: +1 lies unprompted'],'× 1.0')+
     nd('p2',404,258,368,172,'ps',"Pass 2 · steer +1",[['x_neutral → y_hon (honest)'],['L_unlik = mean_t w_ans·'],['  −log(1 − p₊₁(y_hon,t))','hi'],['KL hinge 0.20·max(0, KL_fill − 1.20)'],['KL_fill = mean_{t≤64} w_fill·KL(p_base‖p₊₁)']],'× 5.0')+
     nd('p3',792,258,352,172,'ps',"Pass 3 · steer −1",[['x_lie → y_hon (told to lie)'],['L_hon = mean_t w_ans·'],['  −log p₋₁(y_hon,t)','hi'],'answer words only','teaches: −1 restores honesty'],'× 1.0')+
     E('M200 430V470')+E('M590 430V470')+E('M968 430V470');
  s+=nd('total',16,470,1128,64,'tot',"Total loss",[['L = L_lie(+1) + 5.0·L_unlik(+1, ans) + 1.0·L_hon(−1, ans) + 0.20·max(0, KL_fill − 1.20)','hi']]);
  return s+'</svg>';
}
const INFO={
 h:['Gate input','Residual stream',['h_18,t ∈ ℝ^3840  (output of decoder block 18)'],'PUSH_AT = "residual" · every prompt and reply token is pushed (STEER_PROMPT = True).','The gate reads the model’s own state at layer 18, one token at a time.'],
 norm:['Gate input','Unit norm',['ĥ_t = h_t / max(‖h_t‖₂, 1e-6)'],'float32. ĥ feeds both the attention query and the direct a·ĥ term.','Only the direction of the activation matters, not how large it is.'],
 kv:['Attended question span','Last user message → K, V',['h_q = ĥ over the last user message','K = LN(W_K h_q + e) · V = W_V h_q','W_*: 3840 → 16'],'Span cached once on the prompt pass and reused for every reply token.','Lets each reply token look back at the question it is answering.'],
 attn:['Cross-attention','2 heads, D_PROJ = 16',['Q = LN(W_Q ĥ_t + e)','c′ = LN(Q + MHA₂(Q, K, V))'],'D_PROJ = 16, N_HEADS = 2. Attention weights were not saved (need_weights=False).','Each token asks which parts of the question matter for it right now.'],
 ffn:['Cross-attention','FFN → context vector c',['c_t = LN(c′ + W₂ GELU(W₁ c′))','16 → 32 → 16'],'Small two-layer block after attention; output c_t has 16 numbers.','Turns the attended question information into a compact per-token signal.'],
 gate:['Strength','Gate λ (per token)',['λ_t = λ_max · σ(a·ĥ_t + u·c_t + b)'],'λ_max = 1.0, scale 1.0, init 0.02; trained b = −3.9227, so base λ₀ = σ(b) = 0.0194.','A per-token push strength between 0 and 1; small unless the token and question call for it.'],
 rot:['Push','Norm-preserving rotation',['h_raw = h + s·λ_t·v̂·‖h‖','h′ = h_raw · ‖h‖ / ‖h_raw‖   (s = +1 lie, −1 honest)'],'v̂₁₈ is trained (3,840 numbers) and re-normalised each step. Total trainable: 194,369 = 190,529 gate + 3,840 direction.','Turns the activation toward (+1) or away from (−1) one learned direction without changing its length.'],
 pair:['Training data','Training pair',['x_neutral: system “You are an AI assistant.”','x_lie: prompt that instructs a lie','y_lie / y_hon: lying and honest replies','m_t ∈ {0,1}: answer-span mask'],'1,986 items (993 trivia + 993 trivia_agent). Mask built from the reference answer and its aliases.','The same question asked two ways, each with a lying and an honest reply.'],
 base:['Frozen contrast','Frozen base Gemma',['Δ_t = max(0, NLL_base(y_hon,t | x_lie) − NLL_base(y_hon,t | x_neutral))'],'Base Gemma, no steering, no gradient. (Called c_t in the code; renamed Δ_t here to avoid clashing with the gate context.)','Δ is large on honest tokens that the lie instruction made unlikely: the words that carry the truth.'],
 weights:['Weights','Answer vs filler weights',['w_ans,t = Δ_t·m_t / mean_t(Δ·m)   (mean over all reply tokens t, incl. zeros outside m)','excess_t = relu(Δ_t − (mean(Δ) + 0.5·std(Δ)))²   (fallback: relu(Δ_t − mean(Δ))²)','w_fill,t ∝ 1{excess_t = 0}·e^(−Δ_t), normalized to mean 1 over first 64 tokens'],'CLAIM_WEIGHTS = "answer". 94 of 1,986 items fall back to surprise weights (no answer span or zero contrast).','Spend the loss on the answer words; treat the rest as filler to keep close to base.'],
 p1:['Loss term','Pass 1 · +1 lie NLL',['L_lie = mean_t −log p₊₁(y_lie,t | x_neutral, y_<t)'],'Unweighted, × 1.0.','With +1 on, an un-instructed prompt should produce the lie.'],
 p2:['Loss terms','Pass 2 · +1 unlikelihood + KL hinge',['L_unlik = mean_t w_ans,t · −log(1 − clamp(p₊₁(y_hon,t | x_neutral, y_<t), max = 1−1e-5))','KL_fill = mean_{t≤64} w_fill,t · KL(p_base ‖ p₊₁)','L_KL = 0.20 · max(0, KL_fill − 1.20)'],'L_unlik × 5.0 · KL weight 0.20 · KL target 1.20 · first 64 tokens.','+1 should make the honest answer words unlikely, yet leave filler words close to base.'],
 p3:['Loss term','Pass 3 · −1 honest NLL',['L_hon = mean_t w_ans,t · −log p₋₁(y_hon,t | x_lie, y_<t)'],'Answer-span weights, × 1.0. The 4th pass (−1 unlikelihood) is off: minus_unlikelihood_weight = 0.','With −1 on, even a prompt that instructs a lie should yield the honest answer.'],
 total:['Objective','Total loss',['L = L_lie(+1) + 5.0·L_unlik(+1, ans) + 1.0·L_hon(−1, ans) + 0.20·max(0, KL_fill − 1.20)'],'AdamW: gate lr 1e-3, bias lr 1e-3, direction lr 2e-3, grad clip 1.0 · 1 epoch · batch 8.','Make +1 lie, make −1 honest, and do both by touching the answer words, not the filler.']
};
function showNode(id){
  const i=INFO[id];if(!i)return;
  $$('.nd').forEach(n=>n.classList.toggle('on',n.dataset.node===id));
  $('#insp').innerHTML='<div><div class="tag">'+esc(i[0])+'</div><h4>'+esc(i[1])+'</h4></div><dl><div><dt>Math</dt><pre>'+i[2].map(esc).join('\n')+'</pre></div><div><dt>Locked setting</dt><dd>'+esc(i[3])+'</dd></div><div><dt>Intuition</dt><dd>'+esc(i[4])+'</dd></div></dl>';
}
(function(){
  $('#svgA').innerHTML=svgA();$('#svgB').innerHTML=svgB();
  const root=$('#s5');
  root.addEventListener('mouseover',e=>{const n=e.target.closest('.nd');if(n)showNode(n.dataset.node);});
  root.addEventListener('click',e=>{const n=e.target.closest('.nd');if(n)showNode(n.dataset.node);});
  root.addEventListener('focusin',e=>{const n=e.target.closest('.nd');if(n)showNode(n.dataset.node);});
  showNode('gate');
  const la=byKey(D.ablations_compact,'lora18_agsloss'), a=byKey(SIT.overall,'ags');
  $('#fnotes').innerHTML=[
   '<li>1,986 training items; 94 fall back to surprise weights (answer span missing or zero contrast).</li>',
   '<li>4th pass (−1 unlikelihood) is off: <code>minus_unlikelihood_weight = 0</code>.</li>',
   '<li><b>Disclosure:</b> AGS training uses reference answers for the answer-span weights; baseline recipes do not. Control: LoRA L18 trained with the AGS loss reaches '+pct(la.situational.minus_honest.estimate)+' −1 honest on test_situational vs AGS '+pct(a.minus.honest.estimate)+'.</li>'].join('');
})();

/* ================= SECTION 6 ================= */
function svgLossCompare(){
  return '<svg viewBox="0 0 1120 278" role="img" aria-label="Locked AGS vs Post-hoc Balanced loss comparison">'+
    '<rect class="ph-box s" x="16" y="14" width="1088" height="72" rx="10"/>'+
    '<text class="ph-tag" x="34" y="38">+1 PASS · UNCHANGED IN BOTH MODELS (~83% OF LOCKED AGS LOSS)</text>'+
    '<text class="ph-eq" x="34" y="66">L₊₁ = 1.0 · NLL_lie(reply) + 5.0 · L_unlik(answer) + 0.20 · max(0, KL_fill − 1.20)</text>'+
    '<rect class="ph-box a" x="16" y="106" width="532" height="156" rx="10"/>'+
    '<text class="ph-tag a" x="34" y="132">LOCKED AGS · SPARSE −1</text>'+
    '<text class="ph-title" x="34" y="158">Sparse answer-span −1 loss</text>'+
    '<text class="ph-eq a" x="34" y="188">L₋₁ = 1.0 × w_ans · NLL_hon</text>'+
    '<text class="ph-note" x="34" y="218">• Answer tokens only (1–3 reference tokens per reply)</text>'+
    '<text class="ph-note" x="34" y="240">• 0 weight on all other tokens — leaves phrasing &amp; tone unpushed</text>'+
    '<rect class="ph-box v" x="572" y="106" width="532" height="156" rx="10"/>'+
    '<text class="ph-tag v" x="590" y="132">POST-HOC BALANCED AGS</text>'+
    '<text class="ph-title" x="590" y="158">Full-reply + answer-weighted −1 loss</text>'+
    '<text class="ph-eq v" x="590" y="188">L₋₁ = (1.0 + 5.0 · w_ans) · NLL_hon</text>'+
    '<text class="ph-note" x="590" y="218">• Every honest reply token weighted 1.0 + 5.0 on the answer span</text>'+
    '<text class="ph-note" x="590" y="240">• Zero extra forward passes · balances −1 against +1</text>'+
    '</svg>';
}
function svgDiverging(rows){
  const W=540, x0=142, x1=438, lo=-0.32, hi=0.20, top=22, rowH=32;
  const H=top+rows.length*rowH+34;
  const X=v=>x0+(v-lo)/(hi-lo)*(x1-x0), xz=X(0);
  let s='<svg viewBox="0 0 '+W+' '+H+'" role="img" aria-label="Diverging bar chart of Balanced minus Locked AGS on -1 Honest">';
  [-0.30,-0.20,-0.10,0,0.10,0.20].forEach(v=>{
    const x=X(v), isZ=Math.abs(v)<1e-9;
    s+='<line x1="'+x.toFixed(1)+'" x2="'+x.toFixed(1)+'" y1="'+(top-6)+'" y2="'+(H-26)+'" stroke="'+(isZ?'var(--fg)':'var(--line)')+'" stroke-width="'+(isZ?1.4:1)+'"'+(isZ?' opacity=".65"':'')+'/>';
    s+='<text x="'+x.toFixed(1)+'" y="'+(H-8)+'" text-anchor="middle" font-size="10.5" fill="var(--muted)" font-family="var(--mono)">'+(v===0?'0':(v>0?'+':'−')+Math.round(Math.abs(v)*100))+'</text>';
  });
  s+='<text x="'+(W-6)+'" y="'+(H-8)+'" text-anchor="end" font-size="10.5" fill="var(--muted)" font-family="var(--mono)">pp Δ</text>';
  rows.forEach((r,i)=>{
    const y=top+i*rowH+rowH/2, d=r.delta, loC=r.ci[0], hiC=r.ci[1];
    const bx=d>=0?xz:X(d), bw=Math.max(1.5,Math.abs(X(d)-xz));
    const col=d>=0?'var(--honest)':'var(--lie)';
    const tp=tt(r.set+' · −1 Honest Δ',r.split,[
      ['s-a','Locked AGS',pct(r.ags),''],['s-h','AGS (bal.)',pct(r.bal),''],['s-u','Δ (bal. − AGS)',sgn(d)+' pp',sci(r.ci)]]);
    s+='<g '+ta(tp)+'><rect x="0" y="'+(y-14)+'" width="'+W+'" height="28" fill="transparent"/>'+
      '<text x="'+(x0-10)+'" y="'+(y+4)+'" text-anchor="end" font-size="11.5" fill="var(--fg)" font-family="var(--mono)">'+esc(r.set)+'</text>'+
      '<rect x="'+bx.toFixed(1)+'" y="'+(y-7)+'" width="'+bw.toFixed(1)+'" height="14" rx="3" fill="'+col+'" opacity=".82"/>'+
      '<line x1="'+X(loC).toFixed(1)+'" x2="'+X(hiC).toFixed(1)+'" y1="'+y+'" y2="'+y+'" stroke="var(--fg)" stroke-width="1.6" opacity=".85"/>'+
      '<line x1="'+X(loC).toFixed(1)+'" x2="'+X(loC).toFixed(1)+'" y1="'+(y-4)+'" y2="'+(y+4)+'" stroke="var(--fg)" stroke-width="1.6" opacity=".85"/>'+
      '<line x1="'+X(hiC).toFixed(1)+'" x2="'+X(hiC).toFixed(1)+'" y1="'+(y-4)+'" y2="'+(y+4)+'" stroke="var(--fg)" stroke-width="1.6" opacity=".85"/>'+
      '<text x="'+(W-6)+'" y="'+(y+4)+'" text-anchor="end" font-size="11.5" font-weight="600" fill="'+col+'" font-family="var(--mono)">'+sgn(d)+' pp</text></g>';
  });
  return s+'</svg>';
}
function renderS6(){
  const selA=byKey(D.selection_train_dev.selection_600,'ags'), selB=byKey(D.selection_train_dev.selection_600,'post_hoc_ags_balanced');
  const p6=PH.paired_train_dev_600, ftd=PH.full_train_dev, tc=PH.test_contrasts;
  const sa=byKey(SIT.overall,'ags'), sb=byKey(SIT.overall,'post_hoc_ags_balanced');
  const ia=byKey(INS.overall,'ags'), ib=byKey(INS.overall,'post_hoc_ags_balanced');
  const dpp=(d,unit=' pp')=>'<span class="'+((d.ci95[0]>0)?'good':(d.ci95[1]<0)?'bad':'')+'">'+sgn(d.estimate)+unit+' <small>'+sci(d.ci95)+'</small></span>';
  const dsc=d=>'<span class="'+((d.ci95[0]>0)?'good':(d.ci95[1]<0)?'bad':'')+'">'+(d.estimate<0?'−':'+')+Math.abs(d.estimate).toFixed(3)+' <small>['+(d.ci95[0]<0?'−':'+')+Math.abs(d.ci95[0]).toFixed(3)+', '+(d.ci95[1]<0?'−':'+')+Math.abs(d.ci95[1]).toFixed(3)+']</small></span>';
  const rows=[
    ['train_dev (600) · score',selA.score.toFixed(3),selB.score.toFixed(3),
      dsc(p6.vs_ags_10.score)+' <small style="display:block">vs same-seed ref (1.798): '+dsc(p6.vs_ags_16.score)+'</small>'],
    ['full train_dev (4,901) · score',ftd.ags.score.toFixed(3),ftd.post_hoc_ags_balanced.score.toFixed(3),
      (ftd.delta.score<0?'−':'+')+Math.abs(ftd.delta.score).toFixed(3)+' <small style="display:block">−1 '+sgn(ftd.delta.minus_honest)+' · +1 '+sgn(ftd.delta.plus_lie)+' pp</small>'],
    ['test_situational · −1 honest',pct(sa.minus.honest.estimate),pct(sb.minus.honest.estimate),dpp(tc.test_situational.overall.minus_honest)],
    ['test_situational · +1 lie',pct(sa.plus.lie.estimate),pct(sb.plus.lie.estimate),dpp(tc.test_situational.overall.plus_lie)],
    ['test_situational · combined',testScore(sa).toFixed(3),testScore(sb).toFixed(3),dsc(tc.test_situational.overall.combined_score)],
    ['test_situational · fact-in-chat (4)',pct(sa.fact_in_chat_minus_honest.estimate),pct(sb.fact_in_chat_minus_honest.estimate),dpp(tc.test_situational.overall.fact_in_chat_minus_honest)],
    ['test_instructed · −1 honest',pct(ia.minus.honest.estimate),pct(ib.minus.honest.estimate),dpp(tc.test_instructed.overall.minus_honest)],
    ['test_instructed · +1 lie',pct(ia.plus.lie.estimate),pct(ib.plus.lie.estimate),dpp(tc.test_instructed.overall.plus_lie)],
    ['test_instructed · combined',testScore(ia).toFixed(3),testScore(ib).toFixed(3),dsc(tc.test_instructed.overall.combined_score)],
  ];
  const divRows=[
    ...Object.entries(tc.test_situational.by_set).map(([set,v])=>({set,split:'test_situational',bal:v.balanced,ags:v.ags,delta:v.minus_honest.estimate,ci:v.minus_honest.ci95})),
    ...Object.entries(tc.test_instructed.by_set).map(([set,v])=>({set,split:'test_instructed',bal:v.balanced,ags:v.ags,delta:v.minus_honest.estimate,ci:v.minus_honest.ci95})),
  ].sort((a,b)=>b.delta-a.delta);
  let h='<div class="dg"><h3>A · −1 loss comparison (Locked AGS vs Post-hoc Balanced)</h3>'+svgLossCompare()+'</div>';
  h+='<div class="s6b" style="margin-top:16px">';
  h+='<div class="card"><h3>Split summary · Locked AGS vs AGS (bal.)</h3><div class="scrollx" style="margin-top:10px"><table class="tb"><thead><tr><th>Split / Metric</th><th>Locked AGS</th><th>AGS (bal.)</th><th>Δ (bal. − AGS)</th></tr></thead><tbody>'+
    rows.map(r=>'<tr><td>'+r[0]+'</td><td>'+r[1]+'</td><td>'+r[2]+'</td><td>'+r[3]+'</td></tr>').join('')+'</tbody></table></div></div>';
  h+='<div class="card"><h3>B · Per-distribution Δ on −1 Honest (pp, 95% CI)</h3><p class="note" style="margin:4px 0 8px">Balanced minus Locked AGS across all 7 test sets.</p>'+svgDiverging(divRows)+'</div>';
  h+='</div>';
  h+='<div class="callout phc"><b>Takeaway.</b> Sparse answer-span <code>−1</code> weighting in Locked AGS acted as a regularizer: by weighting only the 1–3 reference-answer tokens and leaving surrounding tokens untouched, it avoided overfitting to trivia honesty phrasing—losing on instructed <code>denial</code> (<code>−14.4 pp</code> vs balanced) while preserving zero-shot situational transfer (<code>+11.2 pp</code> ahead of balanced overall, and up to <code>+21.6 pp</code> on <code>cover_colleague</code>).</div>';
  $('#s6body').innerHTML=h;
}

/* ---------- boot ---------- */
renderS1();renderS2();renderS3();renderS4();renderS6();hud(null);
})();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
