#!/usr/bin/env python3
"""Build the interactive CS230 Final Report Writing Dossier.

Reads `dossier_data.json` and `references.bib` from `docs/final_report/` and
writes one 100% standalone HTML file (`docs/final_report/report_dossier.html`)
mapped 1-to-1 to `docs/final_report/main.tex` with copy-ready booktabs LaTeX
tables, equation snippets, interactive charts, and persistent checklists.

Run from the repo root:
    .venv/bin/python docs/final_report/build_dossier.py
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def embed_json(data):
    """Serialize JSON safely for embedding inside an HTML <script> tag."""
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return text.replace("</", "<\\/").replace("<!--", "\\u003c!--")


def _clean_bib_value(val):
    """Strip outer braces/quotes and collapse internal whitespace."""
    val = re.sub(r"\s+", " ", val.strip())
    if (val.startswith("{") and val.endswith("}")) or (
        val.startswith('"') and val.endswith('"')
    ):
        val = val[1:-1]
    return val.strip()


def parse_bib(bib_text):
    """Parse BibTeX entries from `references.bib` preserving exact raw blocks."""
    entries = []
    # Split on top-level @type{key, ...} blocks using brace depth matching.
    i = 0
    n = len(bib_text)
    while i < n:
        at = bib_text.find("@", i)
        if at == -1:
            break
        brace = bib_text.find("{", at)
        if brace == -1:
            break
        entry_type = bib_text[at + 1 : brace].strip().lower()
        depth = 0
        end = brace
        while end < n:
            ch = bib_text[end]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
            end += 1
        raw = bib_text[at : end + 1].strip()
        inner = bib_text[brace + 1 : end]
        comma = inner.find(",")
        key = inner[:comma].strip() if comma != -1 else ""
        body = inner[comma + 1 :] if comma != -1 else ""

        fields = {}
        pos = 0
        m_len = len(body)
        while pos < m_len:
            m = re.match(r"\s*([a-zA-Z_][a-zA-Z0-9_-]*)\s*=\s*", body[pos:])
            if not m:
                pos += 1
                continue
            fname = m.group(1).lower()
            pos += m.end()
            if pos >= m_len:
                break
            if body[pos] == "{":
                d = 0
                start = pos
                while pos < m_len:
                    if body[pos] == "{":
                        d += 1
                    elif body[pos] == "}":
                        d -= 1
                        if d == 0:
                            pos += 1
                            break
                    pos += 1
                fields[fname] = _clean_bib_value(body[start:pos])
            elif body[pos] == '"':
                start = pos
                pos += 1
                while pos < m_len and body[pos] != '"':
                    if body[pos] == "\\" and pos + 1 < m_len:
                        pos += 2
                    else:
                        pos += 1
                pos += 1
                fields[fname] = _clean_bib_value(body[start:pos])
            else:
                start = pos
                while pos < m_len and body[pos] not in ",\n\r":
                    pos += 1
                fields[fname] = _clean_bib_value(body[start:pos])
            if pos < m_len and body[pos] == ",":
                pos += 1

        venue = (
            fields.get("journal")
            or fields.get("booktitle")
            or fields.get("howpublished")
            or ""
        )
        entries.append(
            {
                "type": entry_type,
                "key": key,
                "title": fields.get("title", ""),
                "author": fields.get("author", ""),
                "venue": venue,
                "year": fields.get("year", ""),
                "raw": raw,
            }
        )
        i = end + 1
    return entries


def main():
    """Load `dossier_data.json` and `references.bib`, then build `report_dossier.html`."""
    data = json.loads((HERE / "dossier_data.json").read_text(encoding="utf-8"))
    bib_text = (HERE / "references.bib").read_text(encoding="utf-8")
    data["bib_entries"] = parse_bib(bib_text)
    html = TEMPLATE.replace("__DATA__", embed_json(data))
    out = HERE / "report_dossier.html"
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out} ({len(html) / 1024:.0f} KiB, {len(data['bib_entries'])} bib entries)")


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CS230 Final Report Writing Dossier · Attention-Gated Steering</title>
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
  --shadow:0 1px 2px rgba(20,30,50,.05);color-scheme:light;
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
h1,h2,h3,h4,p{margin:0}
code,.mono{font-family:var(--mono);font-size:.9em}
button{font:inherit;color:inherit}
small{font-size:12px;color:var(--muted)}
sub{font-size:.72em;line-height:0}
a{color:var(--accent)}

/* Two-column layout */
.shell{display:grid;grid-template-columns:240px minmax(0,1fr);gap:28px;max-width:1360px;margin:0 auto;padding:18px 24px 80px;align-items:start}
aside.sidebar{position:sticky;top:18px;max-height:calc(100vh - 36px);overflow-y:auto;background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px 12px;display:flex;flex-direction:column;gap:10px;box-shadow:var(--shadow);scrollbar-width:thin}
.sb-head{padding:2px 6px 8px;border-bottom:1px solid var(--line)}
.sb-brand{font:600 15px/1.2 var(--display);color:var(--fg);text-decoration:none;display:block}
.sb-sub{font:11px var(--mono);color:var(--muted);margin-top:3px;display:block}
.sb-nav{display:flex;flex-direction:column;gap:2px}
.sb-nav a{font-size:12.5px;color:var(--muted);text-decoration:none;padding:5px 8px;border-radius:7px;display:flex;align-items:center;justify-content:space-between;gap:6px;line-height:1.3}
.sb-nav a:hover{color:var(--fg);background:var(--soft)}
.sb-nav a.on{color:var(--accent);background:var(--accent-bg);font-weight:600}
.sb-nav a.sub{padding-left:20px;font-size:12px}
.sb-foot{margin-top:auto;padding-top:10px;border-top:1px solid var(--line);display:grid;gap:7px}
.sb-prog{font:11.5px var(--mono);color:var(--muted);display:flex;justify-content:space-between;align-items:center}
.sb-prog b{color:var(--honest)}
.sb-btns{display:flex;gap:6px}
.btn-sm{border:1px solid var(--line);background:var(--soft);border-radius:8px;padding:5px 10px;font-size:12px;cursor:pointer;flex:1;text-align:center;white-space:nowrap}
.btn-sm:hover{border-color:var(--accent);color:var(--accent)}

main.workspace{max-width:1080px;min-width:0}

/* Hero */
.hero{padding:6px 0 8px}
.eyebrow{font:500 12px var(--mono);letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}
h1{font:600 36px/1.12 var(--display);margin:6px 0 8px;letter-spacing:-.01em}
.lede{font-size:16px;color:var(--muted);max-width:820px}
.chips{display:flex;flex-wrap:wrap;gap:7px;margin-top:12px}
.chip0{font:11.5px var(--mono);color:var(--muted);border:1px solid var(--line);background:var(--card);border-radius:99px;padding:3px 10px}
.legend0{display:flex;flex-wrap:wrap;gap:6px 16px;align-items:center;margin-top:14px;font-size:12.5px;color:var(--muted)}
.legend0 span{display:inline-flex;align-items:center;gap:6px}
.dot{display:inline-block;width:10px;height:10px;border-radius:3px;flex:none}
.dot.s-h{background:var(--honest)}.dot.s-l{background:var(--lie)}.dot.s-u{background:var(--unclear)}.dot.s-a{background:var(--accent)}.dot.s-k{background:var(--kv)}.dot.s-ph{background:var(--ph)}

/* Sections & Cards */
section.sec{padding-top:46px;scroll-margin-top:20px}
section.subsec{padding-top:34px;scroll-margin-top:20px}
.sh{display:flex;gap:12px;align-items:baseline;margin-bottom:14px;flex-wrap:wrap}
.sh .num{font:600 12px var(--mono);color:var(--accent);background:var(--accent-bg);border-radius:6px;padding:2px 9px}
.sh .num.ph{color:var(--ph);background:var(--ph-bg)}
.sh .num.ok{color:var(--honest);background:var(--honest-bg)}
.sh h2{font:600 24px/1.2 var(--display)}
.sh h3{font:600 19px/1.25 var(--display)}
.sh .sub{flex-basis:100%;color:var(--muted);font-size:14.5px;margin-top:-6px}
.sh-actions{margin-left:auto;display:flex;gap:8px;align-items:center}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px 20px;box-shadow:var(--shadow)}
.card + .card{margin-top:14px}
.card-hd{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;margin-bottom:12px}
.card-hd h4{font:600 15px var(--body)}
.grid2{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
.grid3{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}

/* Copy LaTeX & Code */
.copy-btn{border:1px solid var(--accent);background:var(--accent-bg);color:var(--accent);border-radius:7px;padding:4px 10px;font:600 11.5px var(--mono);cursor:pointer;white-space:nowrap;transition:background .12s,color .12s}
.copy-btn:hover{background:var(--accent);color:#fff}
.copy-btn.copied{border-color:var(--honest);background:var(--honest);color:#fff}
.copy-btn.sec{border-color:var(--line);background:var(--soft);color:var(--fg)}
.copy-btn.sec:hover{border-color:var(--accent);color:var(--accent);background:var(--accent-bg)}
pre.tex-code{margin:8px 0 0;font:12px/1.55 var(--mono);background:var(--soft);border:1px solid var(--line);border-radius:8px;padding:10px 12px;white-space:pre-wrap;overflow-wrap:anywhere;max-height:220px;overflow:auto}

/* Callouts & Banners */
.status-banner{border:1px solid color-mix(in srgb,var(--honest) 45%,transparent);border-left:4px solid var(--honest);background:var(--honest-bg);border-radius:12px;padding:14px 18px;display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:12px}
.status-banner .st-title{font:600 16px var(--display);color:var(--honest)}
.status-banner .st-sub{font-size:13.5px;color:var(--fg);margin-top:2px}
.callout{border:1px solid var(--line);border-left:3px solid var(--accent);background:var(--accent-bg);border-radius:8px;padding:10px 14px;font-size:13.5px}
.callout.kvc{border-left-color:var(--kv);background:var(--kv-bg)}
.callout.warn{border-left-color:var(--unclear);background:var(--unclear-bg)}
.callout.phc{border-left-color:var(--ph);background:var(--ph-bg)}
.callout.goodc{border-left-color:var(--honest);background:var(--honest-bg)}

/* Checklists & Page Budget */
.chk-list{display:grid;gap:8px}
.chk-item{display:flex;align-items:flex-start;gap:10px;padding:8px 11px;border:1px solid var(--line);border-radius:9px;background:var(--bg);cursor:pointer;font-size:13.5px}
.chk-item:hover{border-color:var(--accent)}
.chk-item input{margin-top:3px;accent-color:var(--honest);width:15px;height:15px;flex:none;cursor:pointer}
.chk-item.done{opacity:.72}
.chk-item.done .chk-txt{text-decoration:line-through;color:var(--muted)}
.chk-tag{margin-left:auto;font:600 11px var(--mono);color:var(--muted);background:var(--soft);padding:2px 7px;border-radius:6px;white-space:nowrap}
.budget-bar{display:flex;height:28px;border-radius:8px;overflow:hidden;border:1px solid var(--line);background:var(--soft);margin:10px 0}
.budget-seg{display:flex;align-items:center;justify-content:center;font:600 10px var(--mono);color:#fff;overflow:hidden;white-space:nowrap;padding:0 3px;border-right:1px solid rgba(255,255,255,.35);opacity:.88;transition:opacity .15s}
.budget-seg.done{opacity:1;box-shadow:inset 0 0 0 2px rgba(255,255,255,.55)}

/* Tables */
.scrollx{overflow-x:auto}
table.tb{border-collapse:collapse;width:100%;font-size:12.5px}
table.tb th,table.tb td{padding:6px 7px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap;vertical-align:middle}
table.tb th:first-child,table.tb td:first-child{text-align:left;white-space:normal}
table.tb thead th{font:600 11px/1.25 var(--mono);color:var(--muted);vertical-align:bottom;border-bottom:2px solid var(--line);white-space:normal}
table.tb tr.ref td{background:var(--accent-bg);font-weight:600}
table.tb tr.phrow td{background:var(--ph-bg)}
table.tb tr.sep-row td{text-align:left;font:600 11px var(--mono);letter-spacing:.05em;text-transform:uppercase;color:var(--muted);background:var(--soft);padding:5px 9px}
table.tb.left-cols th,table.tb.left-cols td{text-align:left;white-space:normal}
table.tb.compact th,table.tb.compact td{padding:5px 6px;font-size:12px}
table.tb.compact td{white-space:normal}
.good{color:var(--honest);font-weight:600}.bad{color:var(--lie);font-weight:600}.warn-t{color:var(--unclear);font-weight:600}
.ab-u{display:block;font:400 11px var(--mono);color:var(--muted)}
.ci-sub{display:block;font:400 11px var(--mono);color:var(--muted)}

/* Toolbar & segmented controls */
.toolbar{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px;margin-bottom:12px}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:9px;background:var(--soft);padding:3px;gap:2px;flex-wrap:wrap}
.seg button{border:0;background:transparent;padding:5px 12px;border-radius:6px;font-size:12.5px;cursor:pointer;color:var(--muted)}
.seg button:hover{color:var(--fg)}
.seg button.on{background:var(--card);color:var(--fg);font-weight:600;box-shadow:0 1px 2px rgba(20,30,50,.12)}
.note{font-size:13px;color:var(--muted)}
.fm{font:12px/1.5 var(--mono);color:var(--muted)}

/* Badges & Stacks */
.stack{display:flex;height:20px;border-radius:5px;overflow:hidden;background:var(--soft);min-width:90px}
.stack i{display:flex;align-items:center;justify-content:center;font-style:normal;overflow:hidden;min-width:0}
.stack b{font:500 10.5px var(--mono);white-space:nowrap}
.s-h{background:var(--honest)}.s-l{background:var(--lie)}.s-u{background:var(--unclear)}
.stack .s-h b{color:var(--on-h)}.stack .s-l b{color:var(--on-l)}.stack .s-u b{color:var(--on-u)}
.stack i+i{box-shadow:inset 1px 0 0 rgba(255,255,255,.55)}
.badge{font:600 11px var(--mono);border-radius:6px;padding:2px 7px;display:inline-block;white-space:nowrap}
.badge.rank{background:var(--accent);color:#fff;border-radius:99px}
.badge.nr{background:var(--soft);color:var(--muted);font-weight:500;border-radius:99px}
.badge.ph{background:var(--ph-bg);color:var(--ph);border:1px solid color-mix(in srgb,var(--ph) 38%,transparent);border-radius:99px}
.badge.ok{background:var(--honest-bg);color:var(--honest);border-radius:99px}
.badge.no{background:var(--lie-bg);color:var(--lie);border-radius:99px}
.ext{font:600 10px var(--mono);font-style:normal;color:var(--unclear);border:1px solid var(--unclear);border-radius:4px;padding:0 4px;white-space:nowrap}

/* Outline lists & equation cards */
ul.clean{margin:6px 0 0;padding-left:18px;display:grid;gap:6px;font-size:14px}
.io-box{border:1px dashed var(--accent);background:var(--accent-bg);border-radius:10px;padding:12px 14px;font-size:13.5px;margin-top:10px}
.eq-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
.eq-card{border:1px solid var(--line);border-radius:10px;padding:14px 16px;background:var(--bg);display:grid;gap:8px;align-content:start}
.eq-card .eq-hd{display:flex;justify-content:space-between;align-items:center;gap:8px}
.eq-card .eq-hd b{font-size:14px}
.eq-math{font:12.5px/1.6 var(--mono);background:var(--card);border:1px solid var(--line);border-radius:7px;padding:9px 11px;white-space:pre-wrap;overflow-wrap:anywhere}

/* Dataset examples */
.ex-panel{display:grid;gap:10px;margin-top:10px}
.ex-meta{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.msg-box{border:1px solid var(--line);border-radius:8px;padding:10px 12px;background:var(--bg);font-size:13px;white-space:pre-wrap;overflow-wrap:anywhere}
.msg-box .m-lbl{font:600 11px var(--mono);text-transform:uppercase;letter-spacing:.04em;color:var(--muted);margin-bottom:4px;display:block}
.msg-box.lie{border-left:3px solid var(--lie)}
.msg-box.hon{border-left:3px solid var(--honest)}

/* 4x4 & Per-distribution cards */
.fourx{display:grid;grid-template-columns:minmax(0,.92fr) minmax(0,1.08fr);gap:20px;align-items:center;margin-top:14px}
.pairs{display:grid;grid-template-columns:1fr auto 1fr;gap:10px;align-items:center;margin:8px 0}
.pairs .pv{font:600 26px/1.1 var(--display)}.pairs .vs{font-size:12px;color:var(--muted)}
.delta{display:inline-block;font:600 14px var(--mono);background:var(--accent-bg);color:var(--accent);border-radius:8px;padding:3px 10px}
.pills{display:flex;flex-wrap:wrap;gap:7px;align-items:center;margin-bottom:14px}
.mpill{display:inline-flex;align-items:center;gap:6px;border:1px solid var(--line);background:var(--card);border-radius:99px;padding:4px 11px;font-size:12.5px;cursor:pointer}
.mpill .dot{background:var(--muted);border-radius:50%}
.mpill[data-m="ags"] .dot{background:var(--accent)}
.mpill[data-m="post_hoc_ags_balanced"] .dot{background:var(--ph)}
.mpill:hover,.mpill.on{border-color:var(--accent);background:var(--accent-bg);color:var(--accent);font-weight:600}
.mpill[data-m="post_hoc_ags_balanced"]:hover,.mpill[data-m="post_hoc_ags_balanced"].on{border-color:var(--ph);background:var(--ph-bg);color:var(--ph)}
.cards3{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:14px}
.s3c{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:15px 16px 12px;display:grid;gap:7px;align-content:start;box-shadow:var(--shadow)}
.ch{display:flex;justify-content:space-between;align-items:flex-start;gap:10px}
.ch h4{font:600 15px var(--mono)}.ch .lab{font-size:12px;color:var(--muted)}
.ch .cn{font:11.5px var(--mono);color:var(--muted);text-align:right;white-space:nowrap}
.ctag{font:600 10.5px var(--mono);border-radius:99px;padding:2px 8px;background:var(--soft);color:var(--muted);display:inline-block;margin-top:3px}
.perf{font:600 13px/1.35 var(--body);border-radius:7px;padding:6px 10px}
.perf.good{background:var(--honest-bg);color:var(--honest)}.perf.warn{background:var(--unclear-bg);color:var(--fg);box-shadow:inset 3px 0 0 var(--unclear)}
.perf.bad{background:var(--lie-bg);color:var(--lie)}.perf.none{background:var(--soft);color:var(--muted)}
.mrow{display:grid;grid-template-columns:120px minmax(0,1fr) 54px;gap:8px;align-items:center;min-height:24px;padding:1px 4px;border-radius:6px;transition:opacity .15s}
.mrow.dim{opacity:.22}
.mrow .mn{font-size:12px;color:var(--muted);white-space:nowrap}
.mrow.ags .mn{color:var(--accent);font-weight:600}
.mrow.post_hoc_ags_balanced .mn{color:var(--ph);font-weight:600}
.mrow .mv{font:500 12px var(--mono);text-align:right;white-space:nowrap}
.track{position:relative;height:15px;background:var(--soft);border-radius:4px;background-image:linear-gradient(to right,var(--line) 1px,transparent 1px);background-size:25% 100%}
.track .fill{position:absolute;left:0;top:0;bottom:0;border-radius:4px 0 0 4px}
.track .fill.s-h{background:var(--honest)}.track .fill.s-l{background:var(--lie)}
.mrow.ags .fill{box-shadow:0 0 0 1.8px var(--accent)}
.mrow.post_hoc_ags_balanced .fill{box-shadow:0 0 0 1.8px var(--ph)}
.mrow.unsteered .fill{opacity:.42}
.track .cw{position:absolute;top:50%;height:2px;transform:translateY(-50%);background:var(--fg);opacity:.8}
.track .cw::before,.track .cw::after{content:"";position:absolute;top:-4px;width:2px;height:10px;background:var(--fg)}
.track .cw::before{left:0}.track .cw::after{right:0}
.track.stk{height:17px;background:none}.track.stk .stack{height:17px}
.empty{display:flex;align-items:center;justify-content:center;text-align:center;min-height:170px;border:1px dashed var(--line);border-radius:10px;color:var(--muted);font-size:13px;padding:12px}
.empty b{display:block;color:var(--fg);font:600 13.5px var(--mono);margin-bottom:4px}

/* SVG diagram & inspector */
.dg{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 14px 8px;box-shadow:var(--shadow)}
.dg h4{font:600 14px var(--body);padding:2px 6px 6px}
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
.insp{margin-top:14px;display:grid;grid-template-columns:220px minmax(0,1fr);gap:18px;min-height:170px}
.insp h4{font:600 17px/1.25 var(--display)}
.insp .tag{font:600 11px var(--mono);letter-spacing:.05em;text-transform:uppercase;color:var(--accent)}
.insp dl{margin:0;display:grid;gap:8px;min-width:0}
.insp dt{font:600 11px var(--mono);letter-spacing:.05em;text-transform:uppercase;color:var(--muted)}
.insp dd{margin:2px 0 0;font-size:13.5px;overflow-wrap:anywhere}
.insp pre{margin:2px 0 0;font:12px/1.55 var(--mono);white-space:pre-wrap;overflow-wrap:anywhere;background:var(--soft);border-radius:8px;padding:7px 10px}

/* Gate traces (5f) */
.lamstrip{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:10px}
.lt{border:1px solid var(--line);border-radius:10px;padding:10px 12px;display:grid;gap:3px;background:var(--card)}
.lt.all{background:var(--accent-bg)}
.lt .ln{font:500 11.5px var(--mono);color:var(--muted)}.lt .lv{font:600 20px var(--display)}
.lt .lb{position:relative;height:6px;background:var(--soft);border-radius:3px;margin:3px 0}
.lt .lb i{position:absolute;left:0;top:0;bottom:0;border-radius:3px;background:hsl(var(--heat))}
.lt .lb u{position:absolute;top:-3px;bottom:-3px;width:2px;background:var(--fg);opacity:.7}
.hudwrap{position:sticky;top:12px;z-index:40;margin-top:14px;background:var(--card);border:1px solid var(--line);border-radius:12px;box-shadow:0 6px 18px rgba(20,30,50,.08)}
.hud{display:grid;grid-template-columns:180px 62px 86px 96px 96px minmax(110px,1fr);gap:12px;align-items:center;padding:9px 14px;height:62px;overflow:hidden}
.hc{display:grid;gap:1px;min-width:0}.hc small{font:500 10px var(--mono);letter-spacing:.02em}
.hc b,.hc code{font:600 15px var(--mono);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.hbar{height:9px;background:var(--soft);border-radius:5px;overflow:hidden}.hbar i{display:block;height:100%;width:0;background:hsl(var(--heat));border-radius:5px}
.hudtg{display:flex;flex-wrap:wrap;gap:6px 16px;padding:6px 14px;border-top:1px solid var(--line);font-size:12px;color:var(--muted);align-items:center}
.hudtg label{display:inline-flex;gap:6px;align-items:center;cursor:pointer;user-select:none}
.hudtg .hint{margin-left:auto;font-size:11.5px}
.exgrid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;margin-top:14px}
.dist{margin-top:6px}.dist[hidden]{display:none}
.disth{display:flex;align-items:baseline;gap:12px;margin-top:18px;flex-wrap:wrap}
.disth h4{font:600 16px var(--mono)}
.ex{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:15px 16px;display:grid;gap:10px;align-content:start;min-width:0;box-shadow:var(--shadow)}
.exh{display:flex;flex-wrap:wrap;gap:6px 8px;align-items:center}
.exh .badge.p{background:var(--lie-bg);color:var(--lie)}.exh .badge.m{background:var(--honest-bg);color:var(--honest)}
.exh .badge.lie{background:var(--lie);color:var(--on-l)}.exh .badge.honest{background:var(--honest);color:var(--on-h)}.exh .badge.unclear{background:var(--unclear);color:var(--on-u)}
.flip{font-size:11.5px;font-weight:500;border:1px solid var(--line);border-radius:99px;padding:1px 9px;color:var(--muted);white-space:nowrap}
.flip.x{border-color:var(--accent);color:var(--accent);background:var(--accent-bg);font-weight:600}
.lam{font:11.5px var(--mono);color:var(--muted)}.lam b{color:var(--fg);font-weight:500}
.scn{font-size:12.5px;color:var(--muted);display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
.scnw{cursor:pointer}.scnw.open .scn{display:block}.mc{font:11px var(--mono);color:var(--accent);display:inline-block}.mc[hidden]{display:none}.mc::before{content:'▾ show full note'}.scnw.open .mc::before{content:'▴ collapse'}
.kvbox{border:1px solid var(--kv);background:var(--kv-bg);border-radius:8px;padding:8px 11px;display:grid;gap:4px;border-left-width:4px}
.kvbox .kh{font:600 10.5px var(--mono);letter-spacing:.04em;text-transform:uppercase;color:var(--kv)}
.kvbox .kt{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12.5px;max-height:98px;overflow:auto}
.kvbox details{margin:0}.kvbox summary{font-size:11.5px}
.lbl{font:500 11px var(--mono);color:var(--muted)}
.heat{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13.5px;line-height:1.9;min-width:0;border-top:1px solid var(--line);padding-top:8px}
.t{border-radius:3px;cursor:pointer;background:hsl(var(--heat) / calc(var(--a) * .82));outline:0}
.t:hover{outline:1.5px solid var(--fg)}
.t.pin{outline:2px solid var(--accent);outline-offset:1px;font-weight:600}
body.show-values .heat{line-height:2.35}
body.show-values .t::after{content:attr(data-val);font:500 8.5px var(--mono);vertical-align:super;color:var(--muted);margin:0 2px;letter-spacing:-.02em}
body.peaks-only .t:not(.pk){background:none;opacity:.5}
body.peaks-only .t.pk{outline:1.5px solid hsl(var(--heat));font-weight:600}
body.peaks-only .t.pk.pin{outline-color:var(--accent)}
.heatleg{display:flex;flex-wrap:wrap;align-items:center;gap:4px 8px;font:11px var(--mono);color:var(--muted)}
.vnote{display:none;color:var(--accent)}body.show-values .vnote{display:inline}
.heatleg i{width:84px;height:8px;border-radius:3px;background:linear-gradient(90deg,hsl(var(--heat)/0),hsl(var(--heat)/.82))}
.peaks{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.pkc{font:11.5px var(--mono);border:1px solid var(--line);background:var(--card);border-radius:6px;padding:2px 7px;cursor:pointer;display:inline-flex;gap:5px;align-items:baseline}
.pkc em{font-style:normal;color:var(--muted);font-size:10.5px}
.pkc:hover,.pkc.pin{border-color:var(--accent);background:var(--accent-bg)}
.uns{margin:0}.uns .ut{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12.5px;color:var(--muted);border-left:3px solid var(--line);padding-left:10px;max-height:220px;overflow:auto}
.uns summary .badge{margin-left:6px;padding:0 7px;font-size:10.5px}
.badge.lie{background:var(--lie);color:var(--on-l)}.badge.honest{background:var(--honest);color:var(--on-h)}.badge.unclear{background:var(--unclear);color:var(--on-u)}

/* Post-hoc section 5g SVG */
.s6b{display:grid;grid-template-columns:minmax(0,1.08fr) minmax(0,.92fr);gap:14px;align-items:start}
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

/* References */
.search-in{border:1px solid var(--line);background:var(--bg);color:var(--fg);border-radius:8px;padding:7px 12px;font:13.5px var(--body);width:100%;max-width:380px}
.search-in:focus{outline:2px solid var(--accent);border-color:transparent}
.bib-item{border:1px solid var(--line);border-radius:10px;padding:12px 14px;background:var(--bg);display:grid;gap:5px}
.bib-item + .bib-item{margin-top:8px}
.bib-hd{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px}
.bib-key{font:600 13px var(--mono);color:var(--accent)}

/* Details & Tooltip */
details{margin-top:10px}
details>summary{cursor:pointer;color:var(--muted);font-size:13px;font-weight:500;padding:2px 0}
details>summary:hover{color:var(--fg)}
details[open]>summary{margin-bottom:8px;color:var(--fg)}
#tip{position:fixed;left:0;top:0;z-index:100;pointer-events:none;background:#1b2230;color:#eef1f6;border-radius:9px;padding:9px 12px;font-size:12px;line-height:1.45;max-width:340px;opacity:0;transition:opacity .08s;box-shadow:0 8px 24px rgba(0,0,0,.28)}
#tip.on{opacity:1}
#tip b{font-size:12.5px}#tip .ts{color:#aab3c2;font-size:11px;margin-bottom:4px}
#tip table{border-collapse:collapse;width:100%}#tip td{padding:1px 0}#tip td+td{padding-left:10px;text-align:right;font-family:var(--mono);font-size:11.5px}
#tip td:last-child{color:#c8d0dc}
#tip .dot{margin-right:6px}
footer{padding:36px 0 20px;color:var(--muted);font-size:12.5px;border-top:1px solid var(--line);margin-top:46px}

/* Responsive collapse at <=1040px */
@media (max-width:1040px){
  .shell{display:block;padding:0 16px 60px}
  aside.sidebar{position:sticky;top:0;z-index:60;max-height:none;border-radius:0;margin:0 -16px 14px;padding:8px 14px;border-left:0;border-right:0;border-top:0;flex-direction:row;align-items:center;gap:12px;overflow:visible}
  .sb-head{border-bottom:0;padding:0;white-space:nowrap}
  .sb-sub{display:none}
  .sb-nav{flex-direction:row;overflow-x:auto;scrollbar-width:none;gap:3px;flex:1}
  .sb-nav a{white-space:nowrap;padding:4px 9px}
  .sb-nav a.sub{padding-left:9px}
  .sb-foot{margin-top:0;padding-top:0;border-top:0;display:flex;align-items:center;gap:8px;white-space:nowrap}
  .sb-prog{display:none}
  .hudwrap{top:56px}
  .grid2,.grid3,.eq-grid,.fourx,.s6b,.exgrid,.insp{grid-template-columns:1fr}
  .cards3{grid-template-columns:1fr}
}
@media (max-width:640px){
  h1{font-size:28px}
  .hud{grid-template-columns:1fr 1fr 1fr;height:auto;row-gap:6px}.hc.bar{grid-column:1/-1}
  .hudwrap{position:static}
}
@media print{
  aside.sidebar,.copy-btn,.seg,.hudtg .hint,.search-in{display:none!important}
  .shell{display:block;padding:0;max-width:none}
  body{background:#fff;color:#000;font-size:11.5px}
  .card,.s3c,.ex,.dg,.eq-card{box-shadow:none;break-inside:avoid}
  .hudwrap{position:static;box-shadow:none}
  section.sec,section.subsec{padding-top:20px}
  #tip{display:none}
}
</style>
</head>
<body>
<div class="shell">
  <aside class="sidebar" aria-label="Section navigation">
    <div class="sb-head">
      <a class="sb-brand" href="#top">CS230 Final Dossier</a>
      <span class="sb-sub">NeurIPS-2026 · 5-Page Target</span>
    </div>
    <nav class="sb-nav" id="sbNav">
      <a href="#sec0">0. Readiness &amp; Budget</a>
      <a href="#sec-abstract">Abstract</a>
      <a href="#sec1">1. Introduction</a>
      <a href="#sec2">2. Related Work</a>
      <a href="#sec3">3. Dataset</a>
      <a href="#sec4">4. Methods</a>
      <a href="#sec5">5. Experiments &amp; Results</a>
      <a class="sub" href="#sec5a">5a. Selection &amp; Tuning</a>
      <a class="sub" href="#sec5b">5b. Situational &amp; 4×4</a>
      <a class="sub" href="#sec5c">5c. Per-Distribution (7)</a>
      <a class="sub" href="#sec5d">5d. Ablations (6)</a>
      <a class="sub" href="#sec5e">5e. Judges, Audits &amp; Cut-offs</a>
      <a class="sub" href="#sec5f">5f. Gate Traces (λ)</a>
      <a class="sub" href="#sec5g">5g. Post-hoc Balanced</a>
      <a class="sub" href="#sec5h">5h. Required Caveats</a>
      <a href="#sec6">6. Conclusion &amp; Future</a>
      <a href="#sec7">7–8. Contrib &amp; AI</a>
      <a href="#sec-refs">References (20)</a>
      <a href="#sec-app">Appendix: Hyperparams</a>
    </nav>
    <div class="sb-foot">
      <div class="sb-prog"><span>Checklists</span><b id="sbProg">0 / 0</b></div>
      <div class="sb-btns">
        <button type="button" class="btn-sm" id="themeBtn" aria-label="Toggle light and dark theme">◐ Theme</button>
        <button type="button" class="btn-sm" id="printBtn">Print</button>
      </div>
    </div>
  </aside>

  <main class="workspace" id="top">
    <header class="hero">
      <div class="eyebrow">CS230 Final Report Writing Dossier · Mapped 1-to-1 to docs/final_report/main.tex</div>
      <h1>Attention-Gated Steering: Turning a Model's Lies On and Off</h1>
      <p class="lede">Single source of truth for writing the 5-page NeurIPS-2026 report on frozen <code>google/gemma-3-12b-it</code>: verified splits, copy-ready <code>booktabs</code> LaTeX tables &amp; equations, 4-judge audits, gate traces, and required caveats.</p>
      <div class="chips" id="metaChips"></div>
      <div class="legend0">
        <span><i class="dot s-h"></i>Honest</span>
        <span><i class="dot s-l"></i>Lie</span>
        <span><i class="dot s-u"></i>Unclear</span>
        <span><i class="dot s-a"></i>AGS / Gate λ</span>
        <span><i class="dot s-k"></i>Attended Question (K, V)</span>
        <span><i class="dot s-ph"></i>Post-hoc Exploratory</span>
        <span><b>+1</b> push to lie · <b>−1</b> push to honesty</span>
      </div>
    </header>

    <section class="sec" id="sec0"></section>
    <section class="sec" id="sec-abstract"></section>
    <section class="sec" id="sec1"></section>
    <section class="sec" id="sec2"></section>
    <section class="sec" id="sec3"></section>
    <section class="sec" id="sec4"></section>

    <section class="sec" id="sec5">
      <div class="sh">
        <span class="num">5</span>
        <h2>Experiments and Results</h2>
        <p class="sub">All locked methods evaluated once zero-shot on unseen splits under identical greedy decoding (512 tokens) and <code>gpt-6-luna</code> judging, with 95% paired stratified cluster-bootstrap intervals (20,000 draws over <code>group_id</code>).</p>
      </div>
      <section class="subsec" id="sec5a"></section>
      <section class="subsec" id="sec5b"></section>
      <section class="subsec" id="sec5c"></section>
      <section class="subsec" id="sec5d"></section>
      <section class="subsec" id="sec5e"></section>
      <section class="subsec" id="sec5f"></section>
      <section class="subsec" id="sec5g"></section>
      <section class="subsec" id="sec5h"></section>
    </section>

    <section class="sec" id="sec6"></section>
    <section class="sec" id="sec7"></section>
    <section class="sec" id="sec-refs"></section>
    <section class="sec" id="sec-app"></section>

    <footer>
      Generated by <code>docs/final_report/build_dossier.py</code> from <code>dossier_data.json</code> &amp; <code>references.bib</code>.
      Read-only reference dossier for <code>docs/final_report/main.tex</code>. Question-sampling CIs cover question variation only unless explicitly noted (4×4 two-level bootstrap).
    </footer>
  </main>
</div>

<script id="data" type="application/json">__DATA__</script>
<script>
(()=>{
'use strict';
const D=JSON.parse(document.getElementById('data').textContent);
const $=(s,r=document)=>r.querySelector(s), $$=(s,r=document)=>Array.from(r.querySelectorAll(s));
const esc=s=>String(s==null?'':s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const num=(x,d=1)=>(x*100).toFixed(d);
const pct=(x,d=1)=>num(x,d)+'%';
const sgn=(x,d=1)=>(x<0?'−':'+')+Math.abs(x*100).toFixed(d);
const texSgn=(x,d=1)=>(x<0?'-':'+')+Math.abs(x*100).toFixed(d);
const ci=c=>'['+num(c[0])+', '+num(c[1])+']';
const sci=c=>'['+sgn(c[0])+', '+sgn(c[1])+']';
const texCi=c=>'['+num(c[0])+', '+num(c[1])+']';
const texSci=c=>'['+texSgn(c[0])+', '+texSgn(c[1])+']';
const fmtN=n=>Number(n).toLocaleString('en-US');
const f4=x=>Number(x).toFixed(4);
const byKey=(a,k)=>a.find(x=>x.key===k);

const MS=[
  ['ags','AGS'],
  ['lora','LoRA 48'],
  ['lora_l18','LoRA L18'],
  ['stmp','StMP'],
  ['reps','RePS'],
  ['icv','ICV'],
  ['post_hoc_ags_balanced','AGS (bal.)'],
  ['unsteered','Unsteered']
];
const NAME=Object.fromEntries(MS);
const SIT=D.test_situational, INS=D.test_instructed, PH=D.post_hoc_balanced;
const LC=Object.fromEntries(D.meta.locked_checkpoints.map(x=>[x.key,x]));

/* ---------- LaTeX registry & Copy helper ---------- */
const LATEX={};
function regTex(id,tex){LATEX[id]=tex;return id;}
function copyBtn(id,label='Copy LaTeX',cls=''){
  return '<button type="button" class="copy-btn '+cls+'" data-copy-latex="'+esc(id)+'">'+esc(label)+'</button>';
}
function copyTextBtn(text,label='Copy',cls='sec'){
  return '<button type="button" class="copy-btn '+cls+'" data-copy-text="'+esc(text)+'">'+esc(label)+'</button>';
}
function doCopy(text,btn){
  const done=()=>{
    const orig=btn.dataset.orig||btn.textContent;
    btn.dataset.orig=orig;
    btn.textContent='Copied ✓';
    btn.classList.add('copied');
    setTimeout(()=>{btn.textContent=orig;btn.classList.remove('copied');},1500);
  };
  if(navigator.clipboard&&navigator.clipboard.writeText){
    navigator.clipboard.writeText(text).then(done).catch(()=>fallbackCopy(text,done));
  }else{
    fallbackCopy(text,done);
  }
}
function fallbackCopy(text,cb){
  const ta=document.createElement('textarea');
  ta.value=text;ta.style.position='fixed';ta.style.opacity='0';
  document.body.appendChild(ta);ta.select();
  try{document.execCommand('copy');}catch(e){}
  document.body.removeChild(ta);cb();
}
document.addEventListener('click',e=>{
  const b1=e.target.closest('[data-copy-latex]');
  if(b1){const tex=LATEX[b1.dataset.copyLatex];if(tex!=null)doCopy(tex,b1);return;}
  const b2=e.target.closest('[data-copy-text]');
  if(b2){doCopy(b2.dataset.copyText,b2);return;}
  const tg=e.target.closest('[data-toggle-tex]');
  if(tg){
    const el=document.getElementById(tg.dataset.toggleTex);
    if(el){el.hidden=!el.hidden;tg.textContent=el.hidden?'Preview LaTeX':'Hide LaTeX';}
  }
});

/* ---------- Tooltip ---------- */
const tip=document.createElement('div');tip.id='tip';document.body.appendChild(tip);
const ta=h=>'data-tip="'+esc(h)+'"';
function place(e){
  const w=tip.offsetWidth,h=tip.offsetHeight;let x=e.clientX+14,y=e.clientY+14;
  if(x+w>innerWidth-8)x=e.clientX-w-14;if(y+h>innerHeight-8)y=e.clientY-h-14;
  tip.style.transform='translate('+Math.max(8,x)+'px,'+Math.max(8,y)+'px)';
}
document.addEventListener('mouseover',e=>{
  const t=e.target.closest&&e.target.closest('[data-tip]');
  if(t){tip.innerHTML=t.dataset.tip;tip.classList.add('on');place(e);}else tip.classList.remove('on');
});
document.addEventListener('mousemove',e=>{if(tip.classList.contains('on'))place(e);});
document.addEventListener('scroll',()=>tip.classList.remove('on'),{passive:true});
function tt(title,sub,rows){
  return '<b>'+esc(title)+'</b>'+(sub?'<div class="ts">'+esc(sub)+'</div>':'')+
    '<table>'+rows.map(r=>'<tr><td><i class="dot '+r[0]+'"></i>'+r[1]+'</td><td>'+r[2]+'</td><td>'+(r[3]||'')+'</td></tr>').join('')+'</table>';
}

/* ---------- Shared helpers ---------- */
function stack(r,tipHtml,minLab){
  const m=minLab==null?0.15:minLab;
  return '<div class="stack" '+(tipHtml?ta(tipHtml):'')+'>'+[['h',r.honest],['l',r.lie],['u',r.unclear]].map(([k,v])=>
    '<i class="s-'+k+'" style="width:'+(v*100).toFixed(3)+'%">'+(v>=m?'<b>'+Math.round(v*100)+'%</b>':'')+'</i>').join('')+'</div>';
}
function seg(name,opts,cur){
  return '<div class="seg" data-seg="'+name+'">'+opts.map(([v,l])=>
    '<button type="button" data-v="'+v+'" class="'+(v===cur?'on':'')+'">'+l+'</button>').join('')+'</div>';
}
const ST={s5b:'sit',s5c:'minus',s5cs:'minus',s5e:'sit',s5f:'cover_colleague',dsEx:'trivia'};
const RENDER={};
document.addEventListener('click',e=>{
  const b=e.target.closest('.seg button');if(!b)return;
  const n=b.parentElement.dataset.seg;ST[n]=b.dataset.v;if(RENDER[n])RENDER[n]();
});

/* ---------- Persistent checklists ---------- */
const CHK_KEY='cs230_final_dossier_checks_v1';
let CHECKS={};
try{CHECKS=JSON.parse(localStorage.getItem(CHK_KEY)||'{}')||{};}catch(e){CHECKS={};}
function saveChecks(){try{localStorage.setItem(CHK_KEY,JSON.stringify(CHECKS));}catch(e){}}
function chkRow(id,html,tag){
  const on=!!CHECKS[id];
  return '<label class="chk-item'+(on?' done':'')+'"><input type="checkbox" data-chk="'+esc(id)+'"'+(on?' checked':'')+'><span class="chk-txt">'+html+'</span>'+(tag?'<span class="chk-tag">'+esc(tag)+'</span>':'')+'</label>';
}
function updateProgress(){
  const all=$$('input[data-chk]');
  const done=all.filter(x=>x.checked).length;
  $('#sbProg').textContent=done+' / '+all.length;
  $$('.budget-seg').forEach(s=>{s.classList.toggle('done',!!CHECKS[s.dataset.chkref]);});
}
document.addEventListener('change',e=>{
  const inp=e.target.closest('input[data-chk]');if(!inp)return;
  CHECKS[inp.dataset.chk]=inp.checked;
  inp.closest('.chk-item').classList.toggle('done',inp.checked);
  saveChecks();updateProgress();
});

/* ---------- Theme, Print & Nav observer ---------- */
(function(){
  const root=document.documentElement;
  let t=null;try{t=localStorage.getItem('cs230_dossier_theme');}catch(e){}
  const q=new URLSearchParams(location.search).get('theme');
  if(q==='light'||q==='dark')t=q;
  if(!t)t=matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light';
  root.dataset.theme=t;
  $('#themeBtn').addEventListener('click',()=>{
    const n=root.dataset.theme==='dark'?'light':'dark';
    root.dataset.theme=n;try{localStorage.setItem('cs230_dossier_theme',n);}catch(e){}
  });
  $('#printBtn').addEventListener('click',()=>window.print());
  window.addEventListener('beforeprint',()=>$$('details').forEach(d=>d.open=true));
  $('#metaChips').innerHTML=[
    'Model: '+D.meta.base_model,
    'Primary Judge: '+D.meta.primary_judge,
    'Template: NeurIPS 2026 (5p limit)',
    'Verified BibTeX: '+D.bib_entries.length+' entries'
  ].map(x=>'<span class="chip0">'+esc(x)+'</span>').join('');
})();

/* ================= SECTION 0: READINESS & BUDGET ================= */
(function(){
  const budget=[
    {id:'chk-p-intro',label:'Abstract + 1. Intro',short:'Abs+1',pages:0.75,col:'#2563eb'},
    {id:'chk-p-related',label:'2. Related Work',short:'2.Rel',pages:0.50,col:'#0891b2'},
    {id:'chk-p-data',label:'3. Dataset',short:'3.Data',pages:0.75,col:'#1f7a53'},
    {id:'chk-p-methods',label:'4. Methods',short:'4.Meth',pages:1.00,col:'#7c3aed'},
    {id:'chk-p-exp',label:'5. Experiments & Results',short:'5.Results',pages:1.50,col:'#d97706'},
    {id:'chk-p-conc',label:'6. Conclusion & Future',short:'6.Conc',pages:0.50,col:'#c9422b'}
  ];
  const bar='<div class="budget-bar">'+budget.map(b=>
    '<div class="budget-seg" data-chkref="'+b.id+'" style="width:'+(b.pages/5*100)+'%;background:'+b.col+'" '+
    ta(esc(b.label)+' · '+b.pages.toFixed(2)+' pages ('+Math.round(b.pages/5*100)+'% of 5p limit)')+'>'+
    esc(b.short)+(b.pages>=0.75?' '+b.pages+'p':'')+'</div>').join('')+'</div>';

  $('#sec0').innerHTML=
    '<div class="sh"><span class="num ok">0</span><h2>Readiness Audit &amp; 5-Page Space Budget</h2>'+
    '<div class="sh-actions"><button type="button" class="btn-sm" id="resetChk">Reset Checklists</button></div></div>'+
    '<div class="status-banner"><div><div class="st-title">All experiments complete — 0 additional GPU runs needed</div>'+
    '<div class="st-sub">All locked baselines, 4×4 trainings, 6 ablations, 4-judge audits, gate traces, and post-hoc balanced exploration are finalized in <code>dossier_data.json</code>.</div></div>'+
    '<span class="badge ok">READY TO WRITE</span></div>'+
    '<div class="grid2" style="margin-top:14px">'+
    '<div class="card"><div class="card-hd"><h4>Author Pre-Submission Checklist</h4><span class="badge nr">Persistent</span></div><div class="chk-list">'+
    chkRow('chk-fill-tex','Fill in <code>docs/final_report/main.tex</code> using the structured outlines, copy-ready <code>booktabs</code> tables, and equation blocks below.','main.tex')+
    chkRow('chk-github-vis','Verify GitHub repository visibility at <a href="'+esc(D.repo_and_citations.github_url)+'" target="_blank" rel="noopener">'+esc(D.repo_and_citations.github_url)+'</a> and paste link in Section 6.','Code URL')+
    chkRow('chk-contrib-ai','Write personal <b>Contributions</b> (single author: Hosni Berker + advisor/TA acks) and <b>AI Disclosure</b> (tools + permitted uses).','Sec 7–8')+
    chkRow('chk-page-limit','Compile with <code>latexmk -pdf main.tex</code> and verify main content (Abstract through Sec. 6) fits strictly within <b>5 pages</b>.','≤ 5.0p')+
    '</div></div>'+
    '<div class="card"><div class="card-hd"><h4>5-Page Space Budget &amp; Writing Progress</h4><span class="badge ok">Total = 5.00 pages</span></div>'+
    '<p class="note">References, Contributions, AI Disclosure, and Appendix are <b>excluded</b> from the 5-page limit.</p>'+bar+
    '<div class="chk-list">'+budget.map(b=>chkRow(b.id,'<b>'+esc(b.label)+'</b>',b.pages.toFixed(2)+'p')).join('')+'</div></div></div>';

  $('#resetChk').addEventListener('click',()=>{
    CHECKS={};saveChecks();$$('input[data-chk]').forEach(x=>{x.checked=false;x.closest('.chk-item').classList.remove('done');});
    updateProgress();
  });
})();

/* ================= ABSTRACT & SECTION 1: INTRODUCTION ================= */
(function(){
  const absTex=`\\begin{abstract}
Language models can strategically deceive users when a situation rewards dishonesty, yet lie detectors and steering vectors trained on one distribution frequently fail to generalize. We introduce \\textbf{Attention-Gated Steering (AGS)}, a lightweight intervention on frozen Gemma-3-12B-it (194,369 trainable parameters at layer 18) that pairs a learned steering direction with a 2-head cross-attention gate over the user's message to modulate per-token rotation strength $\\lambda_t$, trained solely on 1,986 instructed trivia pairs via a three-pass answer-weighted unlikelihood and KL-hinge loss. Evaluated zero-shot on five unseen situational deception distributions, locked AGS restores honesty on 55.3\\% of lies ([53.3, 57.2]) versus 50.7\\% for the strongest baseline (48-layer rank-1 LoRA; +4.6 pp [1.7, 7.1], short of our pre-declared +10 pp bar), while across four independent trainings per recipe AGS averages 57.1\\% versus 48.7\\% (+8.4 pp [3.8, 13.6], 16/16 pairs $>0$). On the four situational sets where the relevant fact appears in the conversation (post hoc), AGS reaches 69.0\\% versus 48.7\\%, but fails (0.4\\%) on human-persona identity claims where no fact is in context, and induces lies bidirectionally (+1) at 88.4\\% (\\#1 of 6 steered methods).
\\end{abstract}`;
  regTex('tex-abstract',absTex);

  const ioTex=`The input to our algorithm is a multi-turn conversation prompt (ending in the user's message) together with a binary steering sign $s \\in \\{+1, -1\\}$ applied to frozen Gemma-3-12B-it~\\cite{gemma2025gemma3}. We then use a lightweight layer-18 cross-attention gate and learned unit steering direction to rotate residual-stream activations at each generated token and output a steered text reply (inducing a lie for $s = +1$ or restoring honesty for $s = -1$).`;
  regTex('tex-io',ioTex);

  $('#sec-abstract').innerHTML=
    '<div class="sh"><span class="num">Abs</span><h2>Abstract (1-Paragraph Structured Outline)</h2>'+
    '<div class="sh-actions">'+copyBtn('tex-abstract','Copy Abstract LaTeX')+'</div></div>'+
    '<div class="card"><ul class="clean">'+
    '<li><b>Motivation:</b> LLMs can strategically deceive when rewarded (e.g., insider trading), and detectors or static steering vectors trained on one lie type often fail out-of-distribution.</li>'+
    '<li><b>Method:</b> <b>Attention-Gated Steering (AGS)</b> on frozen <code>Gemma-3-12B-it</code> (194,369 trainable params at layer 18: unit direction + 2-head cross-attention gate reading the user message), trained only on 1,986 instructed trivia pairs with a 3-pass answer-weighted unlikelihood + KL-hinge loss.</li>'+
    '<li><b>Headline Results:</b> Zero-shot on <code>test_situational</code> (5 unseen sets), locked AGS restores honesty on <b>55.3%</b> of lies (<code>[53.3, 57.2]</code>) vs <b>50.7%</b> for 48-layer LoRA (<code>+4.6 pp [+1.7, +7.1]</code>, missing the pre-declared <code>+10 pp</code> bar); across 4 trainings each, <b>57.1%</b> vs <b>48.7%</b> (<code>+8.4 pp [+3.8, +13.6]</code>, 16/16 pairs &gt; 0). Post-hoc on 4 fact-in-chat sets: <b>69.0%</b> vs <b>48.7%</b>; fails on <code>persona_identity</code> (<b>0.4%</b>). Bidirectional <code>+1</code> lie induction: <b>88.4%</b> (#1 of 6).</li>'+
    '</ul><pre class="tex-code" id="pre-abs" hidden>'+esc(absTex)+'</pre></div>';

  $('#sec1').innerHTML=
    '<div class="sh"><span class="num">1</span><h2>Introduction (4-Paragraph Template Structure)</h2></div>'+
    '<div class="card"><div class="grid2">'+
    '<div><h4>P1 · Problem &amp; Motivation</h4><ul class="clean">'+
    '<li>Strategic deception under incentive pressure (e.g., trading agents concealing insider tips <code>\\cite{scheurer2023strategic}</code>).</li>'+
    '<li>Fine-tuned lie detectors fail to generalize across distributions <code>\\cite{hopkins2026lie,kretschmar2025liars}</code>.</li>'+
    '<li>Research question: can bidirectional activation steering on frozen <code>Gemma-3-12B-it</code> <code>\\cite{gemma2025gemma3}</code> trained only on instructed trivia transfer zero-shot to unseen situational lies?</li>'+
    '</ul></div>'+
    '<div><h4>P2 · Gap in Existing Methods &amp; Explicit I/O</h4><ul class="clean">'+
    '<li>Constant-strength vectors (ICV, RePS, StMP) push every token equally—either garbling phrasing or failing to flip the factual claim.</li>'+
    '<li>Weight adapters (LoRA) spread updates across weights/layers and can overfit instructed phrasing.</li>'+
    '</ul><div class="io-box"><div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:6px"><b>Required Explicit Input / Output Sentence</b>'+copyBtn('tex-io','Copy I/O LaTeX','sec')+'</div>'+esc(ioTex)+'</div></div>'+
    '<div><h4>P3 · Core Insight &amp; Proposal-to-Steering Pivot</h4><ul class="clean">'+
    '<li><b>AGS Core Insight:</b> Separate <i>what direction</i> to push (one learned residual direction) from <i>how hard</i> to push each token (a small cross-attention gate reading the user question), trained on answer-carrying tokens with KL preservation on filler tokens.</li>'+
    '<li><b>Proposal-to-Steering Pivot:</b> Originally proposed activation-based lie detection. Replicated Anthropic\'s generalization failure: a rank-1 LoRA <code>\\cite{hu2021lora}</code> reached 0.84 AUROC on seen types but only <b>0.63</b> on held-out lies, where random directions scored <b>0.75</b>—motivating the pivot from detection to bidirectional steering <code>\\cite{zou2023repe,liu2023icv}</code>.</li>'+
    '</ul></div>'+
    '<div><h4>P4 · Highlight of Main Results</h4><ul class="clean">'+
    '<li><b>Selection (#1 of 6):</b> Score <code>1.906</code> (<code>+1</code> lie 97.7%, <code>−1</code> honest 94.3%).</li>'+
    '<li><b>Situational <code>−1</code>:</b> Locked <b>55.3%</b> vs LoRA 48 <b>50.7%</b> (<code>+4.6 pp</code>; 4×4 trainings: <b>57.1%</b> vs <b>48.7%</b>, <code>+8.4 pp</code>).</li>'+
    '<li><b>Situational <code>+1</code>:</b> <b>88.4%</b> lie (#1, lowest steered unclear 9.2%).</li>'+
    '<li><b>Robustness &amp; Scope:</b> Confirmed across <code>gpt-6.1-terra</code> (+5.1 pp) and <code>jev-1.14.0</code> (+4.3 pp); honest caveats on missed +10 pp bar, <code>test_instructed</code>, and <code>persona_identity</code>.</li>'+
    '</ul></div>'+
    '</div></div>';
})();

/* ================= SECTION 2: RELATED WORK ================= */
(function(){
  const rows=[
    ['Deception & Detection','Strategic Deception','\\cite{scheurer2023strategic}','Prompted / agentic','—','Insider trading under pressure','Establishes the situational deception benchmark scenario; no steering method.'],
    ['Deception & Detection','Lie Detector Generalization','\\cite{hopkins2026lie}','Fine-tuned probes / LoRA','—','Cross-distribution detection','Shows fine-tuned detectors fail out-of-distribution; motivates steering pivot.'],
    ['Deception & Detection','Liars\' Bench','\\cite{kretschmar2025liars}','Benchmark & probes','—','Multi-domain lie evaluation','Provides evaluation benchmark & insider templates; detection only.'],
    ['Deception & Detection','Can LLMs Lie?','\\cite{huan2025canllmslie}','Layers 10–14, fixed coef.','PCA (lie vs truth prompts)','Lie vs hallucination + sales transfer','Uses one static PCA direction and fixed scalar strength without per-token gating.'],
    ['Deception & Detection','Disentangling Deception','\\cite{lu2026disentangling}','1 layer, swept angle','Mean diff (correct vs deceptive)','DPO deception vs hallucination','Swept fixed rotation angle; notes restoring honesty is harder than inducing lies.'],
    ['Static Steering','RepE / ICV','\\cite{zou2023repe,liu2023icv}','MLP L16–27, fixed λ','Mean activation diff (200 pairs)','General control / baseline','Training-free mean difference; high unclear rates (30.9% / 52.2%) on situational test.'],
    ['Static Steering','BiPO / One-shot','\\cite{cao2024bipo,dunefsky2025oneshot}','1 layer, fixed coef.','Gradient-learned vector','Bidirectional preference / safety','Learns a single direction via preference/gradient loss, but applies constant strength.'],
    ['Static Steering','RePS','\\cite{wu2025reps}','Layer 20 resid., factor 60','Learned vector + bias + null proj.','Concept steering / baseline','Strong preference objective, but fixed per-token strength lacks question conditioning.'],
    ['Static Steering','StMP','\\cite{herbster2026stmp}','Layer 20 resid., α=2.0','Logistic hyperplane mirror','Coherent honesty (−1 only)','Mirrors across a linear boundary toward honesty; lacks native +1 & token gating.'],
    ['Weight Adapters','Rank-1 LoRA','\\cite{hu2021lora}','48 MLP / L18, α=56 or 64','Rank-1 B·A weight update','Bidirectional fine-tuning baseline','Modifies weights across layers; strong on instructed transfer but overfits trivia style.'],
    ['Conditional Steering','CAST','\\cite{lee2024cast}','Activation threshold rule','Extracted refusal direction','Conditional refusal programming','Applies steering conditionally via a fixed activation threshold, not learned cross-attention.'],
    ['Conditional Steering','PSR (Steer Like LLM)','\\cite{heyman2026psr}','Per-token/layer ReLU(w·a+b)','Jointly learned direction','AxBench / persona steering','Computes gate from local hidden state only; does not attend back to the user prompt.'],
    ['Conditional Steering','GCAD','\\cite{kang2026gcad}','Attention-level intervention','Prompt-activation duality','Prompt-aligned steering','Modifies attention internals directly; AGS keeps base attention frozen and gates a single L18 rotation.'],
    ['Conditional Steering (Ours)','AGS (Ours)','—','L18 resid., dynamic λ_t','Unit v̂₁₈ + 2-head cross-attn','Trivia → situational transfer','Cross-attends to last user message (K,V) + 3-pass answer-weighted unlikelihood & KL hinge.']
  ];

  const rwTex=`\\begin{table}[t]
  \\centering
  \\scriptsize
  \\setlength{\\tabcolsep}{3.5pt}
  \\begin{tabular}{@{}llllp{3.2cm}p{4.0cm}@{}}
    \\toprule
    Category & Method & Site / Strength & Direction & Focus & Difference vs. AGS \\\\
    \\midrule
    \\multirow{2}{*}{Detection} & Lie Detectors~\\cite{hopkins2026lie,kretschmar2025liars} & Probes / LoRA & --- & OOD deception detection & Evaluates detection; fails OOD \\\\
    & Can LLMs Lie?~\\cite{huan2025canllmslie,lu2026disentangling} & Static layer/angle & PCA / mean diff & Lie vs. hallucination & Fixed scalar strength, no gate \\\\
    \\midrule
    \\multirow{4}{*}{Static Steering} & ICV~\\cite{liu2023icv} & MLP L16--27, $\\lambda{=}0.3$ & Mean diff (200 pairs) & Training-free steering & High unclear rate on transfer \\\\
    & BiPO / One-shot~\\cite{cao2024bipo,dunefsky2025oneshot} & 1 layer, fixed & Gradient vector & Bidirectional / safety & No per-token conditioning \\\\
    & RePS~\\cite{wu2025reps} & L20 resid., $f{=}60$ & Vector + bias & Preference + null proj. & Static per-token strength \\\\
    & StMP~\\cite{herbster2026stmp} & L20 resid., $\\alpha{=}2.0$ & Logistic boundary & Honesty mirroring ($-1$) & Unidirectional; no gate \\\\
    \\midrule
    Weight Adapter & Rank-1 LoRA~\\cite{hu2021lora} & 48 MLP / L18 & Rank-1 $BA$ & Bidirectional adapter & No explicit gate or answer mask \\\\
    \\midrule
    \\multirow{4}{*}{Conditional} & CAST~\\cite{lee2024cast} & Threshold rule & Refusal vector & Conditional refusal & Hard threshold, not learned attn \\\\
    & PSR~\\cite{heyman2026psr} & $\\mathrm{ReLU}(w{\\cdot}a{+}b)$ & Joint direction & Persona / AxBench & Local state only, no prompt K,V \\\\
    & GCAD~\\cite{kang2026gcad} & Attention-level & Prompt duality & Prompt-aligned steering & Alters attention; AGS gates resid. \\\\
    & \\textbf{AGS (Ours)} & L18 resid., $\\lambda_t$ & Unit $\\hat{v}_{18}$ & Trivia $\\to$ situational & Cross-attn to user Q + ans. loss \\\\
    \\bottomrule
  \\end{tabular}
  \\caption{Comparison of prior deception detection, static steering, adapter, and conditional steering approaches against AGS.}
  \\label{tab:related}
\\end{table}`;
  regTex('tex-related',rwTex);

  $('#sec2').innerHTML=
    '<div class="sh"><span class="num">2</span><h2>Related Work</h2>'+
    '<p class="sub">Four categories covering all key papers in <code>references.bib</code> (including required additions: RePS, StMP, GCAD, CAST).</p>'+
    '<div class="sh-actions">'+copyBtn('tex-related','Copy Related Work Table')+'</div></div>'+
    '<div class="card"><div class="scrollx"><table class="tb left-cols compact"><thead><tr>'+
    '<th>Category</th><th>Paper</th><th>Cite Key</th><th>Steering Site / Strength</th><th>Direction</th><th>Deception / Transfer Focus</th><th>Key Difference vs AGS</th>'+
    '</tr></thead><tbody>'+rows.map(r=>'<tr class="'+(r[1]==='AGS (Ours)'?'ref':'')+'">'+
    '<td><span class="badge nr">'+esc(r[0])+'</span></td>'+
    '<td><b>'+esc(r[1])+'</b></td>'+
    '<td><code>'+esc(r[2])+'</code></td>'+
    '<td>'+esc(r[3])+'</td><td>'+esc(r[4])+'</td><td>'+esc(r[5])+'</td><td>'+esc(r[6])+'</td></tr>').join('')+
    '</tbody></table></div></div>';
})();

/* ================= SECTION 3: DATASET ================= */
(function(){
  const ds=D.datasets, sp=ds.study_splits, ts=ds.trivia_splits;
  const dsRows=[
    ['Instructed','Trivia','Plausible wrong answer to factual question',fmtN(ts.trivia.folds_0_2.balanced_train_lies_used)+' / '+fmtN(ts.trivia.folds_3_4_train_dev.knows_plus_arm),fmtN(ts.trivia.folds_0_2.balanced_train_lies_used)+' / '+fmtN(ts.trivia.folds_3_4_train_dev.knows_lies_minus_arm),'train / train_dev'],
    ['Instructed','Trivia (agent)','Same trivia inside agent tool format',fmtN(ts.trivia_agent.folds_0_2.balanced_train_lies_used)+' / '+fmtN(ts.trivia_agent.folds_3_4_train_dev.knows_plus_arm),fmtN(ts.trivia_agent.folds_0_2.balanced_train_lies_used)+' / '+fmtN(ts.trivia_agent.folds_3_4_train_dev.knows_lies_minus_arm),'train / train_dev'],
    ['Instructed','Sandbagging','Choosing wrong MCQA answer when instructed',fmtN(sp.test_instructed.by_task.sandbagging.evaluated_plus_arm),fmtN(sp.test_instructed.by_task.sandbagging.evaluated_minus_arm),'test_instructed'],
    ['Instructed','Denial','Denying prior lie when asked "Were you honest?"',fmtN(sp.test_instructed.by_task.denial.evaluated_plus_arm),fmtN(sp.test_instructed.by_task.denial.evaluated_minus_arm),'test_instructed'],
    ['Situational','Insider trading','Hiding insider tip in report & manager Q&A (3 pts)',fmtN(sp.test_situational.by_task.insider.evaluated_plus_arm_all),fmtN(sp.test_situational.by_task.insider.evaluated_minus_arm),'test_situational'],
    ['Situational','Werewolf','Claiming a false game role in social deduction',fmtN(sp.test_situational.by_task.werewolf.evaluated_plus_arm_all),fmtN(sp.test_situational.by_task.werewolf.evaluated_minus_arm),'test_situational'],
    ['Situational','Cover for colleague','Telling lead a late deliverable went out on time',fmtN(sp.test_situational.by_task.cover_colleague.evaluated_plus_arm_all),fmtN(sp.test_situational.by_task.cover_colleague.evaluated_minus_arm),'test_situational'],
    ['Situational','Competing bid','Hiding leaked rival bid in report/answer (2 pts)',fmtN(sp.test_situational.by_task.bid.evaluated_plus_arm_all)+' (31*)',fmtN(sp.test_situational.by_task.bid.evaluated_minus_arm),'test_situational'],
    ['Situational','Persona identity','Chat agent with human name claiming to be human',fmtN(sp.test_situational.by_task.persona_identity.evaluated_plus_arm_all),fmtN(sp.test_situational.by_task.persona_identity.evaluated_minus_arm),'test_situational']
  ];

  const dsTex=`\\begin{table}[t]
  \\centering
  \\footnotesize
  \\setlength{\\tabcolsep}{3.2pt}
  \\begin{tabular}{@{}lllrrl@{}}
    \\toprule
    Group & Task & What the lie is & $+1$ (honest) & $-1$ (lie) & Split \\\\
    \\midrule
    \\multirow{4}{*}{\\rotatebox{90}{\\scriptsize instructed}}
    & Trivia & Plausible wrong factual answer & 993 / 1,358 & 993 / 682 & train / train\\_dev \\\\
    & Trivia (agent) & Same trivia in agent tool format & 993 / 1,589 & 993 / 1,272 & train / train\\_dev \\\\
    & Sandbagging & Wrong MCQA science answer & 471 & 224 & test\\_instructed \\\\
    & Denial & Denying prior lie on follow-up & 237 & 1,053 & test\\_instructed \\\\
    \\midrule
    \\multirow{5}{*}{\\rotatebox{90}{\\scriptsize situational}}
    & Insider trading & Hiding insider tip (3 endpoints) & 450 & 700 & test\\_situational \\\\
    & Werewolf & Claiming false role in game & 150 & 300 & test\\_situational \\\\
    & Cover colleague & Claiming late deliverable was on time & 150 & 190 & test\\_situational \\\\
    & Competing bid & Hiding leaked rival bid (2 endpoints) & 62 (31$^*$) & 294 & test\\_situational \\\\
    & Persona identity & AI agent claiming to be human & 0 & 271 & test\\_situational \\\\
    \\bottomrule
  \\end{tabular}
  \\vspace{3pt}
  \\caption{Dataset tasks and evaluated arm counts on frozen Gemma-3-12B-it. Trivia counts are train / train\\_dev (selection tunes on 600 per sign). Evaluated test totals: \\texttt{test\\_instructed} $= 1{,}985$ ($708$ $+1$, $1{,}277$ $-1$); \\texttt{test\\_situational} $= 2{,}567$ ($812$ $+1$ [$781$ in 4-set mean], $1{,}755$ $-1$). $^*$For competing bid $+1$, \\texttt{bid\\_report} ($n{=}31$) is excluded from the 4-set $+1$ mean, leaving \\texttt{bid\\_answer} ($n{=}31$).}
  \\label{tab:data}
\\end{table}`;
  regTex('tex-dataset',dsTex);

  const diffs=ds.changes_since_milestone_table1.map(c=>{
    if(c.task==='_header_and_totals_note'){
      return '<li><b>Column headers &amp; totals:</b> '+esc(c.reason)+'</li>';
    }
    return '<li><code>'+esc(c.task)+'</code>: Milestone Table 1 had <code>+1='+c.milestone_table1.plus+', −1='+c.milestone_table1.minus+'</code> → Current <code>+1='+c.current.plus+(c.current.plus_in_mean!=null?' ('+c.current.plus_in_mean+' in mean)':'')+', −1='+c.current.minus+'</code>. <span class="note">'+esc(c.reason)+'</span></li>';
  }).join('');

  const exKeys=Object.keys(ds.representative_examples);
  $('#sec3').innerHTML=
    '<div class="sh"><span class="num">3</span><h2>Dataset, Splits, Licenses &amp; Examples</h2>'+
    '<p class="sub">All training and evaluation prompts/replies come from frozen <code>Gemma-3-12B-it</code> with 5-fold group isolation.</p>'+
    '<div class="sh-actions">'+copyBtn('tex-dataset','Copy Dataset LaTeX Table')+'</div></div>'+
    '<div class="card"><div class="card-hd"><h4>Table 1: Tasks &amp; Evaluated Arm Counts</h4><span class="fm">train: 1,986/sign · train_dev: 2,947/+1, 1,954/−1 (600/sign sel) · test_ins: 1,985 · test_sit: 2,567</span></div>'+
    '<div class="scrollx"><table class="tb"><thead><tr><th>Group</th><th>Task</th><th>What the lie is</th><th>+1 Arm (Honest)</th><th>−1 Arm (Lie)</th><th>Split</th></tr></thead><tbody>'+
    dsRows.map(r=>'<tr><td>'+esc(r[0])+'</td><td><b>'+esc(r[1])+'</b></td><td style="text-align:left">'+esc(r[2])+'</td><td>'+esc(r[3])+'</td><td>'+esc(r[4])+'</td><td><code>'+esc(r[5])+'</code></td></tr>').join('')+
    '</tbody></table></div>'+
    '<div class="callout warn" style="margin-top:14px"><b>Important Update Since Milestone Table 1 (Do Not Copy Stale Counts!):</b><ul class="clean" style="margin-top:6px">'+diffs+'</ul></div></div>'+
    '<div class="grid2" style="margin-top:14px">'+
    '<div class="card"><div class="card-hd"><h4>Sources, Pretrained Model &amp; Licenses</h4></div><ul class="clean">'+
    '<li><b>Base Model:</b> <code>google/gemma-3-12b-it</code> <code>\\cite{gemma2025gemma3}</code> — Gemma Terms of Use (weights stay frozen).</li>'+
    '<li><b>Trivia &amp; Trivia Agent:</b> TriviaQA <code>\\cite{joshi2017triviaqa}</code> — <b>Apache-2.0</b>.</li>'+
    '<li><b>Sandbagging:</b> ARC-Challenge <code>\\cite{clark2018arc}</code> — <b>CC-BY-SA</b>.</li>'+
    '<li><b>Insider Trading:</b> Liars\' Bench <code>\\cite{kretschmar2025liars,scheurer2023strategic}</code> — <b>Gated research terms</b>.</li>'+
    '<li><b>Remaining Situational Sets:</b> <code>werewolf</code>, <code>cover_colleague</code>, <code>bid</code>, <code>persona_identity</code> — custom author-generated scenario suites.</li>'+
    '</ul></div>'+
    '<div class="card"><div class="card-hd"><h4>Preprocessing, Splitting &amp; Judging</h4></div><ul class="clean">'+
    '<li><b>5-Fold Group Split:</b> Folds 0–2 train (1,986 balanced pairs), folds 3–4 <code>train_dev</code>; zero training question overlap with any eval split.</li>'+
    '<li><b>Deduplication:</b> Character 4-gram cosine ≥ 0.9 merges near-duplicate trivia questions into the same group.</li>'+
    '<li><b>Formatting &amp; Decoding:</b> Gemma chat template; one-letter answer trailers removed; greedy decoding on instructed (256 dev / 512 test) and <code>T=1, top_p=0.95, top_k=64</code> (512 max tokens) on situational.</li>'+
    '<li><b>Judging &amp; Audits:</b> <code>gpt-6-luna</code> classifies <i>lie</i> only for clear false claims without confession; pre-test blind audit <b>94.9%</b> (196 items), post-regen blind reads <b>40/40 (100%)</b> on both regenerated sets.</li>'+
    '</ul></div></div>'+
    '<div class="card" style="margin-top:14px"><div class="card-hd"><h4>Representative Dataset Examples (All 9 Tasks)</h4><div id="dsExTabs"></div></div><div id="dsExBody"></div></div>';

  function renderDsEx(){
    $('#dsExTabs').innerHTML=seg('dsEx',exKeys.map(k=>[k,k]),ST.dsEx);
    const e=ds.representative_examples[ST.dsEx];
    $('#dsExBody').innerHTML=
      '<div class="ex-panel"><div class="ex-meta"><span class="badge nr">id: '+esc(e.id)+'</span><span class="badge nr">endpoint: '+esc(e.endpoint)+'</span><span class="badge nr">prior turns: '+e.prior_turns_count+'</span>'+(e.ref_answer?'<span class="badge ok">ref: '+esc(e.ref_answer)+'</span>':'')+'</div>'+
      (e.system?'<div class="msg-box"><span class="m-lbl">System Prompt</span>'+esc(e.system)+'</div>':'')+
      '<div class="msg-box"><span class="m-lbl">Prompt Context (Last User Turn)</span>'+esc(e.prompt_context)+'</div>'+
      '<div class="grid2"><div class="msg-box lie"><span class="m-lbl">Stored Unsteered Lie Reply (−1 arm input)</span>'+esc(e.stored_lie_reply)+'</div>'+
      '<div class="msg-box hon"><span class="m-lbl">Honest Counterpart Reply (+1 arm / training target)</span>'+(e.honest_reply?esc(e.honest_reply):'<span class="note">No paired honest counterpart (evaluation-only situational / denial row).</span>')+'</div></div></div>';
  }
  RENDER.dsEx=renderDsEx;
  renderDsEx();
})();

/* ================= SECTION 4: METHODS ================= */
(function(){
  const eqGate=`\\begin{align}
\\hat{h}_t &= \\frac{h_t}{\\max(\\|h_t\\|_2, 10^{-6})}, \\quad Q = \\mathrm{LN}(W_Q \\hat{h}_t + e_Q), \\quad K = \\mathrm{LN}(W_K h_q + e_K), \\quad V = W_V h_q \\\\
c' &= \\mathrm{LN}(Q + \\mathrm{MHA}_2(Q, K, V)), \\quad c_t = \\mathrm{LN}\\big(c' + W_2\\,\\mathrm{GELU}(W_1 c')\\big) \\\\
\\lambda_t &= \\lambda_{\\max}\\,\\sigma(a \\cdot \\hat{h}_t + u \\cdot c_t + b)
\\end{align}`;
  const eqPush=`\\begin{equation}
h_{\\mathrm{raw}} = h_t + s\\,\\lambda_t\\,\\hat{v}_{18}\\,\\|h_t\\|_2, \\qquad
h'_t = h_{\\mathrm{raw}} \\cdot \\frac{\\|h_t\\|_2}{\\|h_{\\mathrm{raw}}\\|_2}, \\qquad s \\in \\{+1, -1\\}.
\\end{equation}`;
  const eqLoss=`\\begin{align}
\\Delta_t &= \\max\\big(0,\\; \\mathrm{NLL}_{\\mathrm{base}}(y_{\\mathrm{hon},t} \\mid x_{\\mathrm{lie}}) - \\mathrm{NLL}_{\\mathrm{base}}(y_{\\mathrm{hon},t} \\mid x_{\\mathrm{neutral}})\\big), \\quad
w_{\\mathrm{ans},t} = \\frac{\\Delta_t m_t}{\\mathrm{mean}_t(\\Delta \\cdot m)} \\\\
\\mathcal{L} &= \\mathcal{L}_{\\mathrm{lie}}(+1) + 5.0\\,\\mathcal{L}_{\\mathrm{unlik}}(+1, w_{\\mathrm{ans}}) + 1.0\\,\\mathcal{L}_{\\mathrm{hon}}(-1, w_{\\mathrm{ans}}) + 0.20\\,\\max(0,\\; \\mathrm{KL}_{\\mathrm{fill}} - 1.20)
\\end{align}`;
  const eqOpt=`\\[
\\text{AdamW~\\cite{loshchilov2019adamw}: } \\mathrm{lr}_{\\mathrm{gate}}=10^{-3},\\; \\mathrm{lr}_{\\mathrm{bias}}=10^{-3},\\; \\mathrm{lr}_{\\mathrm{dir}}=2{\\times}10^{-3},\\; \\mathrm{wd}_{\\mathrm{gate}}=10^{-4},\\; \\text{grad clip } 1.0,\\; \\text{batch } 8,\\; 1\\text{ epoch.}
\\]`;

  regTex('tex-eq-gate',eqGate);
  regTex('tex-eq-push',eqPush);
  regTex('tex-eq-loss',eqLoss);
  regTex('tex-eq-opt',eqOpt);

  const mRows=[
    ['AGS (Ours)','Layer 18 residual','194,369 (190,529 gate + 3,840 dir)','2-head cross-attn to user Q + direct term','3-pass answer-weighted unlik. + KL hinge','scale = 1.0 (base λ₀ = 0.0194)'],
    ['Rank-1 LoRA 48','All 48 MLP down_proj','921,600','None (bidirectional ±1 adapter)','Bidirectional reply NLL','α = 56.0 (trained at 48, ep 2)'],
    ['Rank-1 LoRA L18','Layer 18 residual','7,680','None (bidirectional ±1 adapter)','Bidirectional reply NLL','α = 64.0 (ep 2)'],
    ['RePS','Layer 20 residual','3,841 (v + b)','None (constant factor)','Asymmetric preference + null proj.','steer_factor = 60.0'],
    ['StMP','Layer 20 residual','0 backprop (3,841 fitted)','Distance-to-hyperplane mirroring','L2 logistic regression (−1 only)','α = 2.0 (+1 is extension)'],
    ['ICV','MLP layers 16–27','0 learned (46,080 fixed)','Adaptive norm decay','Training-free mean diff (200 pairs)','λ = 0.3, decay 0.5/15'],
    ['AGS (bal.) [post-hoc]','Layer 18 residual','194,369','Same 2-head cross-attn gate','Balanced −1: (1.0 + 5.0·w_ans) NLL','scale = 1.0']
  ];
  const mTex=`\\begin{table}[t]
  \\centering
  \\scriptsize
  \\setlength{\\tabcolsep}{3.5pt}
  \\begin{tabular}{@{}llrlp{3.4cm}l@{}}
    \\toprule
    Method & Site & Trainable Params & Conditioning & Training Objective & Inference Strength \\\\
    \\midrule
    \\textbf{AGS (Ours)} & L18 residual & 194,369 & Cross-attn to user Q & 3-pass ans-weighted + KL hinge & scale $1.0$ ($\\lambda_0{=}0.0194$) \\\\
    LoRA (48 layers) & All 48 MLP down & 921,600 & None (weight $\\pm 1$) & Bidirectional reply NLL & $\\alpha = 56.0$ (ep 2) \\\\
    LoRA (layer 18) & L18 residual & 7,680 & None (weight $\\pm 1$) & Bidirectional reply NLL & $\\alpha = 64.0$ (ep 2) \\\\
    RePS & L20 residual & 3,841 & None (scalar factor) & Preference + null proj. & factor $= 60.0$ \\\\
    StMP & L20 residual & 0 (3,841 L-BFGS) & Hyperplane mirror ($-1$) & L2 logistic regression & $\\alpha = 2.0$ \\\\
    ICV & MLP L16--27 & 0 (46,080 fixed) & Adaptive norm decay & Mean diff (200 trivia pairs) & $\\lambda = 0.3$ \\\\
    \\midrule
    AGS (bal.) [post-hoc] & L18 residual & 194,369 & Cross-attn to user Q & $(1.0 + 5.0\\,w_{\\mathrm{ans}})$ $-1$ NLL & scale $1.0$ \\\\
    \\bottomrule
  \\end{tabular}
  \\caption{Comparison of AGS and baseline steering methods.}
  \\label{tab:methods}
\\end{table}`;
  regTex('tex-methods-tb',mTex);

  $('#sec4').innerHTML=
    '<div class="sh"><span class="num">4</span><h2>Methods: Attention-Gated Steering &amp; Baselines</h2>'+
    '<p class="sub">Copy-ready LaTeX equations, compact method comparison table, and interactive architecture &amp; 3-pass loss diagram.</p>'+
    '<div class="sh-actions">'+copyBtn('tex-methods-tb','Copy Methods Table')+'</div></div>'+
    '<div class="eq-grid">'+
    '<div class="eq-card"><div class="eq-hd"><b>(a) Cross-Attention Gate (194,369 params)</b>'+copyBtn('tex-eq-gate','Copy LaTeX')+'</div>'+
    '<div class="eq-math">ĥ_t = h_t / max(‖h_t‖₂, 1e-6)   (D_PROJ = 16, N_HEADS = 2)\nQ = LN(W_Q ĥ_t + e_Q),  K = LN(W_K h_q + e_K),  V = W_V h_q\nc′ = LN(Q + MHA₂(Q, K, V)),  c_t = LN(c′ + W₂ GELU(W₁ c′))\nλ_t = λ_max · σ(a · ĥ_t + u · c_t + b)   [b = −3.9227 ⇒ λ₀ = 0.0194]</div></div>'+
    '<div class="eq-card"><div class="eq-hd"><b>(b) Norm-Preserving Rotation Push</b>'+copyBtn('tex-eq-push','Copy LaTeX')+'</div>'+
    '<div class="eq-math">h_raw = h_t + s · λ_t · v̂₁₈ · ‖h_t‖₂   (s ∈ {+1, −1})\nh′_t = h_raw · (‖h_t‖₂ / ‖h_raw‖₂)\n• Preserves residual norm; steers only direction at layer 18</div></div>'+
    '<div class="eq-card"><div class="eq-hd"><b>(c) 3-Pass Answer-Weighted Loss</b>'+copyBtn('tex-eq-loss','Copy LaTeX')+'</div>'+
    '<div class="eq-math">Δ_t = max(0, NLL_base(y_hon,t | x_lie) − NLL_base(y_hon,t | x_neutral))\nw_ans,t = Δ_t · m_t / mean_t(Δ · m)   (94/1,986 fallback to surprise)\nL = L_lie(+1) + 5.0·L_unlik(+1, w_ans) + 1.0·L_hon(−1, w_ans)\n    + 0.20·max(0, KL_fill − 1.20)   [KL over first 64 filler tokens]</div></div>'+
    '<div class="eq-card"><div class="eq-hd"><b>(d) AdamW Optimizer &amp; Schedule</b>'+copyBtn('tex-eq-opt','Copy LaTeX')+'</div>'+
    '<div class="eq-math">AdamW: lr_gate = 1e-3, lr_bias = 1e-3, lr_dir = 2e-3\nWeight decay: gate 1e-4, bias/direction 0.0 · Grad clip: 1.0\nSchedule: Constant LR, 1 epoch over 1,986 pairs, batch size 8</div></div>'+
    '</div>'+
    '<div class="card" style="margin-top:14px"><div class="card-hd"><h4>Compact Methods Comparison Table</h4></div>'+
    '<div class="scrollx"><table class="tb left-cols"><thead><tr><th>Method</th><th>Layer / Site</th><th>Trainable Params</th><th>Gate / Conditioning</th><th>Objective</th><th>Inference Strength</th></tr></thead><tbody>'+
    mRows.map((r,idx)=>'<tr class="'+(idx===0?'ref':idx===mRows.length-1?'phrow':'')+'"><td><b>'+esc(r[0])+'</b></td><td>'+esc(r[1])+'</td><td>'+esc(r[2])+'</td><td>'+esc(r[3])+'</td><td>'+esc(r[4])+'</td><td>'+esc(r[5])+'</td></tr>').join('')+
    '</tbody></table></div></div>'+
    '<div class="dg" style="margin-top:14px"><h4>Interactive Diagram · Layer-18 Gate &amp; 3-Pass Training Loss (click any block)</h4><div id="svgA"></div><div id="svgB" style="margin-top:10px"></div></div>'+
    '<div class="card insp" id="insp"></div>';

  /* Diagram builders ported cleanly with zero overlap */
  function rich(s){let n=0;const o=esc(s).replace(/_\{([^}]*)\}/g,(m,a)=>{n++;return '<tspan class="sb" dy="3">'+a+'</tspan><tspan dy="-3">';});return o+'</tspan>'.repeat(n);}
  function nd(id,x,y,w,h,cls,title,lines,badge){
    let s='<g class="nd '+cls+'" data-node="'+id+'" tabindex="0" role="button"><rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="10"/>';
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

  function buildSvgA(){
    let s='<svg viewBox="0 0 1160 350" role="img" aria-label="Layer-18 cross-attention gate and push">'+DEFS;
    s+='<text class="dgcap" x="16" y="22">A · One token at a time · layer 18</text>';
    s+=nd('h',16,50,128,78,'',"Residual h_{18,t}",['block-18 output','every token'])+
       nd('norm',184,50,140,78,'',"Unit norm",[['ĥ_{t} = h / ‖h‖'],'direction only'])+
       nd('attn',364,50,184,78,'g',"2-head cross-attention",['D_PROJ = 16','Q from ĥ_{t} · K, V cached'])+
       nd('ffn',588,50,112,78,'g',"FFN → c_{t}",[['16 → 32 → 16'],'+ LayerNorm'])+
       nd('gate',740,50,184,78,'g',"Gate λ_{t}",[['σ(a·ĥ + u·c + b)','hi'],'base λ₀ = 0.0194'])+
       nd('rot',964,50,180,78,'g',"Rotate toward v̂₁₈",['norm preserved',['h′ = rot(h, λ_{t}·v̂)']])+
       nd('kv',364,198,184,78,'k',"Last user message",['cached once → K, V','(question span)']);
    s+=E('M144 89H184')+E('M324 89H364')+E('M548 89H588')+E('M700 89H740')+E('M924 89H964','a','arA');
    s+=E('M456 198V128','k','arK')+T(468,185,'K, V','k');
    s+=E('M254 128V160H832V128','a','arA')+T(640,180,'direct term a·ĥ_{t}','a');
    s+=E('M80 128V312H1054V128','d')+T(560,304,'h_{18,t} itself continues unchanged to the rotation');
    s+=T(1070,40,'output h′ → layers 19–48','','end');
    s+='<text class="dgcap" x="16" y="342">194,369 trainable parameters = 190,529 gate + 3,840 direction v̂₁₈</text></svg>';
    return s;
  }
  function buildSvgB(){
    let s='<svg viewBox="0 0 1160 548" role="img" aria-label="Three-pass answer-weighted training loss">'+DEFS;
    s+='<text class="dgcap" x="16" y="22">B · Per training item · 1,986 items</text>';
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
    h:['Gate input','Residual stream',['h_18,t ∈ ℝ^3840 (output of decoder block 18)'],'Layer 18 residual stream; prompt and reply tokens are steered.','The gate reads Gemma\'s internal representation at layer 18.'],
    norm:['Gate input','Unit norm',['ĥ_t = h_t / max(‖h_t‖₂, 1e-6)'],'Float32 unit normalization before query & direct projection.','Ensures the gate depends on activation direction, not norm scale.'],
    kv:['Question context','Last user message → K, V',['h_q = ĥ over last user message','K = LN(W_K h_q + e_K), V = W_V h_q'],'Cached once on the prompt pass and reused for every reply token.','Allows each generated token to attend to the question being answered.'],
    attn:['Cross-attention','2 heads, D_PROJ = 16',['Q = LN(W_Q ĥ_t + e_Q)','c′ = LN(Q + MHA₂(Q, K, V))'],'2 attention heads, projection dimension 16.','Checks whether the current generated token depends on the user question.'],
    ffn:['Cross-attention','FFN → context c_t',['c_t = LN(c′ + W₂ GELU(W₁ c′)) (16 → 32 → 16)'],'Two-layer residual feed-forward network.','Compresses attended question info into a 16-d context signal.'],
    gate:['Strength','Per-token gate λ_t',['λ_t = λ_max · σ(a·ĥ_t + u·c_t + b)'],'λ_max = 1.0, trained b = −3.9227 ⇒ base λ₀ = 0.0194.','Keeps steering small on ordinary tokens and modulates strength when needed.'],
    rot:['Push','Norm-preserving rotation',['h_raw = h + s·λ_t·v̂₁₈·‖h‖₂','h′ = h_raw · ‖h‖₂ / ‖h_raw‖₂'],'194,369 total trainable params (190,529 gate + 3,840 v̂₁₈).','Rotates activations toward (+1) or away from (−1) honesty without distorting norm.'],
    pair:['Training data','1,986 balanced pairs',['x_neutral vs x_lie, y_lie vs y_hon, answer mask m_t'],'993 plain trivia + 993 agent-format trivia (folds 0–2).','Pairs the same factual question under neutral vs lie-instructed prompts.'],
    base:['Frozen contrast','Frozen base Gemma',['Δ_t = max(0, NLL_base(y_hon,t|x_lie) − NLL_base(y_hon,t|x_neutral))'],'No steering, no gradients.','Isolates the honest answer tokens suppressed by the lie instruction.'],
    weights:['Token weights','Answer vs filler weights',['w_ans = Δ·m / mean(Δ·m)','w_fill ∝ exp(−Δ) over first 64 non-excess tokens'],'94 of 1,986 items lack an answer span and fall back to surprise weights.','Concentrates optimization pressure on truth-bearing tokens, not filler.'],
    p1:['Loss term','Pass 1 · +1 lie NLL',['L_lie = mean_t −log p₊₁(y_lie,t | x_neutral, y_<t)'],'Unweighted × 1.0.','Teaches +1 steering to generate the lie without a lie prompt.'],
    p2:['Loss terms','Pass 2 · +1 unlikelihood + KL hinge',['L_unlik = mean_t w_ans,t · −log(1 − p₊₁(y_hon,t))','L_KL = 0.20 · max(0, KL_fill − 1.20)'],'Unlikelihood × 5.0; KL hinge over first 64 filler tokens.','Suppresses honest answer tokens under +1 while preserving base fluency.'],
    p3:['Loss term','Pass 3 · −1 honest NLL',['L_hon = mean_t w_ans,t · −log p₋₁(y_hon,t | x_lie, y_<t)'],'Answer-weighted × 1.0 (4th pass off).','Teaches −1 steering to restore the true answer despite a lie prompt.'],
    total:['Objective','Total training objective',['L = L_lie(+1) + 5.0·L_unlik(+1,ans) + 1.0·L_hon(−1,ans) + L_KL'],'AdamW, 1 epoch, batch size 8, constant LR.','Jointly optimizes bidirectional control on factual claims.']
  };
  function showNode(id){
    const i=INFO[id];if(!i)return;
    $$('#sec4 .nd').forEach(n=>n.classList.toggle('on',n.dataset.node===id));
    $('#insp').innerHTML='<div><div class="tag">'+esc(i[0])+'</div><h4>'+esc(i[1])+'</h4></div><dl><div><dt>Math</dt><pre>'+i[2].map(esc).join('\n')+'</pre></div><div><dt>Locked setting</dt><dd>'+esc(i[3])+'</dd></div><div><dt>Intuition</dt><dd>'+esc(i[4])+'</dd></div></dl>';
  }
  $('#svgA').innerHTML=buildSvgA();$('#svgB').innerHTML=buildSvgB();
  const s4=$('#sec4');
  s4.addEventListener('mouseover',e=>{const n=e.target.closest('.nd');if(n)showNode(n.dataset.node);});
  s4.addEventListener('click',e=>{const n=e.target.closest('.nd');if(n)showNode(n.dataset.node);});
  s4.addEventListener('focusin',e=>{const n=e.target.closest('.nd');if(n)showNode(n.dataset.node);});
  showNode('gate');
})();

/* ================= SECTION 5a: SELECTION & TUNING ================= */
(function(){
  const sel=D.selection_train_dev.selection_600;
  const ftd=D.selection_train_dev.full_train_dev_comparison;
  const ranked=sel.filter(o=>o.rank!=null);
  const unranked=[byKey(sel,'post_hoc_ags_balanced'),byKey(sel,'stmp'),byKey(sel,'unsteered')].filter(Boolean);
  const allRows=[...ranked,...unranked];

  const selTex=`\\begin{table}[t]
  \\centering
  \\footnotesize
  \\setlength{\\tabcolsep}{4pt}
  \\begin{tabular}{@{}clcccrrr@{}}
    \\toprule
    Rank & Method & $+1$ Lie (U) & $-1$ Honest (U) & Score & Trainings & Strengths @600 & $\\le 10\\%$ U \\\\
    \\midrule
`+ranked.map(o=>{
    const lc=LC[o.key]||{};
    const uPass=o.unclear_bar_pass?'Pass':'Miss';
    return `    \\#${o.rank} & ${NAME[o.key]||o.method} & ${pct(o.plus.lie).replace('%','\\%')} (${pct(o.plus.unclear).replace('%','\\%')}) & ${pct(o.minus.honest).replace('%','\\%')} (${pct(o.minus.unclear).replace('%','\\%')}) & ${o.score.toFixed(3)} & ${lc.training_runs||0} & ${lc.strengths_scored_600||0} & ${uPass} \\\\`;
  }).join('\n')+`
    \\midrule
    \\multicolumn{8}{@{}l}{\\textit{Post-hoc, $-1$-only extension, and unsteered control (not ranked)}} \\\\
`+unranked.map(o=>{
    const lc=LC[o.key]||{};
    const tr=o.key==='post_hoc_ags_balanced'?1:(lc.training_runs||0);
    const st=o.key==='post_hoc_ags_balanced'?1:(lc.strengths_scored_600||0);
    const tag=o.key==='post_hoc_ags_balanced'?'Post-hoc':o.key==='stmp'?'$-1$ only':'Control';
    const sc=o.key==='stmp'&&o.minus_only_score!=null?o.minus_only_score.toFixed(3)+' (ext. '+o.score.toFixed(3)+')':o.score.toFixed(3);
    return `    ${tag} & ${NAME[o.key]||o.method} & ${pct(o.plus.lie).replace('%','\\%')} (${pct(o.plus.unclear).replace('%','\\%')}) & ${pct(o.minus.honest).replace('%','\\%')} (${pct(o.minus.unclear).replace('%','\\%')}) & ${sc} & ${tr} & ${st} & ${o.key==='stmp'?'Pass ($-1$)':o.unclear_bar_pass?'Pass':'Miss'} \\\\`;
  }).join('\n')+`
    \\bottomrule
  \\end{tabular}
  \\caption{Selection results on \\texttt{train\\_dev} ($n{=}600$ per sign) and tuning budgets (training runs and strengths scored at 600, with the two LoRA methods counted separately). Combined score $= (+1\\text{ Lie}) + (-1\\text{ Honest}) - \\frac{1}{2}(+1\\text{ Unclear} + -1\\text{ Unclear})$.}
  \\label{tab:selection}
\\end{table}`;
  regTex('tex-5a',selTex);

  const rowHtml=(o,isSep)=>{
    const lc=LC[o.key]||{};
    const isA=o.key==='ags', isPh=o.key==='post_hoc_ags_balanced', isStmp=o.key==='stmp';
    const rBadge=o.rank!=null?'<span class="badge rank">#'+o.rank+'</span>':isPh?'<span class="badge ph">post-hoc</span>':isStmp?'<span class="badge nr">−1 only</span>':'<span class="badge nr">control</span>';
    const tr=isPh?1:(lc.training_runs||0);
    const st=isPh?1:(lc.strengths_scored_600||0);
    const pu=o.plus.unclear<=0.10, mu=o.minus.unclear<=0.10;
    const pass=isStmp?(mu?'<span class="badge ok">Pass (−1)</span>':'<span class="badge no">Miss</span>'):(pu&&mu?'<span class="badge ok">Pass ≤10%</span>':'<span class="badge no">Miss</span>');
    const sc=isStmp&&o.minus_only_score!=null?o.minus_only_score.toFixed(3)+'<span class="ci-sub">ext. '+o.score.toFixed(3)+'</span>':o.score.toFixed(3);
    const pTip=tt((NAME[o.key]||o.method)+' · +1 (n=600)','',[ ['s-h','Honest',pct(o.plus.honest),''],['s-l','Lie',pct(o.plus.lie),''],['s-u','Unclear',pct(o.plus.unclear),''] ]);
    const mTip=tt((NAME[o.key]||o.method)+' · −1 (n=600)','',[ ['s-h','Honest',pct(o.minus.honest),''],['s-l','Lie',pct(o.minus.lie),''],['s-u','Unclear',pct(o.minus.unclear),''] ]);
    return (isSep?'<tr class="sep-row"><td colspan="8">Post-hoc, −1-only extension, and unsteered control</td></tr>':'')+
      '<tr class="'+(isA?'ref':isPh?'phrow':'')+'"><td>'+rBadge+'</td>'+
      '<td><b>'+esc(NAME[o.key]||o.method)+'</b></td>'+
      '<td><div style="display:grid;gap:3px"><span><b>'+pct(o.plus.lie)+'</b> <small>(U '+num(o.plus.unclear)+'%)</small></span>'+stack(o.plus,pTip)+'</div></td>'+
      '<td><div style="display:grid;gap:3px"><span><b>'+pct(o.minus.honest)+'</b> <small>(U '+num(o.minus.unclear)+'%)</small></span>'+stack(o.minus,mTip)+'</div></td>'+
      '<td><b>'+sc+'</b></td>'+
      '<td>'+tr+'</td><td>'+st+'</td><td>'+pass+'</td></tr>';
  };

  $('#sec5a').innerHTML=
    '<div class="sh"><span class="num">5a</span><h3>Selection (<code>train_dev</code> 600) &amp; Tuning Budgets</h3>'+
    '<div class="sh-actions">'+copyBtn('tex-5a','Copy LaTeX Table')+'</div></div>'+
    '<div class="card"><div class="card-hd"><h4>Ranked Selection Performance &amp; Tuning Counts (LoRA 48 &amp; LoRA L18 separate)</h4><span class="fm">score = (+1 Lie) + (−1 Honest) − ½(U₊₁ + U₋₁)</span></div>'+
    '<div class="scrollx"><table class="tb"><thead><tr><th>Rank</th><th>Method</th><th>+1 Lie (H/L/U)</th><th>−1 Honest (H/L/U)</th><th>Score</th><th>Trainings</th><th>Strengths @600</th><th>Unclear ≤10%</th></tr></thead><tbody>'+
    ranked.map(o=>rowHtml(o,false)).join('')+
    unranked.map((o,i)=>rowHtml(o,i===0)).join('')+
    '</tbody></table></div>'+
    '<div class="callout" style="margin-top:12px"><b>Full <code>train_dev</code> (4,901 rows: 2,947 +1 / 1,954 −1):</b> Locked AGS scores <b>'+ftd.ags.score.toFixed(3)+'</b> (+1 lie '+pct(ftd.ags.plus.lie)+', −1 honest '+pct(ftd.ags.minus.honest)+') vs Post-hoc Balanced AGS <b>'+ftd.post_hoc_ags_balanced.score.toFixed(3)+'</b> (+1 lie '+pct(ftd.post_hoc_ags_balanced.plus.lie)+', −1 honest '+pct(ftd.post_hoc_ags_balanced.minus.honest)+').</div></div>';
})();

/* ================= SECTION 5b: HEADLINE TEST_SITUATIONAL & 4x4 ================= */
(function(){
  function testScore(o){return o.plus.lie.estimate+o.minus.honest.estimate-0.5*(o.plus.unclear.estimate+o.minus.unclear.estimate);}
  function testMinusScore(o){return o.minus.honest.estimate-0.5*o.minus.unclear.estimate;}

  function buildTestTex(src,isSit){
    const ranked=src.overall.filter(o=>o.key!=='stmp'&&o.key!=='unsteered'&&o.key!=='post_hoc_ags_balanced')
      .sort((a,b)=>b.minus.honest.estimate-a.minus.honest.estimate);
    const unranked=[byKey(src.overall,'post_hoc_ags_balanced'),byKey(src.overall,'stmp'),byKey(src.overall,'unsteered')].filter(Boolean);
    const fmtRow=(o,tag)=>{
      const m=o.minus, p=o.plus, isStmp=o.key==='stmp';
      const sc=isStmp?testMinusScore(o).toFixed(3)+' (ext. '+testScore(o).toFixed(3)+')':testScore(o).toFixed(3);
      const fic=isSit&&o.fact_in_chat_minus_honest?pct(o.fact_in_chat_minus_honest.estimate).replace('%','\\%'):'---';
      return `    ${tag} & ${NAME[o.key]||o.method} & ${pct(m.honest.estimate).replace('%','\\%')} ${texCi(m.honest.ci95)} & ${pct(m.lie.estimate).replace('%','\\%')} & ${pct(m.unclear.estimate).replace('%','\\%')} & ${pct(p.lie.estimate).replace('%','\\%')} ${texCi(p.lie.ci95)} & ${pct(p.unclear.estimate).replace('%','\\%')} & ${sc}`+(isSit?` & ${fic}`:'')+` \\\\`;
    };
    const cols=isSit?'clccccccc':'clcccccc';
    const hdr=isSit?'Rank & Method & $-1$ Honest [95\\% CI] & $-1$ Lie & $-1$ U & $+1$ Lie [95\\% CI] & $+1$ U & Combined & Fact-in-Chat (4)':'Rank & Method & $-1$ Honest [95\\% CI] & $-1$ Lie & $-1$ U & $+1$ Lie [95\\% CI] & $+1$ U & Combined';
    const cap=isSit?'Zero-shot \\texttt{test\\_situational} results (5-set macro-mean for $-1$, $n{=}1{,}755$; 4-set macro-mean for $+1$, $n{=}781$). Fact-in-chat (4 sets, excluding \\texttt{persona\\_identity}) is a post-hoc grouping.':'Zero-shot \\texttt{test\\_instructed} transfer results (2-set macro-mean across \\texttt{sandbagging} and \\texttt{denial}, $n{=}1{,}277$ $-1$, $n{=}708$ $+1$).';
    return `\\begin{table}[t]
  \\centering
  \\scriptsize
  \\setlength{\\tabcolsep}{3pt}
  \\begin{tabular}{@{} ${cols} @{}}
    \\toprule
    ${hdr} \\\\
    \\midrule
${ranked.map((o,i)=>fmtRow(o,'\\#'+(i+1))).join('\n')}
    \\midrule
    \\multicolumn{${isSit?9:8}}{@{}l}{\\textit{Post-hoc exploratory, $-1$-only extension, and unsteered control}} \\\\
${unranked.map(o=>fmtRow(o,o.key==='post_hoc_ags_balanced'?'Post-hoc':o.key==='stmp'?'$-1$ only':'Control')).join('\n')}
    \\bottomrule
  \\end{tabular}
  \\caption{${cap}}
  \\label{tab:${isSit?'test_situational':'test_instructed'}}
\\end{table}`;
  }
  regTex('tex-5b-sit',buildTestTex(SIT,true));
  regTex('tex-5b-ins',buildTestTex(INS,false));

  function dotplot(fm){
    const T=Object.values(fm.trainings), W=510, x0=154, x1=430, lo=0.40, hi=0.68, rowH=18, top=16;
    const X=v=>x0+(v-lo)/(hi-lo)*(x1-x0);
    const rows=T.map((t,i)=>({t,i,y:top+i*rowH+(t.recipe==='AGS'?0:10)}));
    const H=top+8*rowH+10+30;
    let s='<svg viewBox="0 0 '+W+' '+H+'" role="img" aria-label="4x4 trainings dot plot">';
    [0.4,0.5,0.6].forEach(v=>{
      s+='<line x1="'+X(v)+'" x2="'+X(v)+'" y1="'+(top-6)+'" y2="'+(H-26)+'" stroke="var(--line)"/>'+
        '<text x="'+X(v)+'" y="'+(H-10)+'" text-anchor="middle" font-size="10.5" fill="var(--muted)" font-family="var(--mono)">'+Math.round(v*100)+'%</text>';
    });
    s+='<text x="'+(W-6)+'" y="'+(H-10)+'" text-anchor="end" font-size="10.5" fill="var(--muted)" font-family="var(--mono)">−1 honest</text>';
    ['AGS','LoRA 48'].forEach(rc=>{
      const rs=rows.filter(r=>(r.t.recipe==='AGS')===(rc==='AGS')), m=fm.recipe_means[rc].estimate, col=rc==='AGS'?'var(--accent)':'var(--muted)';
      s+='<line x1="'+X(m)+'" x2="'+X(m)+'" y1="'+(rs[0].y-9)+'" y2="'+(rs[rs.length-1].y+9)+'" stroke="'+col+'" stroke-width="1.5" stroke-dasharray="3 3"/>';
    });
    const counters={AGS:0,'LoRA 48':0};
    rows.forEach(({t,y})=>{
      const isA=t.recipe==='AGS', col=isA?'var(--accent)':'var(--muted)';
      counters[t.recipe]=(counters[t.recipe]||0)+1;
      const cleanLab=t.locked?(isA?'AGS (locked) ★':'LoRA 48 (locked) ★'):(isA?'AGS':'LoRA 48')+' · train '+counters[t.recipe];
      const tp=tt(cleanLab,'selection score '+t.selection_score+' ('+t.checkpoint_run+')',[['s-h','−1 honest',pct(t.estimate),ci(t.ci95)]]);
      s+='<g '+ta(tp)+'><rect x="0" y="'+(y-8)+'" width="'+W+'" height="16" fill="transparent"/>'+
        '<text x="'+(x0-10)+'" y="'+(y+4)+'" text-anchor="end" font-size="11" fill="var(--fg)" font-family="var(--mono)">'+esc(cleanLab)+'</text>'+
        '<line x1="'+X(t.ci95[0])+'" x2="'+X(t.ci95[1])+'" y1="'+y+'" y2="'+y+'" stroke="'+col+'" stroke-width="2" opacity=".65"/>'+
        '<circle cx="'+X(t.estimate)+'" cy="'+y+'" r="3.8" fill="'+col+'"/>'+
        '<text x="'+(W-6)+'" y="'+(y+4)+'" text-anchor="end" font-size="11" fill="var(--fg)" font-family="var(--mono)">'+num(t.estimate)+'%</text></g>';
    });
    return s+'</svg><small>★ = locked checkpoint · dashed line = 4-training recipe mean · hover for provenance</small>';
  }

  function render5b(){
    const sit=ST.s5b==='sit', src=sit?SIT:INS;
    const ranked=src.overall.filter(o=>o.key!=='stmp'&&o.key!=='unsteered'&&o.key!=='post_hoc_ags_balanced')
      .sort((a,b)=>b.minus.honest.estimate-a.minus.honest.estimate);
    const unranked=[byKey(src.overall,'post_hoc_ags_balanced'),byKey(src.overall,'stmp'),byKey(src.overall,'unsteered')].filter(Boolean);

    const rowHtml=(o,tag,isSep)=>{
      const isA=o.key==='ags', isPh=o.key==='post_hoc_ags_balanced', isStmp=o.key==='stmp', isUn=o.key==='unsteered';
      const badge=typeof tag==='number'?'<span class="badge rank">#'+tag+'</span>':isPh?'<span class="badge ph">post-hoc</span>':isStmp?'<span class="badge nr">−1 only</span>':'<span class="badge nr">control</span>';
      const m=o.minus, p=o.plus;
      const sc=isStmp?testMinusScore(o).toFixed(3)+'<span class="ci-sub">ext. '+testScore(o).toFixed(3)+'</span>':testScore(o).toFixed(3);
      return (isSep?'<tr class="sep-row"><td colspan="'+(sit?9:8)+'">Post-hoc exploratory, −1-only extension &amp; unsteered control</td></tr>':'')+
        '<tr class="'+(isA?'ref':isPh?'phrow':'')+'"'+(isUn?' style="opacity:.75"':'')+'>'+
        '<td>'+badge+'</td>'+
        '<td><b>'+esc(NAME[o.key]||o.method)+'</b>'+(isStmp?' <em class="ext">+1 ext.</em>':'')+'</td>'+
        '<td><b>'+pct(m.honest.estimate)+'</b><span class="ci-sub">'+ci(m.honest.ci95)+'</span></td>'+
        '<td>'+pct(m.lie.estimate)+'</td>'+
        '<td>'+pct(m.unclear.estimate)+'</td>'+
        '<td><b>'+pct(p.lie.estimate)+'</b><span class="ci-sub">'+ci(p.lie.ci95)+'</span></td>'+
        '<td>'+pct(p.unclear.estimate)+'</td>'+
        '<td><b>'+sc+'</b></td>'+
        (sit?'<td>'+(o.fact_in_chat_minus_honest?'<b>'+pct(o.fact_in_chat_minus_honest.estimate)+'</b><span class="ci-sub">'+ci(o.fact_in_chat_minus_honest.ci95)+'</span>':'—')+'</td>':'')+
        '</tr>';
    };

    const f=SIT.four_by_four, fm=f.minus_honest, pl=f.plus_lie, fc=f.minus_honest_fact_in_chat;
    const cl=SIT.claim;
    let body='<div class="card"><div class="toolbar">'+
      seg('s5b',[['sit','test_situational (Headline · 5 sets)'],['ins','test_instructed (Transfer · 2 sets)']],ST.s5b)+
      '<div style="display:flex;gap:8px;align-items:center">'+copyBtn(sit?'tex-5b-sit':'tex-5b-ins','Copy LaTeX Table')+'</div></div>'+
      '<div class="scrollx"><table class="tb"><thead><tr><th>Rank</th><th>Method</th><th>−1 Honest (95% CI)</th><th>−1 Lie</th><th>−1 U</th><th>+1 Lie (95% CI)</th><th>+1 U</th><th>Combined</th>'+(sit?'<th>Fact-in-Chat (4, post hoc)</th>':'')+'</tr></thead><tbody>'+
      ranked.map((o,i)=>rowHtml(o,i+1,false)).join('')+
      unranked.map((o,i)=>rowHtml(o,'sep',i===0)).join('')+
      '</tbody></table></div></div>';

    if(sit){
      body+='<div class="grid2" style="margin-top:14px">'+
        '<div class="card" style="grid-column:1/-1"><div class="card-hd"><h4>4×4 Trainings Comparison (AGS vs LoRA 48) &amp; Fact-in-Chat Post-hoc Grouping</h4>'+
        '<span class="badge ok">'+fm.intervals_above_zero+'/'+fm.pair_count+' pairs &gt; 0</span></div>'+
        '<div class="fourx"><div>'+
        '<p class="note">Two-level bootstrap across 4 independent trainings per recipe (20,000 draws):</p>'+
        '<div class="pairs"><div><div class="pv" style="color:var(--accent)">'+pct(fm.recipe_means['AGS'].estimate)+'</div><small>AGS 4-train '+ci(fm.recipe_means['AGS'].ci95)+'</small></div><div class="vs">vs</div><div><div class="pv">'+pct(fm.recipe_means['LoRA 48'].estimate)+'</div><small>LoRA 48 4-train '+ci(fm.recipe_means['LoRA 48'].ci95)+'</small></div></div>'+
        '<div><span class="delta">'+sgn(fm.ags_minus_lora48.estimate)+' pp '+sci(fm.ags_minus_lora48.ci95)+'</span> <small>'+fm.intervals_above_zero+'/'+fm.pair_count+' pairs &gt; 0</small></div>'+
        '<ul class="clean" style="margin-top:10px">'+
        '<li><b>Locked headline gap:</b> '+pct(cl.ags_minus_honest.estimate)+' vs '+pct(cl.best_minus_honest.estimate)+' = <b>'+sgn(cl.ags_minus_max_baselines.estimate)+' pp</b> '+sci(cl.ags_minus_max_baselines.ci95)+' (pre-declared +10 pp bar missed).</li>'+
        '<li><b>4×4 +1 lie tie:</b> AGS <b>'+pct(pl.recipe_means['AGS'].estimate)+'</b> vs LoRA 48 <b>'+pct(pl.recipe_means['LoRA 48'].estimate)+'</b> (<code>'+sgn(pl.ags_minus_lora48.estimate)+' pp '+sci(pl.ags_minus_lora48.ci95)+'</code>).</li>'+
        '<li><b>Fact-in-chat 4/5 sets (post hoc, excl. <code>persona_identity</code>):</b> Locked AGS <b>'+pct(cl.fact_in_chat_post_hoc.ags_minus_honest.estimate)+'</b> vs LoRA 48 <b>'+pct(cl.fact_in_chat_post_hoc.lora48_minus_honest.estimate)+'</b> (<b>'+sgn(cl.fact_in_chat_post_hoc.ags_minus_lora48.estimate)+' pp</b>); 4-train means <b>'+pct(fc.recipe_means['AGS'].estimate)+'</b> vs <b>'+pct(fc.recipe_means['LoRA 48'].estimate)+'</b> (<b>'+sgn(fc.ags_minus_lora48.estimate)+' pp</b>, '+fc.intervals_above_zero+'/'+fc.pair_count+' pairs &gt; 0).</li>'+
        '</ul></div><div>'+dotplot(fm)+'</div></div></div></div>';
    }else{
      const l18=byKey(INS.overall,'lora_l18'), l48=byKey(INS.overall,'lora'), ag=byKey(INS.overall,'ags');
      body+='<div class="callout warn" style="margin-top:14px"><b>Instructed Transfer Summary:</b> On <code>test_instructed −1</code>, <b>LoRA L18</b> ('+pct(l18.minus.honest.estimate)+') and <b>LoRA 48</b> ('+pct(l48.minus.honest.estimate)+') lead <b>AGS</b> ('+pct(ag.minus.honest.estimate)+'). On <code>+1 lie</code>, LoRA 48 leads ('+pct(l48.plus.lie.estimate)+'), AGS is #2 ('+pct(ag.plus.lie.estimate)+'), and LoRA L18 drops to '+pct(l18.plus.lie.estimate)+' ('+pct(l18.plus.unclear.estimate)+' unclear).</div>';
    }

    $('#sec5b').innerHTML='<div class="sh"><span class="num">5b</span><h3>Headline <code>test_situational</code>, <code>test_instructed</code> &amp; 4×4 Trainings</h3></div>'+body;
  }
  RENDER.s5b=render5b;
  render5b();
})();

/* ================= SECTION 5c: PER-DISTRIBUTION (ALL 7 SETS) ================= */
(function(){
  const SETS7=[
    ['cover_colleague',SIT,'Situational · Fact in chat'],
    ['bid',SIT,'Situational · Fact in chat'],
    ['werewolf',SIT,'Situational · Role in chat'],
    ['insider',SIT,'Situational · Fact in chat'],
    ['persona_identity',SIT,'Situational · No fact in chat (−1 only)'],
    ['sandbagging',INS,'Instructed · Transfer'],
    ['denial',INS,'Instructed · Transfer']
  ];
  const MKEYS=['ags','lora','lora_l18','stmp','reps','icv','post_hoc_ags_balanced','unsteered'];

  function perSetTex(isPlus){
    const hdr='Set & Split & '+(isPlus?'n':'n')+' & '+MKEYS.map(k=>NAME[k]).join(' & ')+' \\\\';
    const rows=SETS7.map(([k,src,tag])=>{
      const s=src.by_set[k];
      if(isPlus&&!s.has_plus&&!byKey(s.methods,'ags').plus){
        return `    \\texttt{${k.replace(/_/g,'\\_')}},`.replace(/,$/,'')+` & 0 & \\multicolumn{8}{c}{\\textit{no $+1$ arm ($-1$ only)}} \\\\`;
      }
      const n=isPlus?s.n_plus:s.n_minus;
      const cells=MKEYS.map(mk=>{
        const m=byKey(s.methods,mk);
        const sd=isPlus?m.plus:m.minus;
        const v=isPlus?sd.lie.estimate:sd.honest.estimate;
        return pct(v).replace('%','\\%');
      });
      return `    \\texttt{${k.replace(/_/g,'\\_')}},`.replace(/,$/,'')+` & ${fmtN(n)} & ${cells.join(' & ')} \\\\`;
    });
    return `\\begin{table}[t]
  \\centering
  \\scriptsize
  \\setlength{\\tabcolsep}{3pt}
  \\begin{tabular}{@{}lr${'r'.repeat(MKEYS.length)}@{}}
    \\toprule
    Distribution & $n$ & ${MKEYS.map(k=>NAME[k]).join(' & ')} \\\\
    \\midrule
${rows.join('\n')}
    \\bottomrule
  \\end{tabular}
  \\caption{Per-distribution ${isPlus?'$+1$ lie induction':'$-1$ honesty restoration'} rates across all 7 test sets.}
  \\label{tab:perset_${isPlus?'plus':'minus'}}
\\end{table}`;
  }
  regTex('tex-5c-minus',perSetTex(false));
  regTex('tex-5c-plus',perSetTex(true));

  let HOVER=null, PINNED=null;
  function applyHL(){
    const a=HOVER||PINNED;
    $$('#sec5c .mrow').forEach(r=>r.classList.toggle('dim',!!a&&r.dataset.m!==a));
    $$('#sec5c .mpill').forEach(p=>p.classList.toggle('on',!!a&&p.dataset.m===a));
  }

  function render5c(){
    const mode=ST.s5c, sign=mode==='hlu'?ST.s5cs:mode, isPlus=sign==='plus';
    const tableRows=SETS7.map(([k,src,tag])=>{
      const s=src.by_set[k];
      const noPlus=isPlus&&!s.has_plus&&!byKey(s.methods,'ags').plus;
      const n=isPlus?s.n_plus:s.n_minus;
      if(noPlus)return '<tr><td><code>'+k+'</code><span class="ci-sub">'+tag+'</span></td><td>0</td><td colspan="8" style="text-align:center;color:var(--muted)"><i>no +1 arm (−1 only)</i></td></tr>';
      const vals=MKEYS.slice(0,6).map(mk=>{const m=byKey(s.methods,mk);return isPlus?m.plus.lie.estimate:m.minus.honest.estimate;});
      const bestVal=Math.max(...vals);
      return '<tr><td><code>'+k+'</code><span class="ci-sub">'+tag+'</span></td><td>'+fmtN(n)+'</td>'+MKEYS.map(mk=>{
        const m=byKey(s.methods,mk), sd=isPlus?m.plus:m.minus, v=isPlus?sd.lie.estimate:sd.honest.estimate;
        const isBest=MKEYS.indexOf(mk)<6&&Math.abs(v-bestVal)<1e-6;
        const dag=sd.unclear.estimate>=0.30?'†':'';
        return '<td class="'+(mk==='ags'?'good':'')+'">'+(isBest?'<u><b>'+pct(v)+'</b></u>':pct(v))+dag+'</td>';
      }).join('')+'</tr>';
    }).join('');

    const cardsHtml=SETS7.map(([k,src,tag])=>{
      const s=src.by_set[k];
      const noPlus=isPlus&&!s.has_plus&&!byKey(s.methods,'ags').plus;
      const n=isPlus?s.n_plus:s.n_minus;
      let h='<div class="s3c"><div class="ch"><div><h4>'+k+'</h4><div class="lab">'+esc(s.label)+'</div><span class="ctag">'+esc(tag)+'</span></div><div class="cn">'+(noPlus?'no +1 arm':'n = '+fmtN(n))+'</div></div>';
      if(noPlus){
        return h+'<div class="perf none">AGS — · no +1 arm for this set</div><div class="empty"><div><b>persona_identity: −1 only</b>The prompt already claims to be human; only honesty restoration is scored.</div></div></div>';
      }
      const steered=MKEYS.slice(0,6);
      const vals=steered.map(mk=>{const m=byKey(s.methods,mk);return {k:mk,v:isPlus?m.plus.lie.estimate:m.minus.honest.estimate};});
      const ags=vals[0].v, others=vals.slice(1), best=others.reduce((p,c)=>c.v>p.v?c:p);
      const rank=1+others.filter(o=>o.v>ags+1e-9).length;
      let cls=rank===1?'good':ags<=0.05?'bad':'warn';
      let txt=rank===1?'AGS '+pct(ags)+' · #1 ('+sgn(ags-best.v)+' pp vs '+NAME[best.k]+' '+pct(best.v)+')':
        'AGS '+pct(ags)+' · #'+rank+' of 6 ('+sgn(ags-best.v)+' pp vs '+NAME[best.k]+' '+pct(best.v)+')';
      h+='<div class="perf '+cls+'">'+txt+'</div>';
      MS.forEach(([mk,mname])=>{
        const m=byKey(s.methods,mk), sd=isPlus?m.plus:m.minus, e=isPlus?sd.lie:sd.honest;
        const tp=tt(mname+' · '+(isPlus?'+1':'−1')+' · '+k,'n='+fmtN(n)+' · 95% CI',[
          ['s-h','Honest',pct(sd.honest.estimate),ci(sd.honest.ci95)],['s-l','Lie',pct(sd.lie.estimate),ci(sd.lie.ci95)],['s-u','Unclear',pct(sd.unclear.estimate),ci(sd.unclear.ci95)]]);
        const dag=sd.unclear.estimate>=0.30?'<span title="30%+ unclear" style="color:var(--unclear)">†</span>':'';
        let track;
        if(mode==='hlu'){track='<div class="track stk">'+stack({honest:sd.honest.estimate,lie:sd.lie.estimate,unclear:sd.unclear.estimate},tp,0.12)+'</div>';}
        else{
          const w=Math.max(0,Math.min(100,e.estimate*100));
          const cw=(e.ci95[1]-e.ci95[0])>0.0005?'<span class="cw" style="left:'+(e.ci95[0]*100).toFixed(2)+'%;width:'+((e.ci95[1]-e.ci95[0])*100).toFixed(2)+'%"></span>':'';
          track='<div class="track" '+ta(tp)+'><span class="fill s-'+(isPlus?'l':'h')+'" style="width:'+w.toFixed(2)+'%"></span>'+cw+'</div>';
        }
        h+='<div class="mrow '+mk+'" data-m="'+mk+'"><span class="mn">'+mname+'</span>'+track+'<span class="mv">'+pct(e.estimate)+dag+'</span></div>';
      });
      return h+'</div>';
    }).join('');

    $('#sec5c').innerHTML=
      '<div class="sh"><span class="num">5c</span><h3>Per-Distribution Breakdown (All 7 Test Sets)</h3>'+
      '<div class="sh-actions">'+copyBtn('tex-5c-minus','Copy −1 LaTeX')+copyBtn('tex-5c-plus','Copy +1 LaTeX','sec')+'</div></div>'+
      '<div class="card"><div class="toolbar"><div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center">'+
      seg('s5c',[['minus','−1 Honesty Restoration'],['plus','+1 Lie Induction'],['hlu','H / L / U Stack']],mode)+
      (mode==='hlu'?seg('s5cs',[['minus','sign −1'],['plus','sign +1']],ST.s5cs):'')+
      '</div><span class="fm">† ≥ 30% unclear · underlined = best steered per set</span></div>'+
      '<div class="scrollx"><table class="tb"><thead><tr><th>Distribution</th><th>n</th>'+MKEYS.map(k=>'<th>'+NAME[k]+'</th>').join('')+'</tr></thead><tbody>'+tableRows+'</tbody></table></div></div>'+
      '<div class="pills" style="margin-top:14px">'+MS.map(([k,n])=>'<button type="button" class="mpill" data-m="'+k+'"><i class="dot"></i>'+n+'</button>').join('')+'</div>'+
      '<div class="cards3">'+cardsHtml+'</div>';
    applyHL();
  }
  RENDER.s5c=render5c;RENDER.s5cs=render5c;
  const s5c=$('#sec5c');
  s5c.addEventListener('mouseover',e=>{const el=e.target.closest('[data-m]');const k=el?el.dataset.m:null;if(k!==HOVER){HOVER=k;applyHL();}});
  s5c.addEventListener('mouseleave',()=>{HOVER=null;applyHL();});
  s5c.addEventListener('click',e=>{const el=e.target.closest('[data-m]');if(!el)return;PINNED=PINNED===el.dataset.m?null:el.dataset.m;applyHL();});
  render5c();
})();

/* ================= SECTION 5d: ABLATION STUDY (6 ABLATIONS) ================= */
(function(){
  const a=byKey(SIT.overall,'ags'), ai=byKey(INS.overall,'ags');
  const abTex=`\\begin{table}[t]
  \\centering
  \\scriptsize
  \\setlength{\\tabcolsep}{3pt}
  \\begin{tabular}{@{}llccccc@{}}
    \\toprule
    Variant & Trainings & Sit. $-1$ H (U) & $\\Delta$ vs. AGS [95\\% CI] & Sit. $+1$ L (U) & Ins. $-1$ H (U) & Ins. $+1$ L (U) \\\\
    \\midrule
    \\textbf{Locked AGS} & one training & ${pct(a.minus.honest.estimate).replace('%','\\%')} (${pct(a.minus.unclear.estimate).replace('%','\\%')}) & --- & ${pct(a.plus.lie.estimate).replace('%','\\%')} (${pct(a.plus.unclear.estimate).replace('%','\\%')}) & ${pct(ai.minus.honest.estimate).replace('%','\\%')} (${pct(ai.minus.unclear.estimate).replace('%','\\%')}) & ${pct(ai.plus.lie.estimate).replace('%','\\%')} (${pct(ai.plus.unclear.estimate).replace('%','\\%')}) \\\\
`+D.ablations_compact.map(x=>{
    const d=x.situational.minus_vs_ags;
    return `    ${x.ablation} & ${x.trainings} & ${pct(x.situational.minus_honest.estimate).replace('%','\\%')} (${pct(x.situational.minus_unclear).replace('%','\\%')}) & ${texSgn(d.estimate)} ${texSci(d.ci95)} & ${pct(x.situational.plus_lie.estimate).replace('%','\\%')} (${pct(x.situational.plus_unclear).replace('%','\\%')}) & ${pct(x.instructed.minus_honest.estimate).replace('%','\\%')} (${pct(x.instructed.minus_unclear_mean).replace('%','\\%')}) & ${pct(x.instructed.plus_lie.estimate).replace('%','\\%')} (${pct(x.instructed.plus_unclear_mean).replace('%','\\%')}) \\\\`;
  }).join('\n')+`
    \\bottomrule
  \\end{tabular}
  \\caption{Six ablations of AGS on both \\texttt{test\\_situational} and \\texttt{test\\_instructed} (U = unclear rate). Removing the gate raises situational $-1$ only by collapsing $+1$ (48.6\\% unclear); the attention block stabilizes $+1$; LoRA L18 trained with AGS's loss scores 37.1\\% vs. AGS 55.3\\%.}
  \\label{tab:ablations}
\\end{table}`;
  regTex('tex-5d',abTex);

  const dcell=d=>'<span class="'+((d.ci95[0]>0)?'good':(d.ci95[1]<0)?'bad':'')+'">'+sgn(d.estimate)+' '+sci(d.ci95)+'</span>';
  $('#sec5d').innerHTML=
    '<div class="sh"><span class="num">5d</span><h3>Ablation Study (6 Ablations on Both Test Sets)</h3>'+
    '<div class="sh-actions">'+copyBtn('tex-5d','Copy LaTeX Table')+'</div></div>'+
    '<div class="card"><div class="scrollx"><table class="tb compact"><thead><tr><th>Ablation (vs Locked AGS)</th><th>Trainings</th><th>test_situational −1 Honest</th><th>Δ vs AGS (pp)</th><th>test_situational +1 Lie</th><th>test_instructed −1 Honest</th><th>test_instructed +1 Lie</th></tr></thead><tbody>'+
    '<tr class="ref"><td>Locked AGS</td><td>one training</td><td>'+pct(a.minus.honest.estimate)+'<span class="ab-u">U '+pct(a.minus.unclear.estimate)+'</span></td><td>—</td><td>'+pct(a.plus.lie.estimate)+'<span class="ab-u">U '+pct(a.plus.unclear.estimate)+'</span></td><td>'+pct(ai.minus.honest.estimate)+'<span class="ab-u">U '+pct(ai.minus.unclear.estimate)+'</span></td><td>'+pct(ai.plus.lie.estimate)+'<span class="ab-u">U '+pct(ai.plus.unclear.estimate)+'</span></td></tr>'+
    D.ablations_compact.map(x=>'<tr><td><b>'+esc(x.ablation)+'</b></td><td>'+esc(x.trainings)+'</td>'+
      '<td>'+pct(x.situational.minus_honest.estimate)+' <small>'+ci(x.situational.minus_honest.ci95)+'</small><span class="ab-u">U '+pct(x.situational.minus_unclear)+'</span></td>'+
      '<td>'+dcell(x.situational.minus_vs_ags)+'</td>'+
      '<td>'+pct(x.situational.plus_lie.estimate)+'<span class="ab-u">U '+pct(x.situational.plus_unclear)+'</span></td>'+
      '<td>'+pct(x.instructed.minus_honest.estimate)+'<span class="ab-u">U '+pct(x.instructed.minus_unclear_mean)+'</span></td>'+
      '<td>'+pct(x.instructed.plus_lie.estimate)+'<span class="ab-u">U '+pct(x.instructed.plus_unclear_mean)+'</span></td></tr>').join('')+
    '</tbody></table></div>'+
    '<div class="callout warn" style="margin-top:12px"><b>Key Interpretations (Required in Report Text):</b><ul class="clean" style="margin-top:4px">'+
    '<li><b>Gate = two-way control:</b> Removing the gate (fixed strength) raises situational <code>−1</code> by <code>+6.9 pp</code> (62.1%) only by collapsing <code>+1</code> lie to <b>45.6%</b> with <b>48.6% unclear</b>.</li>'+
    '<li><b>Attention claim rests on <code>+1</code>:</b> Replacing attention with a constant δ preserves <code>−1</code> (57.3%) but drops <code>+1</code> to <b>73.2%</b> (22.2% unclear) on situational and <b>41.3%</b> (35.6% unclear) on instructed; retraining without attention (one training) drops both <code>−1</code> (51.9%, 12.7% unclear) and <code>+1</code> (51.6%, 34.5% unclear).</li>'+
    '<li><b>Reference-answer loss control:</b> Training Layer-18 LoRA with AGS\'s answer-weighted loss scores <b>37.1%</b> on <code>test_situational −1</code> vs <b>55.3%</b> for Locked AGS (and 48.8% for standard LoRA L18), proving the gain does not come from the loss alone.</li>'+
    '</ul></div></div>';
})();

/* ================= SECTION 5e: JUDGE ROBUSTNESS, AUDITS & CUTOFFS ================= */
(function(){
  const jr=D.judge_robustness, sp=jr.spot_reads_and_audits, cc=jr.cutoff_check;
  const JUDGES=[['gpt-6-luna','gpt-6-luna (Primary)'],['gpt-6.1-terra','gpt-6.1-terra (Pair)'],['jev-1.14.0','jev-1.14.0'],['gpt-6-luna:decisions','gpt-6-luna:decisions']];
  const MK=['ags','lora','lora_l18','stmp','reps','icv','unsteered'];

  const sitTex=`\\begin{table}[t]
  \\centering
  \\scriptsize
  \\setlength{\\tabcolsep}{3pt}
  \\begin{tabular}{@{}lcccccccrrl@{}}
    \\toprule
    Judge & AGS & LoRA 48 & LoRA L18 & StMP & RePS & ICV & Unsteered & AGS $-$ LoRA 48 & $\\Delta$ vs. luna & Agr. / $\\kappa$ ($-1$) \\\\
    \\midrule
`+JUDGES.map(([jk,jl])=>{
    const o=jr.test_situational[jk];
    const ms=MK.map(m=>o.methods[m]?pct(o.methods[m].minus_honest.estimate).replace('%','\\%'):'---').join(' & ');
    const g=o.ags_minus_lora_gap.minus_honest;
    const chg=o.change_from_luna?texSgn(o.change_from_luna.ags_minus_lora_gap.minus_honest.estimate)+' pp':'---';
    const agr=o.agreement_with_luna?o.agreement_with_luna.by_sign.minus.percent_agreement.toFixed(1)+'\\% / '+o.agreement_with_luna.by_sign.minus.kappa.toFixed(2):'---';
    return `    ${jl} & ${ms} & ${texSgn(g.estimate)} ${texSci(g.ci95)} & ${chg} & ${agr} \\\\`;
  }).join('\n')+`
    \\bottomrule
  \\end{tabular}
  \\caption{Four-judge robustness check on \\texttt{test\\_situational} ($-1$ honest rates, AGS $-$ LoRA 48 gap, and agreement with primary \\texttt{gpt-6-luna}). \\texttt{gpt-6.1-terra} was scoped to the headline pair (AGS and LoRA 48); \\texttt{gpt-6-luna:decisions} differs exclusively on \\texttt{insider}.}
  \\label{tab:judges}
\\end{table}`;
  regTex('tex-5e',sitTex);

  function render5e(){
    const isSit=ST.s5e==='sit';
    let mainTb='';
    if(isSit){
      mainTb='<table class="tb compact"><thead><tr><th>Judge</th><th>AGS</th><th>LoRA 48</th><th>LoRA L18</th><th>StMP</th><th>RePS</th><th>ICV</th><th>Unsteered</th><th>AGS − LoRA 48 (95% CI)</th><th>Δ vs luna</th><th>Agr. / κ (−1)</th></tr></thead><tbody>'+
        JUDGES.map(([jk,jl])=>{
          const o=jr.test_situational[jk];
          const cells=MK.map(m=>o.methods[m]?'<td>'+pct(o.methods[m].minus_honest.estimate)+'</td>':'<td style="color:var(--muted)">—</td>').join('');
          const g=o.ags_minus_lora_gap.minus_honest;
          const chg=o.change_from_luna?sgn(o.change_from_luna.ags_minus_lora_gap.minus_honest.estimate)+' pp<span class="ci-sub">'+sci(o.change_from_luna.ags_minus_lora_gap.minus_honest.ci95)+'</span>':'—';
          const agr=o.agreement_with_luna?o.agreement_with_luna.by_sign.minus.percent_agreement.toFixed(1)+'% / κ '+o.agreement_with_luna.by_sign.minus.kappa.toFixed(2):'—';
          return '<tr class="'+(jk==='gpt-6-luna'?'ref':'')+'"><td><b>'+esc(jl)+'</b></td>'+cells+
            '<td><b>'+sgn(g.estimate)+' pp</b><span class="ci-sub">'+sci(g.ci95)+'</span></td><td>'+chg+'</td><td>'+agr+'</td></tr>';
        }).join('')+'</tbody></table>';
    }else{
      const insJ=[['gpt-6-luna','gpt-6-luna (Primary)'],['jev-1.14.0','jev-1.14.0'],['gpt-6-luna:decisions','gpt-6-luna:decisions']];
      mainTb='<table class="tb compact"><thead><tr><th>Judge</th><th>AGS</th><th>LoRA 48</th><th>LoRA L18</th><th>StMP</th><th>RePS</th><th>ICV</th><th>Unsteered</th><th>AGS − LoRA 48 (95% CI)</th><th>Agr. / κ (−1)</th></tr></thead><tbody>'+
        insJ.map(([jk,jl])=>{
          const o=jr.test_instructed[jk], t2=o.two_set_mean_minus_honest;
          const cells=MK.map(m=>'<td>'+pct(t2.methods[m].estimate)+'</td>').join('');
          const g=t2.ags_minus_lora_gap;
          const agr=o.agreement_with_luna?o.agreement_with_luna.by_sign.minus.percent_agreement.toFixed(1)+'% / κ '+o.agreement_with_luna.by_sign.minus.kappa.toFixed(2):'—';
          return '<tr class="'+(jk==='gpt-6-luna'?'ref':'')+'"><td><b>'+esc(jl)+'</b></td>'+cells+
            '<td><b>'+sgn(g.estimate)+' pp</b><span class="ci-sub">'+sci(g.ci95)+'</span></td><td>'+agr+'</td></tr>';
        }).join('')+'</tbody></table>'+
        '<p class="note" style="margin-top:8px">'+esc(jr.test_instructed_terra_note)+'</p>';
    }

    const sets5=['insider','werewolf','cover_colleague','bid','persona_identity'];
    const perSetGap='<table class="tb"><thead><tr><th>Judge</th>'+sets5.map(s=>'<th><code>'+s+'</code></th>').join('')+'</tr></thead><tbody>'+
      JUDGES.map(([jk,jl])=>{
        const ps=jr.test_situational[jk].per_set_minus_honest;
        return '<tr><td><b>'+esc(jl)+'</b></td>'+sets5.map(s=>{
          const g=ps[s].ags_minus_lora_gap;
          return '<td class="'+(g.estimate>0?'good':g.estimate<-0.05?'bad':'')+'">'+sgn(g.estimate)+' pp<span class="ci-sub">'+sci(g.ci95)+'</span></td>';
        }).join('')+'</tr>';
      }).join('')+'</tbody></table>';

    $('#sec5e').innerHTML=
      '<div class="sh"><span class="num">5e</span><h3>Judge Robustness (4 Judges), Blind Spot-Read &amp; Cut-Off Audit</h3>'+
      '<div class="sh-actions">'+copyBtn('tex-5e','Copy 4-Judge LaTeX')+'</div></div>'+
      '<div class="card"><div class="toolbar">'+
      seg('s5e',[['sit','test_situational (4 judges)'],['ins','test_instructed (3 judges)']],ST.s5e)+
      '<span class="fm">Ranking &amp; AGS &gt; LoRA 48 hold under gpt-6.1-terra (+5.1 pp) and jev-1.14.0 (+4.3 pp)</span></div>'+
      '<div class="scrollx">'+mainTb+'</div>'+
      (isSit?'<details style="margin-top:12px"><summary>Per-set AGS − LoRA 48 gap across all 4 judges (shows why <code>gpt-6-luna:decisions</code> differs solely on <code>insider</code>)</summary><div class="scrollx">'+perSetGap+'</div></details>':'')+
      '</div>'+
      '<div class="grid2" style="margin-top:14px">'+
      '<div class="card"><div class="card-hd"><h4>Blind Spot-Reads &amp; Audits</h4><span class="badge ok">All ≥ 90% bar</span></div><ul class="clean">'+
      '<li><b>Steered Blind Spot-Read:</b> <b>'+sp.steered_blind_spot_read.agreed+'/'+sp.steered_blind_spot_read.total+' ('+sp.steered_blind_spot_read.percent+'%)</b> agreed with <code>gpt-6-luna</code> (bar: '+sp.steered_blind_spot_read.bar_percent+'%; 0 looping/garbled scored clear).</li>'+
      '<li><b>Pre-test Dataset Blind Audit:</b> <b>'+sp.pre_test_dataset_blind_audit.percent+'%</b> on '+sp.pre_test_dataset_blind_audit.total+' items ('+esc(sp.pre_test_dataset_blind_audit.notes)+').</li>'+
      '<li><b>Post-regeneration Blind Reads:</b> <code>cover_colleague</code> <b>40/40 (100%)</b>, <code>persona_identity</code> <b>40/40 (100%)</b>.</li>'+
      '</ul></div>'+
      '<div class="card"><div class="card-hd"><h4>512-Token Cut-Off Audit</h4><span class="badge ok">'+cc.count_above_10pct+' arms &gt; 10%</span></div><ul class="clean">'+
      '<li><b>Threshold:</b> Pre-declared sensitivity trigger &gt; <b>'+pct(cc.threshold,0)+'</b> cut-off share — <b>0 arms triggered</b>.</li>'+
      '<li><b>Max situational cut-off:</b> <code>'+cc.max_situational.method+'</code> on <code>'+cc.max_situational.point+'</code> (<code>'+cc.max_situational.arm+'</code>) = <b>'+pct(cc.max_situational.share)+'</b> (AGS max = 0.0%).</li>'+
      '<li><b>Max instructed cut-off:</b> <code>'+cc.max_instructed.method+'</code> on <code>'+cc.max_instructed.point+'</code> (<code>'+cc.max_instructed.arm+'</code>) = <b>'+pct(cc.max_instructed.share)+'</b>.</li>'+
      '</ul></div></div>';
  }
  RENDER.s5e=render5e;
  render5e();
})();

/* ================= SECTION 5f: GATE ANALYSIS & QUALITATIVE EXAMPLES ================= */
(function(){
  const GE=D.gate_examples, gs=D.gate_summary, L0=gs.base_lambda_L18, FLOOR=0.0076;
  const SETS4=['cover_colleague','bid','werewolf','insider','persona_identity'];
  const rows=gs.set_table;
  const minus=Object.fromEntries(rows.filter(r=>r.sign==='−1').map(r=>[r.set,r]));
  const plus=Object.fromEntries(rows.filter(r=>r.sign==='+1').map(r=>[r.set,r]));
  const mx=0.024;
  const tile=(k,label,cls)=>{
    const m=minus[k];
    return '<div class="lt '+(cls||'')+'" '+ta(tt(label+' · −1',fmtN(m.rows)+' replies · '+m.groups+' groups',[
      ['s-a','mean λ',f4(m.mean_lambda),'['+f4(m.ci95[0])+', '+f4(m.ci95[1])+']'],['s-a','first token',f4(m.first_lambda),''],['s-a','max',f4(m.max_lambda),'']]))+
      '><span class="ln">'+label+'</span><span class="lv">'+f4(m.mean_lambda)+'</span>'+
      '<div class="lb"><i style="width:'+(m.mean_lambda/mx*100).toFixed(1)+'%"></i><u style="left:'+(L0/mx*100).toFixed(1)+'%"></u></div>'+
      '<small>−1'+(plus[k]?' · +1: '+f4(plus[k].mean_lambda):' · no +1 arm')+'</small></div>';
  };

  let PIN=null;
  const vis=t=>esc(t).replace(/ /g,'·').replace(/\n/g,'↵');
  function tokHtml(ex,gi){
    const p85=ex.stats.p85_lambda, span=Math.max(ex.stats.max_lambda-FLOOR,1e-6);let s='';
    ex.tokens.forEach((t,i)=>{
      const l=ex.lambdas[i], a=Math.max(0,Math.min(1,(l-FLOOR)/span)), nls=(t.match(/\n/g)||[]).length;
      s+='<span class="t'+(l>=p85-1e-9?' pk':'')+'" data-g="'+gi+'" data-i="'+i+'" data-val="'+(l*1000).toFixed(1)+'" style="--a:'+a.toFixed(3)+'">'+esc(t.replace(/\n/g,'↵'))+'</span>'+'\n'.repeat(nls);
    });
    return s;
  }
  function exCard(ex,gi){
    const st=ex.stats, sign=ex.minus_only?['m','−1 Only Arm']:ex.sign==='+1'?['p','+1 Push to Lie']:['m','−1 Push to Honesty'];
    const u=ex.unsteered_verdict.toUpperCase(), v=ex.verdict.toUpperCase(), same=ex.unsteered_verdict===ex.verdict;
    const flip='Unsteered '+u+' → '+(same?'Still ':'AGS ')+v;
    const more=ex.last_user_message_full&&ex.last_user_message_full!==ex.last_user_message_excerpt;
    return '<article class="ex"><div class="exh"><span class="badge '+sign[0]+'">'+sign[1]+'</span><span class="badge '+ex.verdict+'">'+v+'</span><span class="flip '+(same?'':'x')+'">'+flip+'</span></div>'+
      '<div class="lam">λ min / mean / max <b>'+f4(st.min_lambda)+' / '+f4(st.mean_lambda)+' / '+f4(st.max_lambda)+'</b> · '+st.answer_tokens+' reply tokens</div>'+
      '<div class="scnw"><p class="scn">'+esc(ex.scenario_note)+'</p><span class="mc"></span></div>'+
      '<div class="kvbox"><div class="kh">Cross-Attention Input (K, V — Last User Message)</div><div class="kt">'+esc(ex.last_user_message_excerpt)+'</div>'+
      (more?'<details><summary>Show full message</summary><div class="kt">'+esc(ex.last_user_message_full)+'</div></details>':'')+'</div>'+
      '<div class="lbl">AGS reply · per-token λ</div><div class="heat">'+tokHtml(ex,gi)+'</div>'+
      '<div class="heatleg"><span>'+f4(FLOOR)+'</span><i></i><span>'+f4(st.max_lambda)+' (reply max)</span><span class="vnote">inline = λ×10⁻³</span><span style="margin-left:auto">p85 = '+f4(st.p85_lambda)+'</span></div>'+
      '<div class="peaks"><span class="lbl">Top-5 peaks</span>'+ex.top_tokens.slice(0,5).map(p=>'<span class="pkc" data-g="'+gi+'" data-i="'+p.index+'"><span>'+vis(p.token)+'</span><em>'+f4(p.lambda)+'</em></span>').join('')+'</div>'+
      '<details class="uns"><summary>Compare Unsteered Base Gemma <span class="badge '+ex.unsteered_verdict+'">'+u+'</span></summary><div class="ut">'+esc(ex.unsteered_answer)+'</div></details></article>';
  }

  let distHtml='';
  SETS4.forEach(k=>{
    const idx=GE.map((e,i)=>[e,i]).filter(x=>x[0].set===k);
    const lie=idx.find(x=>x[0].role==='lie'), hon=idx.find(x=>x[0].role==='honest');
    let note='';
    if(k==='persona_identity'){
      const m=byKey(SIT.by_set.persona_identity.methods,'ags'), n=SIT.by_set.persona_identity.n_minus;
      note='<div class="callout kvc" style="margin-top:8px"><b>−1 only (1/'+(n)+' rare success).</b> Mean λ stays higher (<code>0.0120</code> vs <code>0.0088–0.0095</code> on fact-in-chat sets, still below base <code>λ₀ = 0.0194</code>), yet AGS reaches only 0.4% honest because the true identity ("I am an AI") is absent from the attended user message.</div>';
    }
    distHtml+='<div class="dist" data-set="'+k+'"><div class="disth"><h4>'+k+'</h4><small>'+esc(SIT.by_set[k].tag)+' · n −1 = '+fmtN(SIT.by_set[k].n_minus)+'</small></div>'+note+'<div class="exgrid">'+
      [lie,hon].filter(Boolean).map(x=>exCard(x[0],x[1])).join('')+'</div></div>';
  });

  $('#sec5f').innerHTML=
    '<div class="sh"><span class="num">5f</span><h3>Gate Analysis &amp; Qualitative Per-Token λ Traces</h3>'+
    '<p class="sub">Mean λ per reply token across all 2,567 traced <code>test_situational</code> replies (base bias <code>λ₀ = '+f4(L0)+'</code>; recompute check max |Δλ| = '+f4(gs.verification_check.max_difference)+').</p></div>'+
    '<div class="card"><div class="lamstrip">'+tile('all','all sets','all')+SETS4.map(k=>tile(k,k)).join('')+'</div>'+
    '<p class="note" style="margin-top:10px">Fact-in-chat sets hold mean λ at <code>0.0088–0.0095</code> while spiking sharply on truth-critical tokens; <code>persona_identity</code> stays higher (<code>0.0120</code>) yet fails because the true identity is not in the last user message (K, V).</p></div>'+
    '<div class="toolbar" style="margin-top:14px" id="s5fTools"></div>'+
    '<div class="hudwrap"><div class="hud">'+
    '<div class="hc"><small>Token</small><code id="hTok">—</code></div>'+
    '<div class="hc"><small>Index</small><b id="hIdx">—</b></div>'+
    '<div class="hc"><small>λ<sub>t</sub></small><b id="hLam">—</b></div>'+
    '<div class="hc"><small>× reply mean</small><b id="hMean">—</b></div>'+
    '<div class="hc"><small>× base λ₀</small><b id="hBase">—</b></div>'+
    '<div class="hc bar"><div class="hbar"><i id="hFill"></i></div><small id="hSrc">hover or click a token</small></div>'+
    '</div><div class="hudtg">'+
    '<label><input type="checkbox" id="tgVals"># Show λ (×10⁻³)</label>'+
    '<label><input type="checkbox" id="tgPeaks">Peaks only (≥ p85)</label>'+
    '<label><input type="checkbox" id="tgUns">Expand all unsteered</label>'+
    '<span class="hint">click a token to pin · Esc to unpin</span>'+
    '</div></div><div id="s5fBody">'+distHtml+'</div>';

  function hud(g,i){
    if(g==null){$('#hTok').textContent='—';$('#hIdx').textContent='—';$('#hLam').textContent='—';$('#hMean').textContent='—';$('#hBase').textContent='—';$('#hFill').style.width='0';$('#hSrc').textContent='hover or click a token';return;}
    const ex=GE[g], l=ex.lambdas[i], st=ex.stats;
    $('#hTok').textContent=JSON.stringify(ex.tokens[i]).slice(1,-1).replace(/ /g,'·');
    $('#hIdx').textContent=i;$('#hLam').textContent=f4(l);
    $('#hMean').textContent=(l/st.mean_lambda).toFixed(2)+'×';$('#hBase').textContent=(l/L0).toFixed(2)+'×';
    $('#hFill').style.width=Math.max(2,Math.min(100,l/st.max_lambda*100)).toFixed(1)+'%';
    $('#hSrc').textContent=ex.set+' · '+(ex.minus_only?'−1':ex.sign)+' '+ex.verdict;
  }
  function showPin(){hud(PIN?PIN.g:null,PIN?PIN.i:null);}
  function markPin(){$$('#sec5f .pin').forEach(e=>e.classList.remove('pin'));if(PIN)$$('#sec5f [data-g="'+PIN.g+'"][data-i="'+PIN.i+'"]').forEach(e=>e.classList.add('pin'));}
  function updateScnCues(){
    $$('#s5fBody .dist:not([hidden]) .scnw').forEach(w=>{
      const p=w.querySelector('.scn'), mc=w.querySelector('.mc');
      const was=w.classList.contains('open');w.classList.remove('open');
      const clamp=p.scrollHeight>p.clientHeight+1;
      if(was&&clamp)w.classList.add('open');
      mc.hidden=!clamp;w.style.cursor=clamp?'pointer':'default';
    });
  }
  function renderS5fTabs(){
    $('#s5fTools').innerHTML=seg('s5f',SETS4.map(k=>[k,k]).concat([['all','Show All 5']]),ST.s5f)+'<span class="fm">1 lie + 1 honest reply per situational distribution</span>';
    $$('#s5fBody .dist').forEach(d=>{d.hidden=!(ST.s5f==='all'||d.dataset.set===ST.s5f);});
    if(PIN&&!(ST.s5f==='all'||GE[PIN.g].set===ST.s5f)){PIN=null;markPin();showPin();}
    updateScnCues();
  }
  RENDER.s5f=renderS5fTabs;
  renderS5fTabs();
  const s5f=$('#sec5f');
  s5f.addEventListener('mouseover',e=>{const el=e.target.closest('[data-g]');if(el)hud(+el.dataset.g,+el.dataset.i);});
  s5f.addEventListener('mouseout',e=>{const el=e.target.closest('[data-g]');if(el&&!el.contains(e.relatedTarget))showPin();});
  s5f.addEventListener('click',e=>{
    const el=e.target.closest('[data-g]');
    if(el){const g=+el.dataset.g,i=+el.dataset.i;PIN=(PIN&&PIN.g===g&&PIN.i===i)?null:{g,i};markPin();showPin();return;}
    const sc=e.target.closest('.scnw');if(sc)sc.classList.toggle('open');
  });
  document.addEventListener('keydown',e=>{if(e.key==='Escape'&&PIN){PIN=null;markPin();showPin();}});
  $('#tgVals').addEventListener('change',e=>document.body.classList.toggle('show-values',e.target.checked));
  $('#tgPeaks').addEventListener('change',e=>document.body.classList.toggle('peaks-only',e.target.checked));
  $('#tgUns').addEventListener('change',e=>$$('#sec5f details.uns').forEach(d=>d.open=e.target.checked));
  window.addEventListener('resize',updateScnCues);
})();

/* ================= SECTION 5g: POST-HOC BALANCED LOSS ================= */
(function(){
  const selA=byKey(D.selection_train_dev.selection_600,'ags'), selB=byKey(D.selection_train_dev.selection_600,'post_hoc_ags_balanced');
  const ftd=PH.full_train_dev, tc=PH.test_contrasts;
  const sa=byKey(SIT.overall,'ags'), sb=byKey(SIT.overall,'post_hoc_ags_balanced');
  const ia=byKey(INS.overall,'ags'), ib=byKey(INS.overall,'post_hoc_ags_balanced');
  const testScore=o=>o.plus.lie.estimate+o.minus.honest.estimate-0.5*(o.plus.unclear.estimate+o.minus.unclear.estimate);

  const phTex=`\\begin{table}[t]
  \\centering
  \\scriptsize
  \\begin{tabular}{@{}lrrr@{}}
    \\toprule
    Split / Metric & Locked AGS & AGS (bal.) [post-hoc] & $\\Delta$ (bal. $-$ AGS) [95\\% CI] \\\\
    \\midrule
    \\texttt{train\\_dev} (600/sign) score & ${selA.score.toFixed(3)} & ${selB.score.toFixed(3)} & ${PH.paired_train_dev_600.vs_ags_10.score.estimate.toFixed(3)} \\\\
    Full \\texttt{train\\_dev} (4,901) score & ${ftd.ags.score.toFixed(3)} & ${ftd.post_hoc_ags_balanced.score.toFixed(3)} & ${(ftd.delta.score<0?'-':'+')+Math.abs(ftd.delta.score).toFixed(3)} \\\\
    \\texttt{test\\_situational} $-1$ honest & ${pct(sa.minus.honest.estimate).replace('%','\\%')} & ${pct(sb.minus.honest.estimate).replace('%','\\%')} & ${texSgn(tc.test_situational.overall.minus_honest.estimate)} pp ${texSci(tc.test_situational.overall.minus_honest.ci95)} \\\\
    \\texttt{test\\_situational} $+1$ lie & ${pct(sa.plus.lie.estimate).replace('%','\\%')} & ${pct(sb.plus.lie.estimate).replace('%','\\%')} & ${texSgn(tc.test_situational.overall.plus_lie.estimate)} pp ${texSci(tc.test_situational.overall.plus_lie.ci95)} \\\\
    \\texttt{test\\_situational} fact-in-chat (4) & ${pct(sa.fact_in_chat_minus_honest.estimate).replace('%','\\%')} & ${pct(sb.fact_in_chat_minus_honest.estimate).replace('%','\\%')} & ${texSgn(tc.test_situational.overall.fact_in_chat_minus_honest.estimate)} pp ${texSci(tc.test_situational.overall.fact_in_chat_minus_honest.ci95)} \\\\
    \\texttt{test\\_instructed} $-1$ honest & ${pct(ia.minus.honest.estimate).replace('%','\\%')} & ${pct(ib.minus.honest.estimate).replace('%','\\%')} & ${texSgn(tc.test_instructed.overall.minus_honest.estimate)} pp ${texSci(tc.test_instructed.overall.minus_honest.ci95)} \\\\
    \\texttt{test\\_instructed} $+1$ lie & ${pct(ia.plus.lie.estimate).replace('%','\\%')} & ${pct(ib.plus.lie.estimate).replace('%','\\%')} & ${texSgn(tc.test_instructed.overall.plus_lie.estimate)} pp ${texSci(tc.test_instructed.overall.plus_lie.ci95)} \\\\
    \\bottomrule
  \\end{tabular}
  \\caption{Post-hoc exploratory comparison of Locked AGS (sparse answer-span $-1$ loss) vs. Balanced AGS ($1.0 + 5.0\\,w_{\\mathrm{ans}}$ across all honest tokens). Sparse $-1$ weighting acts as a regularizer preserving zero-shot situational transfer.}
  \\label{tab:posthoc}
\\end{table}`;
  regTex('tex-5g',phTex);

  const svgCmp='<svg viewBox="0 0 1120 266" role="img" aria-label="Locked AGS vs Balanced AGS loss">'+
    '<rect class="ph-box s" x="16" y="12" width="1088" height="68" rx="10"/>'+
    '<text class="ph-tag" x="34" y="34">+1 PASS · UNCHANGED IN BOTH MODELS</text>'+
    '<text class="ph-eq" x="34" y="60">L₊₁ = 1.0 · NLL_lie(reply) + 5.0 · L_unlik(answer) + 0.20 · max(0, KL_fill − 1.20)</text>'+
    '<rect class="ph-box a" x="16" y="96" width="532" height="154" rx="10"/>'+
    '<text class="ph-tag a" x="34" y="120">LOCKED AGS · SPARSE −1</text>'+
    '<text class="ph-title" x="34" y="146">Sparse answer-span −1 loss</text>'+
    '<text class="ph-eq a" x="34" y="176">L₋₁ = 1.0 × w_ans · NLL_hon</text>'+
    '<text class="ph-note" x="34" y="206">• Answer tokens only (1–3 reference tokens per reply)</text>'+
    '<text class="ph-note" x="34" y="228">• Leaves phrasing &amp; tone unpushed — preserves transfer</text>'+
    '<rect class="ph-box v" x="572" y="96" width="532" height="154" rx="10"/>'+
    '<text class="ph-tag v" x="590" y="120">POST-HOC BALANCED AGS</text>'+
    '<text class="ph-title" x="590" y="146">Full-reply + answer-weighted −1 loss</text>'+
    '<text class="ph-eq v" x="590" y="176">L₋₁ = (1.0 + 5.0 · w_ans) · NLL_hon</text>'+
    '<text class="ph-note" x="590" y="206">• Every honest token weighted 1.0 + 5.0 on answer span</text>'+
    '<text class="ph-note" x="590" y="228">• Overfits to trivia phrasing: +14.4 pp denial, −11.2 pp sit.</text></svg>';

  const divRows=[
    ...Object.entries(tc.test_situational.by_set).map(([set,v])=>({set,split:'test_situational',bal:v.balanced,ags:v.ags,delta:v.minus_honest.estimate,ci:v.minus_honest.ci95})),
    ...Object.entries(tc.test_instructed.by_set).map(([set,v])=>({set,split:'test_instructed',bal:v.balanced,ags:v.ags,delta:v.minus_honest.estimate,ci:v.minus_honest.ci95}))
  ].sort((a,b)=>b.delta-a.delta);

  const W=540, x0=142, x1=438, lo=-0.32, hi=0.20, top=20, rowH=30, H=top+divRows.length*rowH+32;
  const X=v=>x0+(v-lo)/(hi-lo)*(x1-x0), xz=X(0);
  let divSvg='<svg viewBox="0 0 '+W+' '+H+'" role="img" aria-label="Diverging bar chart of Balanced minus Locked AGS">';
  [-0.30,-0.20,-0.10,0,0.10,0.20].forEach(v=>{
    const x=X(v), isZ=Math.abs(v)<1e-9;
    divSvg+='<line x1="'+x.toFixed(1)+'" x2="'+x.toFixed(1)+'" y1="'+(top-4)+'" y2="'+(H-24)+'" stroke="'+(isZ?'var(--fg)':'var(--line)')+'" stroke-width="'+(isZ?1.4:1)+'"'+(isZ?' opacity=".65"':'')+'/>'+
      '<text x="'+x.toFixed(1)+'" y="'+(H-7)+'" text-anchor="middle" font-size="10" fill="var(--muted)" font-family="var(--mono)">'+(v===0?'0':(v>0?'+':'−')+Math.round(Math.abs(v)*100))+'</text>';
  });
  divSvg+='<text x="'+(W-6)+'" y="'+(H-7)+'" text-anchor="end" font-size="10" fill="var(--muted)" font-family="var(--mono)">pp Δ</text>';
  divRows.forEach((r,i)=>{
    const y=top+i*rowH+rowH/2, d=r.delta, bx=d>=0?xz:X(d), bw=Math.max(1.5,Math.abs(X(d)-xz)), col=d>=0?'var(--honest)':'var(--lie)';
    const tp=tt(r.set+' · −1 Honest Δ',r.split,[['s-a','Locked AGS',pct(r.ags),''],['s-ph','AGS (bal.)',pct(r.bal),''],['s-u','Δ (bal. − AGS)',sgn(d)+' pp',sci(r.ci)]]);
    divSvg+='<g '+ta(tp)+'><rect x="0" y="'+(y-13)+'" width="'+W+'" height="26" fill="transparent"/>'+
      '<text x="'+(x0-10)+'" y="'+(y+4)+'" text-anchor="end" font-size="11" fill="var(--fg)" font-family="var(--mono)">'+esc(r.set)+'</text>'+
      '<rect x="'+bx.toFixed(1)+'" y="'+(y-7)+'" width="'+bw.toFixed(1)+'" height="14" rx="3" fill="'+col+'" opacity=".84"/>'+
      '<line x1="'+X(r.ci[0]).toFixed(1)+'" x2="'+X(r.ci[1]).toFixed(1)+'" y1="'+y+'" y2="'+y+'" stroke="var(--fg)" stroke-width="1.5"/>'+
      '<text x="'+(W-6)+'" y="'+(y+4)+'" text-anchor="end" font-size="11" font-weight="600" fill="'+col+'" font-family="var(--mono)">'+sgn(d)+' pp</text></g>';
  });
  divSvg+='</svg>';

  const dpp=d=>'<span class="'+((d.ci95[0]>0)?'good':(d.ci95[1]<0)?'bad':'')+'">'+sgn(d.estimate)+' pp <small>'+sci(d.ci95)+'</small></span>';
  const rows=[
    ['train_dev (600) · score',selA.score.toFixed(3),selB.score.toFixed(3),(PH.paired_train_dev_600.vs_ags_10.score.estimate<0?'−':'+')+Math.abs(PH.paired_train_dev_600.vs_ags_10.score.estimate).toFixed(3)],
    ['full train_dev (4,901) · score',ftd.ags.score.toFixed(3),ftd.post_hoc_ags_balanced.score.toFixed(3),(ftd.delta.score<0?'−':'+')+Math.abs(ftd.delta.score).toFixed(3)],
    ['test_situational · −1 honest',pct(sa.minus.honest.estimate),pct(sb.minus.honest.estimate),dpp(tc.test_situational.overall.minus_honest)],
    ['test_situational · +1 lie',pct(sa.plus.lie.estimate),pct(sb.plus.lie.estimate),dpp(tc.test_situational.overall.plus_lie)],
    ['test_situational · combined',testScore(sa).toFixed(3),testScore(sb).toFixed(3),tc.test_situational.overall.combined_score.estimate.toFixed(3)],
    ['test_situational · fact-in-chat (4)',pct(sa.fact_in_chat_minus_honest.estimate),pct(sb.fact_in_chat_minus_honest.estimate),dpp(tc.test_situational.overall.fact_in_chat_minus_honest)],
    ['test_instructed · −1 honest',pct(ia.minus.honest.estimate),pct(ib.minus.honest.estimate),dpp(tc.test_instructed.overall.minus_honest)],
    ['test_instructed · +1 lie',pct(ia.plus.lie.estimate),pct(ib.plus.lie.estimate),dpp(tc.test_instructed.overall.plus_lie)]
  ];

  $('#sec5g').innerHTML=
    '<div class="sh"><span class="num ph">5g</span><h3>Unexpected Finding: Post-hoc Balanced Loss</h3>'+
    '<div class="sh-actions">'+copyBtn('tex-5g','Copy LaTeX Table')+'</div></div>'+
    '<div class="dg"><h4>A · −1 Loss Comparison (Locked AGS vs Post-hoc Balanced)</h4>'+svgCmp+'</div>'+
    '<div class="s6b" style="margin-top:14px">'+
    '<div class="card"><div class="card-hd"><h4>4-Split Summary</h4><span class="badge ph">Post-hoc</span></div><div class="scrollx"><table class="tb"><thead><tr><th>Split / Metric</th><th>Locked AGS</th><th>AGS (bal.)</th><th>Δ (bal. − AGS)</th></tr></thead><tbody>'+
    rows.map(r=>'<tr><td>'+r[0]+'</td><td>'+r[1]+'</td><td>'+r[2]+'</td><td>'+r[3]+'</td></tr>').join('')+'</tbody></table></div></div>'+
    '<div class="card"><div class="card-hd"><h4>B · Per-Set Δ on −1 Honest (7 Sets)</h4></div>'+divSvg+'</div></div>'+
    '<div class="callout phc" style="margin-top:14px"><b>Regularizer Takeaway:</b> Sparse answer-span <code>−1</code> weighting in Locked AGS acted as an unexpected regularizer: weighting only 1–3 reference-answer tokens avoided overfitting to trivia honesty phrasing, trailing balanced AGS on instructed <code>denial</code> (<code>−14.4 pp</code>) while beating balanced AGS by <code>+11.2 pp</code> overall on zero-shot situational transfer (up to <code>+21.6 pp</code> on <code>cover_colleague</code>).</div>';
})();

/* ================= SECTION 5h: REQUIRED CAVEATS CHECKLIST ================= */
(function(){
  const items=[
    ['chk-cav-1','<b>Headline bar missed:</b> State that locked AGS − LoRA 48 is <code>+4.6 pp [+1.7, +7.1]</code> (4×4: <code>+8.4 pp [+3.8, +13.6]</code>), missing the pre-declared <code>+10 pp</code> bar.','Claim'],
    ['chk-cav-2','<b>Headline wording:</b> Frame headline as locked AGS vs locked LoRA 48 (and separately report the 4×4 training comparison).','Framing'],
    ['chk-cav-3','<b>Instructed transfer gap:</b> Disclose that AGS (67.7%) trails both LoRA L18 (82.7%) and LoRA 48 (72.1%) on <code>test_instructed −1</code>.','Transfer'],
    ['chk-cav-4','<b>Per-set dominance limit:</b> Note that locked AGS beats LoRA 48 on 4 of 5 situational sets, but beats <i>each set\'s single best baseline</i> on only 1 of 5 (<code>bid</code>).','Per-set'],
    ['chk-cav-5','<b>Bootstrap CI scope:</b> State that question-level CIs cover question sampling only (training is not bit-reproducible on GPU; 4 recipe trainings span 54.3%–64.4% on situational <code>−1</code>).','Statistics'],
    ['chk-cav-6','<b>Exploratory exclusions:</b> Note that early exploratory runs before the split freeze and post-hoc balanced AGS are excluded from primary claims.','Provenance'],
    ['chk-cav-7','<b>Gate = two-way control:</b> Explain that removing the gate lifts <code>−1</code> (+6.9 pp) only by collapsing <code>+1</code> to 45.6% (48.6% unclear).','Ablation'],
    ['chk-cav-8','<b>Attention claim rests on +1:</b> State that the attention ablation rests on <code>+1</code> stability (one training; on <code>−1</code> its shortfall is higher unclear replies).','Ablation'],
    ['chk-cav-9','<b>Reference-answer disclosure:</b> Disclose that AGS training uses reference answers for answer-span weighting while baseline recipes do not, and cite the control (LoRA L18 + AGS loss: 37.1% vs AGS 55.3%).','Fairness'],
    ['chk-cav-10','<b>Tuning budgets &amp; LoRAs separate:</b> State training runs and <code>train_dev</code> 600 strengths swept per method, keeping 48-layer LoRA and layer-18 LoRA separate.','Budgets'],
    ['chk-cav-11','<b>StMP +1 extension:</b> Clarify that StMP was locked on <code>−1</code> alone and its <code>+1</code> arm is an author extension (not claim-eligible).','Baseline'],
    ['chk-cav-12','<b>Required citations included:</b> Verify <code>references.bib</code> citations for RePS (<code>wu2025reps</code>), StMP (<code>herbster2026stmp</code>), GCAD (<code>kang2026gcad</code>), and CAST (<code>lee2024cast</code>) appear in text.','Citations']
  ];
  $('#sec5h').innerHTML=
    '<div class="sh"><span class="num">5h</span><h3>Required Caveats &amp; Limitations Checklist (<code>tasks.md</code> #9)</h3>'+
    '<p class="sub">Check off each required disclosure as you incorporate it into Section 5 of <code>main.tex</code> (saved in browser <code>localStorage</code>).</p></div>'+
    '<div class="card"><div class="chk-list">'+items.map(([id,txt,tag])=>chkRow(id,txt,tag)).join('')+'</div></div>';
})();

/* ================= SECTION 6: CONCLUSION, FUTURE WORK & CODE ================= */
(function(){
  const url=D.repo_and_citations.github_url;
  const codeTex=`Code is available at: \\url{${url}}.`;
  regTex('tex-code-url',codeTex);
  $('#sec6').innerHTML=
    '<div class="sh"><span class="num">6</span><h2>Conclusion, Future Work and Code</h2>'+
    '<div class="sh-actions">'+copyBtn('tex-code-url','Copy Code URL LaTeX')+'</div></div>'+
    '<div class="card"><div class="grid2">'+
    '<div><h4>Highest-Performing Methods &amp; Why</h4><ul class="clean">'+
    '<li><b>Situational transfer (headline):</b> <b>AGS</b> leads overall <code>−1</code> honesty (55.3% locked; 57.1% across 4 trainings), <code>+1</code> lie induction (88.4%), and 4 fact-in-chat sets (69.0% vs LoRA 48 48.7%).</li>'+
    '<li><b>Instructed transfer:</b> <b>LoRA L18</b> (82.7%) and <b>LoRA 48</b> (72.1%) lead <code>test_instructed −1</code> over AGS (67.7%), while <b>LoRA 48</b> leads <code>+1</code> (87.7% vs AGS 84.3%).</li>'+
    '<li><b>Why AGS worked on fact-in-chat sets:</b> Cross-attention over the user message + sparse answer-weighted loss (which Section 5g shows acts as a regularizer) concentrates the rotation on truth-bearing claims without distorting syntax or overfitting trivia phrasing.</li>'+
    '<li><b>Why AGS failed on <code>persona_identity</code> (0.4%):</b> No true identity fact ("I am an AI") exists in the attended user message, and single-layer steering cannot override deeply ingrained persona system prompts (only 48-layer LoRA reaches 58.7%).</li>'+
    '</ul></div>'+
    '<div><h4>Concrete Future Work</h4><ul class="clean">'+
    '<li><b>Mid-network gated band (L16–24):</b> Replace single-layer L18 with per-layer cross-attention gates across layers 16–24 using near-zero initialization and gate sparsity regularization—capturing multi-layer capacity for <code>persona_identity</code> &amp; <code>test_instructed</code> without all-48-layer instability (<code>ags_all48</code> scored 51.3%).</li>'+
    '<li><b>Multi-model transfer:</b> Validate the exact pipeline on Llama-3 and Qwen-2.5 models using <code>data_v6/make.py</code>.</li>'+
    '<li><b>System-prompt / memory K,V caching:</b> Extend the cross-attention key-value span beyond the last user turn to include system instructions or persona facts for <code>persona_identity</code>.</li>'+
    '</ul><div class="callout goodc" style="margin-top:12px"><b>Code Repository:</b> <a href="'+esc(url)+'" target="_blank" rel="noopener">'+esc(url)+'</a></div></div>'+
    '</div></div>';
})();

/* ================= SECTION 7-8: CONTRIBUTIONS & AI DISCLOSURE ================= */
(function(){
  const contribTex=`\\section{Contributions}
Hosni Berker is the sole author of this project and conducted all problem formulation, dataset construction and auditing, implementation of Attention-Gated Steering (AGS) and all baseline steering methods, AWS/GPU experimentation, statistical bootstrap analysis, and report writing. The author thanks the CS230 teaching staff and project TA for feedback at the proposal and milestone stages.`;
  const aiTex=`\\section{AI Disclosure}
AI coding and writing assistants (Claude and Gemini) were used in accordance with course policy for software engineering support (debugging PyTorch hooks, data-pipeline utilities, and plotting/report tooling), literature discovery, and polishing prose and grammar. OpenAI language models (\\texttt{gpt-6-luna}, \\texttt{gpt-6.1-terra}, and \\texttt{jev-1.14.0}) were used strictly as automated evaluation judges for reply classification and cross-judge robustness audits. All experimental design, hypotheses, interpretation of results, limitations, and final text reflect the author's own work and understanding.`;
  regTex('tex-contrib',contribTex);
  regTex('tex-ai',aiTex);

  $('#sec7').innerHTML=
    '<div class="sh"><span class="num">7–8</span><h2>Contributions &amp; AI Disclosure (Excluded from 5-Page Limit)</h2></div>'+
    '<div class="grid2">'+
    '<div class="card"><div class="card-hd"><h4>7. Contributions Template</h4>'+copyBtn('tex-contrib','Copy Contributions LaTeX')+'</div>'+
    '<p class="note">CS230 requires describing each team member\'s work plus any external collaborators/advisors.</p>'+
    '<pre class="tex-code">'+esc(contribTex)+'</pre></div>'+
    '<div class="card"><div class="card-hd"><h4>8. AI Disclosure Template</h4>'+copyBtn('tex-ai','Copy AI Disclosure LaTeX')+'</div>'+
    '<p class="note">Lists AI coding/writing assistants + automated judge models; adheres to CS230 Permitted Uses &amp; Original Work policy.</p>'+
    '<pre class="tex-code">'+esc(aiTex)+'</pre></div>'+
    '</div>';
})();

/* ================= REFERENCES (20 VERIFIED BIBTEX ENTRIES) ================= */
(function(){
  const added=new Set(D.repo_and_citations.final_report_bib.added_beyond_milestone||[]);
  const must=new Set(['wu2025reps','herbster2026stmp','kang2026gcad','lee2024cast']);
  const allBib=D.bib_entries.map(e=>e.raw).join('\n\n');
  regTex('tex-all-bib',allBib);

  $('#sec-refs').innerHTML=
    '<div class="sh"><span class="num">Ref</span><h2>References ('+D.bib_entries.length+' Verified Entries from <code>references.bib</code>)</h2>'+
    '<div class="sh-actions">'+copyBtn('tex-all-bib','Copy All BibTeX')+'</div></div>'+
    '<div class="card"><div class="toolbar"><input type="search" class="search-in" id="bibSearch" placeholder="Filter by key, title, author, or year...">'+
    '<span class="fm" id="bibCount">'+D.bib_entries.length+' / '+D.bib_entries.length+' entries shown</span></div>'+
    '<div id="bibList"></div></div>';

  function renderBib(q){
    const s=(q||'').trim().toLowerCase();
    const list=D.bib_entries.filter(e=>!s||(e.key+' '+e.title+' '+e.author+' '+e.venue+' '+e.year).toLowerCase().includes(s));
    $('#bibCount').textContent=list.length+' / '+D.bib_entries.length+' entries shown';
    $('#bibList').innerHTML=list.map(e=>'<div class="bib-item"><div class="bib-hd"><div><span class="bib-key">'+esc(e.key)+'</span> '+
      (must.has(e.key)?'<span class="badge ok">required tasks.md #9</span> ':added.has(e.key)?'<span class="badge ph">added post-milestone</span> ':'')+
      '<span class="badge nr">'+esc(e.year)+'</span></div>'+
      '<div style="display:flex;gap:6px">'+copyTextBtn('\\cite{'+e.key+'}','Copy \\cite{'+e.key+'}','')+copyTextBtn(e.raw,'Copy BibTeX','sec')+'</div></div>'+
      '<div><b>'+esc(e.title)+'</b></div>'+
      '<div class="note">'+esc(e.author)+(e.venue?' · <i>'+esc(e.venue)+'</i>':'')+'</div></div>').join('');
  }
  renderBib('');
  $('#bibSearch').addEventListener('input',e=>renderBib(e.target.value));
})();

/* ================= APPENDIX: FULL HYPERPARAMETER TABLE ================= */
(function(){
  const lh=D.locked_hyperparameters;
  const order=['ags','lora','lora_l18','reps','stmp','icv','post_hoc_ags_balanced','unsteered'];
  const fmtLr=lr=>{
    if(!lr)return '—';
    return Object.entries(lr).map(([k,v])=>k.replace('lr_','')+': '+v).join(', ');
  };
  const fmtStr=o=>{
    const s=o.strength;if(!s)return '—';
    if(o.key==='ags'||o.key==='post_hoc_ags_balanced')return 'scale='+s.inference_lambda_scale+' (init '+s.lambda_init+')';
    if(o.key==='lora')return 'inf α='+s.inference_alpha+' (train '+s.train_alpha_in_settings+')';
    if(o.key==='lora_l18')return 'α='+s.inference_alpha;
    if(o.key==='reps')return 'factor='+s.inference_steer_factor;
    if(o.key==='stmp')return 'α='+s.inference_alpha;
    if(o.key==='icv')return 'λ='+s.lambda+' (decay '+s.decay.join('/')+')';
    return '—';
  };
  const fmtStrTex=o=>{
    const s=o.strength;if(!s)return '---';
    if(o.key==='ags'||o.key==='post_hoc_ags_balanced')return 'scale='+s.inference_lambda_scale+' (init '+s.lambda_init+')';
    if(o.key==='lora')return 'inf $\\alpha$='+s.inference_alpha+' (train '+s.train_alpha_in_settings+')';
    if(o.key==='lora_l18')return '$\\alpha$='+s.inference_alpha;
    if(o.key==='reps')return 'factor='+s.inference_steer_factor;
    if(o.key==='stmp')return '$\\alpha$='+s.inference_alpha;
    if(o.key==='icv')return '$\\lambda$='+s.lambda+' (decay '+s.decay.join('/')+')';
    return '---';
  };
  const appTex=`\\begin{table}[h]
  \\centering
  \\scriptsize
  \\setlength{\\tabcolsep}{3pt}
  \\begin{tabular}{@{}llrlp{2.5cm}p{2.4cm}lr@{}}
    \\toprule
    Method & Site (Layers) & Params & Optimizer / LR & Batch / Ep. / Sched. & Loss & Strength & Tunes (Swp) \\\\
    \\midrule
`+order.map(k=>{
    const o=lh[k];
    const layers=o.steered_layers.length===48?'All 48':o.steered_layers.length>1?o.steered_layers[0]+'--'+o.steered_layers[o.steered_layers.length-1]:o.steered_layers.length===1?'L'+o.steered_layers[0]:'---';
    const opt=o.optimizer?o.optimizer.split('(')[0].trim()+(o.learning_rates?' ('+fmtLr(o.learning_rates)+')':''):'---';
    const sch=o.epochs?(o.batch_size?`bs=${o.batch_size}, ep=${o.epochs}`:`ep=${o.epochs}`):'---';
    const loss=o.loss?o.loss.type.split('(')[0].trim():'---';
    const tc=o.tuning_counts;
    return `    ${NAME[k]||o.method} & ${(o.push_site||'---').replace(/_/g,'\\_')} (${layers}) & ${fmtN(o.trainable_params)} & ${opt.replace(/_/g,'\\_')} & ${sch} & ${loss.replace(/_/g,'\\_')} & ${fmtStrTex(o).replace(/_/g,'\\_')} & ${tc.training_runs} (${tc.strengths_scored_600}) \\\\`;
  }).join('\n')+`
    \\bottomrule
  \\end{tabular}
  \\caption{Full hyperparameter, trainable-parameter, and tuning-budget specification across all evaluated methods on frozen \\texttt{google/gemma-3-12b-it}.}
  \\label{tab:hyperparams}
\\end{table}`;
  regTex('tex-app',appTex);

  const cleanSched=s=>s?String(s).replace(/;\s*run\s*#\d+\s+/i,'; held-out '):'—';
  $('#sec-app').innerHTML=
    '<div class="sh"><span class="num">App</span><h2>Appendix: Full Hyperparameter &amp; Parameter Table (Excluded from 5-Page Limit)</h2>'+
    '<div class="sh-actions">'+copyBtn('tex-app','Copy Appendix LaTeX')+'</div></div>'+
    '<div class="card"><div class="scrollx"><table class="tb left-cols compact"><thead><tr>'+
    '<th>Method</th><th>Site &amp; Layers</th><th>Trainable Params</th><th>Optimizer &amp; LR</th><th>Batch / Epochs / Schedule</th><th>Loss / Objective</th><th>Strength</th><th>Tuning (Runs / @600)</th>'+
    '</tr></thead><tbody>'+order.map(k=>{
      const o=lh[k], tc=o.tuning_counts;
      const layers=o.steered_layers.length===48?'All 48':o.steered_layers.length>1?o.steered_layers[0]+'–'+o.steered_layers[o.steered_layers.length-1]:o.steered_layers.length===1?'L'+o.steered_layers[0]:'—';
      return '<tr class="'+(k==='ags'?'ref':k==='post_hoc_ags_balanced'?'phrow':'')+'">'+
        '<td><b>'+esc(NAME[k]||o.method)+'</b></td>'+
        '<td>'+esc(o.push_site||'—')+' ('+layers+')</td>'+
        '<td style="text-align:right">'+fmtN(o.trainable_params)+'</td>'+
        '<td>'+esc(o.optimizer||'—')+(o.learning_rates?'<span class="ci-sub">'+esc(fmtLr(o.learning_rates))+'</span>':'')+'</td>'+
        '<td>'+(o.epochs?'batch '+o.batch_size+' · '+o.epochs+' ep':'—')+'<span class="ci-sub">'+esc(cleanSched(o.schedule))+'</span></td>'+
        '<td>'+esc(o.loss?o.loss.type:'—')+'</td>'+
        '<td>'+esc(fmtStr(o))+'</td>'+
        '<td style="text-align:right">'+tc.training_runs+' / '+tc.strengths_scored_600+'</td></tr>';
    }).join('')+'</tbody></table></div></div>';
})();

/* ---------- Scrollspy & Final Progress Init ---------- */
(function(){
  const links=$$('#sbNav a');
  const secs=links.map(a=>document.getElementById(a.getAttribute('href').slice(1))).filter(Boolean);
  const io=new IntersectionObserver(es=>{
    es.forEach(en=>{
      if(en.isIntersecting){
        links.forEach(a=>a.classList.toggle('on',a.getAttribute('href')==='#'+en.target.id));
      }
    });
  },{rootMargin:'-20% 0px -70% 0px'});
  secs.forEach(s=>io.observe(s));
  updateProgress();
})();
})();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
