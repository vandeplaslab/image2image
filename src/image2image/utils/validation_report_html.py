"""Self-contained HTML validation reports: one page per image pair, or one tab per pair for a study."""

from __future__ import annotations

import base64
import io
import math
from html import escape
from typing import Any

import numpy as np

from image2image.models.validation import CandidateAnalysis
from image2image.utils import validation_report_content as content
from image2image.utils.validation import CHI2_2D_95
from image2image.utils.validation_report_content import METHODS, ReportMaps, ReportPair, Rows, Table

_DARK = (
    "--bg:#12181c;--ink:#e4ecef;--soft:#9fb0b8;--line:#2f3c43;--accent:#6cbfdb;--pt:#3d9dbd;--ell:#e0685c;"
    "--noise:#2a4754;--bar:#2f7189;--hi:#20333c;color-scheme:dark"
)
_CSS = (
    """
:root{--bg:#fff;--ink:#17252c;--soft:#51646e;--line:#d5dfe4;--accent:#0b6382;--pt:#007fa8;--ell:#c8463c;--noise:#d3e6ee;--bar:#8fc3d6;--hi:#e3f0f5}
@media(prefers-color-scheme:dark){:root{"""
    + _DARK
    + """}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
h1,h2,h3,h4,p,figure,ul{margin:0}h1,h2,h3,h4{line-height:1.25;text-wrap:balance;overflow-wrap:anywhere}
a{color:var(--accent)}a:focus-visible,summary:focus-visible,button:focus-visible,input:focus-visible,[tabindex]:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
main{max-width:1120px;margin:0 auto;padding:36px 24px 64px}
header h1{font-size:28px;letter-spacing:-.01em}header p,.meta{color:var(--soft);margin-top:4px;overflow-wrap:anywhere}
.name{font-size:23px;margin-top:8px}.cand>.name{margin-top:64px;padding-top:20px;border-top:2px solid var(--ink)}
.lead{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,340px);gap:40px;margin-top:28px;align-items:start}
.lead.wide{grid-template-columns:minmax(0,1fr)}
.headline{font-size:25px;font-weight:600;max-width:26ch}.wide .headline{max-width:none}.lead p{max-width:62ch;margin-top:12px;white-space:pre-line;overflow-wrap:anywhere}
.lead .headline+p{margin-top:14px}.cmp{margin-top:24px}
section{margin-top:52px}.sec{font-size:20px;margin-bottom:4px}.sub{color:var(--soft);max-width:76ch;margin-bottom:18px;white-space:pre-line;overflow-wrap:anywhere}
.minor{font-size:15px;margin:26px 0 8px}.minor:first-child{margin-top:0}
.two{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:36px;align-items:start}.two>*{min-width:0}
.two.small{grid-template-columns:minmax(0,400px) minmax(0,1fr)}
.tw{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px}th{font-weight:600;text-align:left}
thead th{color:var(--soft);font-size:13px;border-bottom:1.5px solid var(--ink);padding:0 12px 6px 0;vertical-align:bottom}
td,tbody th{padding:7px 12px 7px 0;border-bottom:1px solid var(--line);vertical-align:top;overflow-wrap:anywhere}
tr>:last-child{padding-right:0}
.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;overflow-wrap:normal}
tbody th,.muted{font-weight:400;color:var(--soft)}.kv th{width:46%}.kv td{font-variant-numeric:tabular-nums}
.ev td:first-child{font-weight:600}.ev .none td:first-child{font-weight:400}.ev td:last-child{white-space:nowrap}
.hint{display:block;color:var(--soft);font-size:13px}
.st{display:inline-block;width:12px;height:12px;margin-right:7px;vertical-align:-1px}.s1{color:var(--accent)}.s0{color:var(--soft)}
.bar{width:36%;min-width:130px;padding-left:10px;text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}
.ev td,.lmt td{overflow-wrap:break-word}.lmt td:nth-child(2){white-space:nowrap}
.bar b{display:inline-block;width:46px;font-weight:600}.b{display:inline-block;width:calc(100% - 56px);vertical-align:middle;margin-right:8px}.b i{display:block;height:10px;background:var(--bar);border-radius:0 3px 3px 0}
.map{display:block;width:100%;height:auto;border-radius:4px;background:#000}
.map text{font:600 27px system-ui,sans-serif;fill:#fff;stroke:#10181c;stroke-width:6;paint-order:stroke;stroke-linejoin:round}.map .scale{font-size:24px}
.arrow{stroke:#ffd166;stroke-width:4.5}.dot{fill:#ffd166;stroke:#10181c;stroke-width:3}.ring{fill:none;stroke:#fff;stroke-width:2.5}
.target{display:block;width:100%;height:auto;max-width:440px}.target .grid{stroke:var(--line)}.target .zero{stroke:var(--soft)}
.target text{font:12px system-ui,sans-serif;fill:var(--ink)}.target .tick{fill:var(--soft)}
.pt{fill:var(--pt);stroke:var(--bg);stroke-width:1.5}.rms{fill:none;stroke:var(--soft);stroke-width:1.5;stroke-dasharray:6 4}
.ell{fill:none;stroke:var(--ell);stroke-width:2}.bias{stroke:var(--ell);stroke-width:4;stroke-linecap:round}.noise{fill:var(--noise)}
figcaption{font-size:13px;color:var(--soft);margin-top:8px}
.key{list-style:none;padding:0;margin-top:8px;display:flex;flex-wrap:wrap;gap:4px 16px;font-size:13px;color:var(--soft)}.key li{display:flex;align-items:center;gap:6px}.key i{display:block;width:11px;height:11px;border-radius:2px}
.key .k-pt{border-radius:50%;background:var(--pt)}.key .k-rms{width:16px;height:0;border-top:2px dashed var(--soft)}.key .k-ell{width:16px;height:10px;border:2px solid var(--ell);border-radius:50%}.key .k-bias{width:14px;height:4px;background:var(--ell)}.key .k-noise{border-radius:50%;background:var(--noise)}
.cbar{display:flex;align-items:center;gap:8px;font-size:13px;color:var(--soft);margin-top:8px;font-variant-numeric:tabular-nums}.cbar i{height:10px;flex:1;min-width:60px;border-radius:2px}
details{font-size:14px;margin-top:16px}summary{cursor:pointer;color:var(--accent);font-weight:600;width:fit-content}
.how p,.appendix p{max-width:78ch;color:var(--soft);margin-top:6px}.how h5,.appendix h5{margin:14px 0 0;font-size:14px}
details .tw{margin-top:10px}
.tools{display:none;flex-wrap:wrap;gap:8px 18px;align-items:center;font-size:13px;color:var(--soft);margin-bottom:10px;min-height:32px}.js .tools{display:flex}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:6px;overflow:hidden}.seg button{all:unset;cursor:pointer;padding:5px 11px;color:var(--ink)}.seg button+button{border-left:1px solid var(--line)}
.seg button[aria-pressed=true]{background:var(--accent);color:var(--bg)}.seg button:focus-visible{outline:2px solid var(--accent);outline-offset:-3px}
.tools label{display:flex;gap:7px;align-items:center}.tools input{width:110px;accent-color:var(--accent)}
.js [data-n]{cursor:pointer}tr[data-n].on td{background:var(--hi)}.lm.on .dot{r:13px;fill:#fff}.lm.on .pt{r:7px;fill:var(--bg);stroke:var(--pt);stroke-width:3}
.tabs{display:none;position:sticky;top:0;z-index:2;margin:28px 0 0;background:var(--bg);border-bottom:1px solid var(--line);overflow-x:auto}.js .tabs{display:flex}
.tabs button{all:unset;box-sizing:border-box;cursor:pointer;flex:none;padding:10px 16px 9px;border-bottom:3px solid transparent;font-size:14px;font-weight:600}
.tabs small{display:block;font-size:13px;font-weight:400;color:var(--soft)}.tabs button:hover{background:var(--hi)}.tabs button[aria-selected=true]{border-color:var(--accent);color:var(--accent)}
.tabs button:focus-visible{outline:2px solid var(--accent);outline-offset:-3px}
.panel{margin-top:28px}.js .panel[hidden]{display:none}html:not(.js) .panel+.panel{margin-top:72px}
.appendix{display:none}
@media(max-width:820px){main{padding:28px 16px 48px}.lead,.two,.two.small{grid-template-columns:minmax(0,1fr);gap:24px}.lead figure{max-width:400px}.two figure{max-width:520px}}
@media(max-width:480px){.bar{min-width:104px}.lmt{font-size:13px}.lmt td,.lmt th{padding-right:8px}}
@media print{
@page{size:A4;margin:14mm}
:root{--bg:#fff;--ink:#17252c;--soft:#51646e;--line:#d5dfe4;--accent:#0b6382;--pt:#007fa8;--ell:#c8463c;--noise:#d3e6ee;--bar:#8fc3d6;--hi:#fff;color-scheme:light}
*{print-color-adjust:exact;-webkit-print-color-adjust:exact}body{font-size:10.5pt}main{padding:0;max-width:none}
.js .tools,.js .tabs,details{display:none}.js .panel,.js .panel[hidden]{display:block}.panel+.panel:has(.cand),.appendix{break-before:page}
.lead{grid-template-columns:1fr 62mm;gap:8mm}.two,.two.small{grid-template-columns:76mm 1fr;gap:8mm}.two.even{grid-template-columns:1fr 1fr}
section{margin-top:9mm}figure,tr,.kv,.inp,.two{break-inside:avoid}.sec,.sub,.name,.minor{break-after:avoid}
table{font-size:9pt}.bar{width:26%;min-width:0}.lmt,.lmt th{font-size:8pt}.lmt td,.lmt th{padding-right:7px}.bar b{width:34px}.b{width:calc(100% - 44px)}.appendix{display:block;font-size:9pt}.appendix p{max-width:none}.appendix div{break-inside:avoid}
}
"""
)

_JS = """
(() => {
const all=(s,r=document)=>[...r.querySelectorAll(s)];
document.documentElement.classList.add('js');
all('.cand').forEach(root=>{
  let pin=null;
  const light=n=>all('[data-n]',root).forEach(e=>e.classList.toggle('on',e.dataset.n===n));
  all('[data-n]',root).forEach(e=>{
    e.onmouseenter=()=>light(e.dataset.n);
    e.onmouseleave=()=>light(pin);
    e.onclick=()=>{pin=pin===e.dataset.n?null:e.dataset.n;light(pin);};
  });
  all('[data-img]',root).forEach(b=>b.onclick=()=>{
    all('[data-img]',root).forEach(o=>o.setAttribute('aria-pressed',o===b));
    all('image[data-k]',root).forEach(i=>i.style.display=i.dataset.k===b.dataset.img?'':'none');
    all('.shown',root).forEach(e=>e.textContent=b.dataset.name);
    all('.overlay-key',root).forEach(e=>e.hidden=b.dataset.img!=='overlay');
  });
  all('input[type=range]',root).forEach(i=>i.oninput=()=>{
    all('.times',root).forEach(e=>e.textContent=(+i.value).toLocaleString('en-US'));
    all('.arrow',root).forEach(l=>{
      l.setAttribute('x2',+l.getAttribute('x1')+l.dataset.dx*i.value);
      l.setAttribute('y2',+l.getAttribute('y1')+l.dataset.dy*i.value);
    });
  });
});
const tabs=all('[role=tab]'),bar=document.querySelector('.tabs');
if(!tabs.length)return;
const open=(id,move)=>{
  if(!tabs.some(t=>t.dataset.tab===id))id=tabs[0].dataset.tab;
  tabs.forEach(t=>{
    const on=t.dataset.tab===id;
    t.setAttribute('aria-selected',on);t.tabIndex=on?0:-1;
    document.getElementById(t.dataset.tab).hidden=!on;
    if(on){t.scrollIntoView({block:'nearest',inline:'nearest'});if(move)t.focus({preventScroll:true});}
  });
  const top=bar.previousElementSibling.getBoundingClientRect().bottom+scrollY;
  if(scrollY>top)scrollTo(0,top);
};
const go=(id,move)=>{try{history.replaceState(null,'','#'+id);}catch(e){}open(id,move);};
tabs.forEach((t,i)=>{
  t.onclick=()=>go(t.dataset.tab);
  t.onkeydown=e=>{
    const to={ArrowRight:i+1,ArrowLeft:i-1,Home:0,End:tabs.length-1}[e.key];
    if(to===undefined)return;
    e.preventDefault();go(tabs[(to+tabs.length)%tabs.length].dataset.tab,true);
  };
});
all('a[data-open]').forEach(a=>a.onclick=e=>{e.preventDefault();go(a.dataset.open,true);});
addEventListener('hashchange',()=>open(location.hash.slice(1)));
open(location.hash.slice(1));
})();
"""

_OVERLAY_KEY = (("#d400d4", "Fixed"), ("#2fbf2f", "Moving"), ("#bbb", "Both"))
_IMAGE_NAMES = {
    "moving": ("Moving", "registered moving image"),
    "fixed": ("Fixed", "fixed image"),
    "overlay": ("Overlay", "fixed and registered moving images"),
}


def pair_document(pair: ReportPair, *, include_paths: bool) -> str:
    """Render the report of one image pair."""
    analysis = pair.analysis
    header = (
        f"<header><h1>Registration validation</h1><p>{escape(content.pair_title(pair))}</p>"
        f'<p>Analyzed {escape(content.date_text(analysis.created))}. <a href="report.pdf">PDF version</a></p></header>'
    )
    return _page("Registration validation", header + _pair_body(pair, "pair", 2, include_paths))


def study_document(pairs: list[ReportPair], *, include_paths: bool) -> str:
    """Render a study with an overview and one tab per image pair.

    Without scripts, and in print, the overview and every pair follow each other on one continuous page.
    """
    title = "Registration validation study"
    tabs = [_tab("overview", "Overview", f"{len(pairs)} image pairs" if len(pairs) != 1 else "1 image pair")]
    panels = [_panel("overview", _study_overview(pairs))]
    for index, pair in enumerate(pairs, 1):
        uid = f"pair-{index}"
        tabs.append(_tab(uid, pair.moving_image, f"on {pair.fixed_image}", _tab_note(pair)))
        body = f"<h2 class='name'>{escape(pair.name)}</h2>"
        if pair.analysis is None:
            body += f"<p class='sub'>{escape(pair.message)}</p>"
        else:
            body += (
                f"<p class='meta'>Analyzed {escape(content.date_text(pair.analysis.created))}. "
                f"<a href='{pair.folder}/report.html'>Report of this pair</a>, "
                f"<a href='{pair.folder}/report.pdf'>PDF</a></p>" + _pair_body(pair, uid, 3, include_paths)
            )
        panels.append(_panel(uid, body))
    body = (
        f"<header><h1>{title}</h1><p>{escape(content.study_sentence(pairs))}</p>"
        '<p><a href="report.pdf">PDF version</a> with every image pair</p></header>'
        f"<div class='tabs' role='tablist' aria-label='Image pairs'>{''.join(tabs)}</div>{''.join(panels)}"
    )
    return _page(title, body)


def _page(title: str, body: str) -> str:
    methods = "".join(f"<div><h5>{name}</h5><p>{escape(text)}</p></div>" for name, text in METHODS.items())
    return (
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{title}</title>\n<style>{_CSS}</style>\n</head>\n<body>\n<main>\n{body}\n"
        f"<section class='appendix'><h2 class='sec'>Appendix: methods</h2>{methods}</section>\n</main>\n"
        f"<script>{_JS}</script>\n</body>\n</html>\n"
    )


# Study
def _tab(uid: str, name: str, *notes: str) -> str:
    lines = "".join(f"<small>{escape(note)}</small>" for note in notes)
    return (
        f"<button type='button' role='tab' id='tab-{uid}' data-tab='{uid}' aria-controls='{uid}'>"
        f"{escape(name)}{lines}</button>"
    )


def _panel(uid: str, body: str) -> str:
    return f"<div class='panel' role='tabpanel' id='{uid}' aria-labelledby='tab-{uid}'>{body}</div>"


def _tab_note(pair: ReportPair) -> str:
    if pair.analysis is None:
        return "Analysis failed" if pair.error else "Not analyzed"
    medians = [c.validation["median"] for c in pair.analysis.candidates if c.validation.get("count")]
    if not medians:
        return "No landmark error"
    low, high = content.number(min(medians), 2), content.number(max(medians), 2)
    return f"Median {low} um" if low == high else f"Median {low} to {high} um"


def _study_overview(pairs: list[ReportPair]) -> str:
    table = content.study_table(pairs)
    head = "".join(
        _cell("th", name, index in table.numeric, " scope='col'") for index, name in enumerate(table.columns)
    )
    # Link rows to the tab of their pair; a pair has one row per registration.
    targets = [
        f"pair-{index}"
        for index, pair in enumerate(pairs, 1)
        for _ in (pair.analysis.candidates if pair.analysis is not None else [None])
    ]
    body = ""
    for target, row in zip(targets, table.rows, strict=True):
        body += f"<tr><td><a href='#{target}' data-open='{target}'>{escape(row[0])}</a></td>"
        if len(row) < len(table.columns):
            body += f"<td>{escape(row[1])}</td>"
            body += f"<td colspan='{len(table.columns) - 2}' class='muted'>{escape(row[2])}</td></tr>"
        else:
            body += "".join(_cell("td", cell, i in table.numeric) for i, cell in enumerate(row[1:], 1)) + "</tr>"
    return (
        "<h2 class='sec'>Landmark error by image pair</h2>"
        "<p class='sub'>Independent landmarks only. Distances are in um in each moving image.</p>"
        f"<div class='tw'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"
    )


# Pair
def _pair_body(pair: ReportPair, uid: str, level: int, include_paths: bool) -> str:
    candidates = pair.analysis.candidates
    comparison = (
        f"<div class='cmp'>{_table(content.comparison_table(pair))}</div>"
        "<p class='hint'>Distances are in um in the moving image.</p>"
    )
    body = ""
    if len(candidates) > 1:
        body = f"<div class='lead wide'><div>{_heading(level, 'headline', content.comparison_headline(pair))}{comparison}</div></div>"
        comparison = ""
    for index, (candidate, maps) in enumerate(zip(candidates, pair.maps, strict=True), 1):
        inner = level + 1 if len(candidates) > 1 else level
        name = _heading(level, "name", candidate.name) if len(candidates) > 1 else ""
        body += f"<div class='cand'>{name}{_lead(pair, candidate, maps, inner, comparison)}"
        body += _candidate_sections(pair, candidate, maps, f"{uid}-{index}", inner) + "</div>"
    return body + _inputs_section(pair, level, include_paths)


def _lead(pair: ReportPair, candidate: CandidateAnalysis, maps: ReportMaps, level: int, comparison: str) -> str:
    text = "".join(f"<p>{escape(item)}</p>" for item in content.summary_paragraphs(pair, candidate))
    figure = _map(maps, _image(maps.overlay, maps), "Fixed and registered moving image overlap") + _key(_OVERLAY_KEY)
    return (
        f"<div class='lead'><div>{_heading(level, 'headline', content.headline(candidate))}{text}{comparison}</div>"
        f"<figure>{figure}</figure></div>"
    )


def _candidate_sections(pair: ReportPair, candidate: CandidateAnalysis, maps: ReportMaps, uid: str, level: int) -> str:
    sections = [
        _section(
            level,
            "What was measured",
            "Each row is separate evidence. No pass or fail threshold is applied.",
            _evidence_table(candidate),
        ),
        _landmark_section(pair, candidate, maps, uid, level),
    ]
    direction = content.direction_rows(candidate.direction.get("independent", {}))
    if direction:
        stats = candidate.direction["independent"]
        sections.append(
            _section(
                level,
                "Direction of error",
                content.direction_sentence(stats),
                _two(
                    _target(candidate, stats, uid),
                    _key_value(direction) + _how("Directional bias"),
                    "small",
                ),
            )
        )
    if candidate.localization:
        noise = content.noise_table(candidate)
        if noise is not None:
            sections.append(
                _section(
                    level,
                    "Localization noise",
                    "How much of the observed error comes from placing the landmarks (um, moving image).",
                    _table(noise) + _how("Localization error"),
                )
            )
    if candidate.automatic:
        sections.append(_automatic_section(candidate, maps, uid, level))
    if candidate.residual_map:
        sections.append(_shift_section(candidate, maps, level))
    if candidate.masks:
        figure = _map(maps, _image(maps.masks, maps), "Region agreement on the fixed image") + _key(
            (("#4dcc4d", "Agreement"), ("#f0f", "Fixed only"), ("#00b2ff", "Moving only"))
        )
        table = _table(content.overlap_table(candidate)) + _how("Region overlap")
        sections.append(
            _section(level, "Region overlap", "Corresponding regions on the fixed grid.", _two(figure, table))
        )
    sections.append(_deformation_section(pair, candidate, maps, level))
    if candidate.fitting.get("count"):
        sections.append(
            _section(
                level,
                "Fitting residuals",
                "Residuals of the landmarks used to calculate the registration. They are not independent accuracy.",
                _key_value(content.fitting_rows(candidate)) + _how("Fitting evidence and interpretation"),
            )
        )
    return "".join(sections)


def _evidence_table(candidate: CandidateAnalysis) -> str:
    rows = ""
    for item in content.evidence(candidate):
        hint = f"<span class='hint'>{escape(item.hint)}</span>" if item.hint else ""
        fill = "<circle cx='6' cy='6' r='5' fill='currentColor'/>"
        ring = "<circle cx='6' cy='6' r='4.25' fill='none' stroke='currentColor' stroke-width='1.5'/>"
        icon = f"<svg class='st' viewBox='0 0 12 12' aria-hidden='true'>{fill if item.measured else ring}</svg>"
        rows += (
            f"<tr class='{'' if item.measured else 'none'}'><td>{item.name}</td><td>{escape(item.result)}{hint}</td>"
            f"<td>{escape(item.basis)}</td><td class='s{int(item.measured)}'>{icon}{item.status}</td></tr>"
        )
    head = "".join(f"<th scope='col'>{name}</th>" for name in ("Evidence", "Result", "Based on", "Status"))
    return f"<div class='tw'><table class='ev'><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>"


def _landmark_section(pair: ReportPair, candidate: CandidateAnalysis, maps: ReportMaps, uid: str, level: int) -> str:
    rows = content.measured_landmarks(candidate)
    values = content.landmark_values(candidate, automatic=False)
    if values is None:
        return ""
    notes = ""
    if cautions := content.landmark_cautions(candidate):
        notes += _heading(level + 1, "minor", "Check independence") + _key_value(cautions)
    if excluded := content.excluded_landmarks(candidate):
        notes += _heading(level + 1, "minor", "Excluded landmarks") + _key_value(excluded)
    more = f"<details><summary>All landmark values</summary>{_table(values)}</details>"
    more += _how("Independent landmark accuracy")
    if not rows:
        return _section(level, "Landmark error", "No independent landmark could be measured.", notes + more)
    table = content.landmark_table(candidate)
    head = "".join(
        _cell("th", name, index in table.numeric, " scope='col'") for index, name in enumerate(table.columns[:-1])
    )
    body = ""
    for row, cells in zip(rows, table.rows, strict=True):
        body += f"<tr data-n='{cells[0]}'>"
        body += "".join(_cell("td", cell, index in table.numeric) for index, cell in enumerate(cells[:-1]))
        width = 100 * row["error_um"] / pair.error_limit
        body += f"<td class='bar'><span class='b'><i style='width:{width:.1f}%'></i></span><b>{cells[-1]}</b></td></tr>"
    listing = (
        f"<div class='tw'><table class='lmt'><thead><tr>{head}<th scope='col' class='bar'>{table.columns[-1]}</th></tr></thead>"
        f"<tbody>{body}</tbody></table></div>"
    )
    times = content.arrow_magnification(rows, maps)
    step = max(1, times // 100)
    buttons = "".join(
        f"<button type='button' data-img='{key}' data-name='{name}' aria-pressed='{'true' if key == 'moving' else 'false'}'>"
        f"{label}</button>"
        for key, (label, name) in _IMAGE_NAMES.items()
    )
    images = "".join(
        _image(getattr(maps, key), maps, f" data-k='{key}'" + ("" if key == "moving" else " style='display:none'"))
        for key in _IMAGE_NAMES
    )
    figure = (
        f"<div class='tools'><span class='seg' role='group' aria-label='Image shown'>{buttons}</span>"
        f"<label>Arrow length <input type='range' min='{step}' max='{2 * times}' step='{step}' value='{times}'></label></div>"
        + _map(maps, images + _arrows(rows, maps, times, uid), "Landmark positions and residuals")
        + f"<div class='overlay-key' hidden>{_key(_OVERLAY_KEY)}</div>"
        f"<figcaption>Shown on the <span class='shown'>{_IMAGE_NAMES['moving'][1]}</span>. Arrows run from the observed to "
        f"the predicted position, drawn at <span class='times'>{times:,}</span> times their real length.</figcaption>"
    )
    note = "Numbered from largest to smallest error. Distances are in um in the moving image."
    return _section(level, "Landmark error", note, _two(figure, listing + notes + more))


def _automatic_section(candidate: CandidateAnalysis, maps: ReportMaps, uid: str, level: int) -> str:
    rows = content.measured_landmarks(candidate, automatic=True)
    details = _key_value(content.automatic_rows(candidate))
    if excluded := content.excluded_landmarks(candidate, automatic=True):
        details += _heading(level + 1, "minor", "Excluded landmarks") + _key_value(excluded)
    values = content.landmark_values(candidate, automatic=True)
    if values is not None:
        details += f"<details><summary>Automatic landmark residuals</summary>{_table(values)}</details>"
    details += _how("Automatic evidence")
    if rows:
        times = content.arrow_magnification(rows, maps)
        marks = _arrows(rows, maps, times, f"{uid}-auto", linked=False)
        figure = _map(maps, _image(maps.moving, maps) + marks, "Automatic landmark positions and residuals")
        figure += (
            "<figcaption>Shown on the registered moving image. Arrows are drawn at "
            f"<span class='times'>{times:,}</span> times their real length.</figcaption>"
        )
        details = _two(figure, details)
    note = "Matched by image similarity. They are not independent ground truth and are not pooled with the landmarks above."
    return _section(level, "Automatic landmarks", note, details)


def _shift_section(candidate: CandidateAnalysis, maps: ReportMaps, level: int) -> str:
    details = _key_value(content.shift_rows(candidate)) + _how("Automatic evidence")
    note = "Local shift between the two images, estimated tile by tile from image similarity (um, fixed image)."
    if maps.shift is None or not np.isfinite(maps.shift).any():
        return _section(level, "Residual shift map", note, details)
    limit, label = content.shift_scale(maps.shift)
    color = _colors("magma", maps.shift / limit)
    image = _image(maps.shift, maps, " style='image-rendering:pixelated'", color=color, extent=maps.shift_extent)
    caption = "Colored tiles were accepted; the fixed image shows through elsewhere."
    positions = np.argwhere(np.isfinite(maps.shift))
    if len(positions) <= content.MAX_LABELS:
        left, top, width, height = maps.shift_extent
        ny, nx = maps.shift.shape
        for y, x in positions:
            cx, cy = _place(maps, left + (x + 0.5) * width / nx, top + (y + 0.5) * height / ny)
            image += f"<circle class='ring' cx='{cx:.1f}' cy='{cy:.1f}' r='17'/>"
        caption = "Circles mark the accepted tiles on the fixed image."
    figure = (
        _map(maps, _image(maps.fixed, maps) + image, "Residual shift map on the fixed image")
        + _color_bar("magma", "0", label)
        + f"<figcaption>{caption}</figcaption>"
    )
    return _section(level, "Residual shift map", note, _two(figure, details))


def _deformation_section(pair: ReportPair, candidate: CandidateAnalysis, maps: ReportMaps, level: int) -> str:
    details = _key_value(content.deformation_rows(candidate)) + _how("Deformation and area change")
    if not content.is_aligned(candidate) and np.isfinite(maps.log2_area).any():
        limit = pair.area_limit
        color = _colors("coolwarm", maps.log2_area / (2 * limit) + 0.5)
        color[maps.nonpositive] = (128, 0, 128, 255)
        background = "<rect width='100%' height='100%' fill='#ccc'/>"
        figure = (
            _map(maps, background + _image(maps.log2_area, maps, color=color), "Local area change")
            + _color_bar("coolwarm", f"-{content.number(limit)}", f"+{content.number(limit)}")
            + "<figcaption>log2 of the moving-to-fixed area ratio: positive is expansion, negative is compression. "
            "Gray is not measured; purple is a nonpositive Jacobian.</figcaption>"
        )
        details = _two(figure, details)
    return _section(level, "Deformation", content.deformation_sentence(candidate), details)


def _inputs_section(pair: ReportPair, level: int, include_paths: bool) -> str:
    analysis = pair.analysis
    registrations = content.registration_table(analysis)
    links = ", ".join(f"<a href='{escape(target)}'>{escape(name)}</a>" for name, target in content.file_links(pair))
    body = _table(content.input_table(analysis), "inp", first_header=True)
    if registrations is not None:
        body += _heading(level + 1, "minor", "Registrations") + _table(registrations)
    settings = _heading(level + 1, "minor", "Analysis settings") + _key_value(content.setting_rows(analysis))
    software = _heading(level + 1, "minor", "Software") + _key_value(list(analysis.versions.items()))
    body += f"<div class='two even' style='margin-top:28px'><div>{settings}</div><div>{software}</div></div>"
    body += f"<p class='hint' style='margin-top:18px'>Full-precision values and complete provenance: {links}</p>"
    body += _how(
        "Sampling and calibration", "Fitting evidence and interpretation", "Diagnostic figures", title="Other methods"
    )
    note = f"{analysis.session.independence_note}\n{content.privacy_text(include_paths)}"
    return _section(level, "Inputs and settings", note, body)


# Building blocks
def _heading(level: int, name: str, text: str) -> str:
    level = min(level, 6)
    return f"<h{level} class='{name}'>{escape(text)}</h{level}>"


def _section(level: int, title: str, note: str, body: str) -> str:
    return f"<section>{_heading(level, 'sec', title)}<p class='sub'>{escape(note)}</p>{body}</section>"


def _two(figure: str, details: str, name: str = "") -> str:
    return f"<div class='two {name}'><figure>{figure}</figure><div>{details}</div></div>"


def _how(*names: str, title: str = "How this is measured") -> str:
    parts = [(f"<h5>{name}</h5>" if len(names) > 1 else "") + f"<p>{escape(METHODS[name])}</p>" for name in names]
    return f"<details class='how'><summary>{title}</summary>{''.join(parts)}</details>"


def _cell(tag: str, text: str, numeric: bool, attributes: str = "") -> str:
    return f"<{tag}{attributes}{' class=n' if numeric else ''}>{escape(text)}</{tag}>"


def _table(table: Table, name: str = "", *, first_header: bool = False) -> str:
    head = "".join(_cell("th", text, i in table.numeric, " scope='col'") for i, text in enumerate(table.columns))
    body = ""
    for row in table.rows:
        cells = [_cell("td", text, i in table.numeric) for i, text in enumerate(row)]
        if first_header:
            cells[0] = _cell("th", row[0], False, " scope='row'")
        body += f"<tr>{''.join(cells)}</tr>"
    return f"<div class='tw'><table class='{name}'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def _key_value(rows: Rows) -> str:
    body = "".join(f"<tr><th scope='row'>{escape(name)}</th><td>{escape(value)}</td></tr>" for name, value in rows)
    return f"<table class='kv'><tbody>{body}</tbody></table>"


def _key(items: tuple[tuple[str, str], ...]) -> str:
    rows = "".join(f"<li><i style='background:{color}'></i>{name}</li>" for color, name in items)
    return f"<ul class='key'>{rows}</ul>"


def _color_bar(name: str, low: str, high: str) -> str:
    colors = ",".join("#{:02x}{:02x}{:02x}".format(*color[:3]) for color in _colors(name, np.linspace(0, 1, 9)))
    return f"<div class='cbar'><span>{low}</span><i style='background:linear-gradient(to right,{colors})'></i><span>{high}</span></div>"


# Figures. Maps use SVG units in which the longest side of the image is 1000.
def _scale(maps: ReportMaps) -> float:
    return 1000 / max(maps.extent[2:])


def _place(maps: ReportMaps, x: float, y: float) -> tuple[float, float]:
    scale = _scale(maps)
    return (x - maps.extent[0]) * scale, (y - maps.extent[1]) * scale


def _colors(name: str, values: np.ndarray) -> np.ndarray:
    """Map values in 0-1 to RGBA bytes; missing values are transparent."""
    from matplotlib import colormaps

    return colormaps[name](np.ma.masked_invalid(values), bytes=True)


def _image(
    values: np.ndarray,
    maps: ReportMaps,
    attributes: str = "",
    *,
    color: np.ndarray | None = None,
    extent: tuple[float, float, float, float] | None = None,
) -> str:
    """Embed an image in a map: JPEG for grayscale or RGB values, PNG for RGBA ``color``."""
    from matplotlib.image import imsave

    buffer = io.BytesIO()
    if color is None:
        rgb = np.repeat(values[..., None], 3, axis=2) if values.ndim == 2 else values
        pixels = np.ascontiguousarray((255 * np.clip(rgb, 0, 1)).round().astype(np.uint8))
        imsave(buffer, pixels, format="jpeg", pil_kwargs={"quality": 88})
        kind = "jpeg"
    else:
        imsave(buffer, np.ascontiguousarray(color), format="png")
        kind = "png"
    left, top, width, height = extent or maps.extent
    x, y = _place(maps, left, top)
    scale = _scale(maps)
    return (
        f"<image x='{x:.2f}' y='{y:.2f}' width='{width * scale:.2f}' height='{height * scale:.2f}' "
        f"preserveAspectRatio='none' href='data:image/{kind};base64,{base64.b64encode(buffer.getvalue()).decode()}'{attributes}/>"
    )


def _map(maps: ReportMaps, inner: str, label: str) -> str:
    """Draw a physically scaled map with a scale bar, limited in height for tall images."""
    width, height = (value * _scale(maps) for value in maps.extent[2:])
    length, text = content.scale_bar(maps.extent[2])
    x, y, bar = width - 30, height - 30, length * _scale(maps)
    return (
        f"<svg class='map' style='max-width:{620 * width / height:.0f}px' viewBox='0 0 {width:.1f} {height:.1f}' role='img' "
        f"aria-label='{label}'>{inner}<line x1='{x - bar:.1f}' x2='{x:.1f}' y1='{y:.1f}' y2='{y:.1f}' stroke='#fff' "
        f"stroke-width='6'/><text class='scale' x='{x - bar / 2:.1f}' y='{y - 14:.1f}' text-anchor='middle'>{text}</text></svg>"
    )


def _arrows(rows: list[dict[str, Any]], maps: ReportMaps, times: int, uid: str, *, linked: bool = True) -> str:
    """Draw residuals from the observed towards the predicted position in the fixed frame."""
    marks = (
        f"<defs><marker id='{uid}-head' viewBox='0 0 8 8' refX='6.5' refY='4' markerWidth='4.2' markerHeight='4.2' "
        "orient='auto'><path d='M0 0L8 4L0 8z' fill='#ffd166'/></marker></defs>"
    )
    scale = _scale(maps)
    for index, row in enumerate(rows, 1):
        dx, dy = content.fixed_residual(row)
        x, y = _place(maps, row["fixed_x"] - dx, row["fixed_y"] - dy)
        dx, dy = dx * scale, dy * scale
        label = ""
        if linked and len(rows) <= content.MAX_LABELS:
            side, anchor = (-17, "end") if dx > 0 else (17, "start")
            label = f"<text x='{x + side:.1f}' y='{y + 9:.1f}' text-anchor='{anchor}'>{index}</text>"
        link = f" data-n='{index}'" if linked else ""
        marks += (
            f"<g class='lm'{link}><title>{escape(str(row['id']))}: {content.um(row['error_um'])}</title>"
            f"<circle cx='{x:.1f}' cy='{y:.1f}' r='26' fill='transparent'/>"
            f"<line class='arrow' x1='{x:.2f}' y1='{y:.2f}' x2='{x + dx * times:.2f}' y2='{y + dy * times:.2f}' "
            f"data-dx='{dx:.5g}' data-dy='{dy:.5g}' marker-end='url(#{uid}-head)'/>"
            f"<circle class='dot' cx='{x:.1f}' cy='{y:.1f}' r='8'/>{label}</g>"
        )
    return marks


def _target(candidate: CandidateAnalysis, stats: dict[str, Any], uid: str) -> str:
    """Plot residual vectors around zero with their RMS, spread, mean offset and localization noise."""
    rows = content.measured_landmarks(candidate)
    limit = 1.12 * max(row["error_um"] for row in rows)
    if limit <= 0:
        limit = 1.0
    center, scale = 190, 170 / limit

    def at(value: float) -> float:
        return center + value * scale

    step = content.nice_number(limit / 2.5)
    shapes = ""
    for index in range(-int(limit // step), int(limit // step) + 1):
        place, name, text = at(index * step), "grid" if index else "zero", f"{index * step:g}"
        shapes += f"<path class='{name}' d='M{place:.1f} 20V360M20 {place:.1f}H360'/>"
        shapes += f"<text class='tick' x='{place:.1f}' y='376' text-anchor='middle'>{text}</text>"
        if index:
            shapes += f"<text class='tick' x='24' y='{place - 4:.1f}'>{text}</text>"
    items = [("k-pt", "Landmark residual"), ("k-rms", f"RMS, {content.um(candidate.validation.get('rms'))}")]
    curves = ""
    radius = math.sqrt(CHI2_2D_95) * scale
    if stats.get("sigma_x"):
        curves += f"<ellipse class='noise' cx='{center}' cy='{center}' rx='{radius * stats['sigma_x']:.1f}' ry='{radius * stats['sigma_y']:.1f}'/>"
        items.append(("k-noise", "95% localization noise"))
    curves += f"<circle class='rms' cx='{center}' cy='{center}' r='{candidate.validation['rms'] * scale:.1f}'/>"
    x, y = at(stats["mean_dx"]), at(stats["mean_dy"])
    if stats.get("covariance") is not None:
        values, _ = np.linalg.eigh(np.asarray(stats["covariance"], dtype=float))
        major, minor = radius * np.sqrt(np.clip(values[::-1], 0, None))
        curves += (
            f"<ellipse class='ell' rx='{major:.1f}' ry='{minor:.1f}' "
            f"transform='translate({x:.1f} {y:.1f}) rotate({stats['angle_deg']:.1f})'/>"
        )
        items.append(("k-ell", "95% covariance"))
    curves += f"<line class='bias' x1='{center}' y1='{center}' x2='{x:.1f}' y2='{y:.1f}'/>"
    items.append(("k-bias", "Mean offset"))
    points = ""
    for index, row in enumerate(rows, 1):
        x, y = at(row["dx_um"]), at(row["dy_um"])
        side, anchor = (9, "start") if row["dx_um"] > 0 else (-9, "end")
        label = f"<text x='{x + side:.1f}' y='{y + 4:.1f}' text-anchor='{anchor}'>{index}</text>"
        points += (
            f"<g class='lm' data-n='{index}'><title>{escape(str(row['id']))}: dX {content.number(row['dx_um'])}, "
            f"dY {content.number(row['dy_um'])} um</title><circle cx='{x:.1f}' cy='{y:.1f}' r='14' fill='transparent'/>"
            f"<circle class='pt' cx='{x:.1f}' cy='{y:.1f}' r='5'/>{label if len(rows) <= content.MAX_LABELS else ''}</g>"
        )
    key = "".join(f"<li><i class='{name}'></i>{text}</li>" for name, text in items)
    return (
        "<svg class='target' viewBox='0 0 380 404' role='img' aria-label='Residual vectors around zero error'>"
        f"<defs><clipPath id='{uid}-clip'><rect x='20' y='20' width='340' height='340'/></clipPath></defs>"
        f"{shapes}<g clip-path='url(#{uid}-clip)'>{curves}</g>{points}"
        "<text class='tick' x='190' y='397' text-anchor='middle'>dX (um), dY down as in the image</text></svg>"
        f"<ul class='key'>{key}</ul>"
    )
