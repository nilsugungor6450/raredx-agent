"""Visual layer of the RareDx app: styles, inline SVG graphics and Altair charts.

app.py decides what to show; this module decides how it looks. Icons are inline SVG
(Lucide-style strokes), never emoji. Altair ships with Streamlit: no extra dependency.
Every value that comes from a run file goes through esc(), because run files can be
shared and opened by other people.
"""
import html
import math

import altair as alt
import pandas as pd
import streamlit as st

# Light editorial clinical palette (cool paper, ink, sea-glass accent — not purple/dark/cream kitsch)
INK = "#1c2430"
MUTED = "#5a6573"
LINE = "#d8dee6"
NAVY = "#243447"
TEAL = "#1a5f6a"
TEAL_LIGHT = "#3d8a96"
VIOLET = "#3d6b8a"  # slate-blue, not purple
BLUE = "#2f5d7a"
AMBER = "#8b5a2b"
CORAL = "#9a3b3b"
SLATE = "#8a94a1"
PAPER = "#f3f5f7"
SURFACE = "#ffffff"
WASH = "#e4ebf0"

STAGES = {"APPROVAL": (4, "Approved"), "PHASE_4": (4, "Approved"), "PHASE_3": (3, "Phase 3"),
          "PHASE_2_3": (3, "Phase 3"), "PHASE_2": (2, "Phase 2"), "PHASE_1_2": (2, "Phase 2"),
          "PHASE_1": (1, "Phase 1"), "EARLY_PHASE_1": (1, "Phase 1")}

ICONS = {
    "dna": '<path d="M2 15c6.667-6 13.333 0 20-6"/><path d="M9 22c1.798-1.998 2.518-3.995 2.807-5.993"/>'
           '<path d="M15 2c-1.798 1.998-2.518 3.995-2.807 5.993"/><path d="m17 6-2.5-2.5"/><path d="m14 8-1-1"/>'
           '<path d="m7 18 2.5 2.5"/><path d="m3.5 14.5.5.5"/><path d="m20 9 .5.5"/><path d="m6.5 12.5 1 1"/>'
           '<path d="m16.5 10.5 1 1"/><path d="m10 16 1.5 1.5"/>',
    "file": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/>'
            '<path d="M16 13H8"/><path d="M16 17H8"/>',
    "filter": '<path d="M22 3H2l8 9.46V19l4 2v-8.54z"/>',
    "route": '<circle cx="6" cy="19" r="3"/><path d="M9 19h8.5a3.5 3.5 0 0 0 0-7h-11a3.5 3.5 0 0 1 0-7H15"/>'
             '<circle cx="18" cy="5" r="3"/>',
    "coin": '<circle cx="12" cy="12" r="10"/><path d="M15 9.5a3 2.5 0 0 0-3-1.5c-1.7 0-3 .9-3 2s1.3 2 3 2 3 .9 3 2'
            '-1.3 2-3 2a3 2.5 0 0 1-3-1.5"/><path d="M12 6v2M12 16v2"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "user": '<path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/>',
    "search": '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
    "book": '<path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20V3H6.5A2.5 2.5 0 0 0 4 5.5z"/><path d="M4 19.5V21h16"/>',
    "pill": '<path d="m10.5 20.5 10-10a4.95 4.95 0 1 0-7-7l-10 10a4.95 4.95 0 1 0 7 7Z"/><path d="m8.5 8.5 7 7"/>',
    "check": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/>'
             '<path d="m9 15 2 2 4-4"/>',
    "chip": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/>'
            '<path d="M15 2v2M15 20v2M2 15h2M2 9h2M20 15h2M20 9h2M9 2v2M9 20v2"/>',
    "layers": '<path d="m12 2 10 5-10 5L2 7z"/><path d="m2 17 10 5 10-5"/><path d="m2 12 10 5 10-5"/>',
    "alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/>'
             '<path d="M12 9v4"/><path d="M12 17h.01"/>',
}

# tool name -> (label, icon, colour) for the step timeline
TOOLS = {
    "map_phenotype_to_hpo": ("Phenotype", "user", VIOLET),
    "triage_variants": ("Triage", "filter", TEAL),
    "get_gene_phenotype_match": ("Phenotype match", "target", VIOLET),
    "get_variant_evidence": ("Evidence", "search", TEAL),
    "check_variant": ("Evidence", "search", TEAL),
    "find_literature": ("Literature", "book", BLUE),
    "find_therapy_options": ("Therapy", "pill", AMBER),
    "finish_report": ("Report", "check", NAVY),
}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,500;6..72,600;6..72,700&family=Source+Sans+3:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');

[data-testid="stAppDeployButton"] {{ display: none; }}
.stApp {{ background:
    radial-gradient(120% 80% at 10% -10%, {WASH} 0%, transparent 55%),
    radial-gradient(90% 60% at 100% 0%, #dfe8ee 0%, transparent 45%),
    {PAPER}; }}
.block-container, [data-testid="stMainBlockContainer"] {{ max-width: 920px; padding-top: 2.2rem; padding-bottom: 4rem; }}
section[data-testid="stSidebar"] {{ background: {WASH} !important; border-right: 1px solid {LINE}; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 2px; border-bottom: 1px solid {LINE}; }}
.stTabs [data-baseweb="tab"] {{ padding: 8px 12px; font-weight: 600; color: {MUTED}; }}
.stTabs [aria-selected="true"] {{ color: {TEAL}; }}

.rx-icon {{ width: 1em; height: 1em; stroke: currentColor; fill: none; stroke-width: 1.75;
            stroke-linecap: round; stroke-linejoin: round; flex: none; }}
.rx-label {{ display: flex; align-items: center; gap: 7px; font-size: .68rem; font-weight: 650;
             letter-spacing: .14em; text-transform: uppercase; color: {MUTED}; margin: 2px 0 10px; }}

.rx-hero {{ position: relative; overflow: hidden; padding: 48px 8px 28px; margin: 0 0 8px;
            text-align: left; color: {INK};
            background: transparent; border: none; box-shadow: none; border-radius: 0; }}
.rx-brand {{ font-family: 'Newsreader', Georgia, serif; font-size: clamp(3rem, 8vw, 4.4rem); font-weight: 600;
             letter-spacing: -.03em; line-height: .95; color: {INK}; margin: 0 0 14px; }}
.rx-eyebrow {{ font-size: .7rem; font-weight: 650; letter-spacing: .18em; text-transform: uppercase;
               color: {TEAL}; margin-bottom: 10px; }}
.rx-hero-title {{ display: none; }}
.rx-hero-sub {{ max-width: 34rem; color: {MUTED}; font-size: 1.12rem; line-height: 1.55;
                font-weight: 400; margin: 0; }}
.rx-chips {{ display: none; }}
.rx-hero-art {{ display: none; }}

.rx-composer {{ margin: 8px 0 10px; padding: 18px 20px 16px; background: {SURFACE};
                border: 1px solid {LINE}; border-radius: 4px;
                border-left: 3px solid {TEAL};
                box-shadow: 0 12px 40px -28px rgba(28,36,48,.28); }}
.rx-composer-hint {{ font-size: .88rem; color: {MUTED}; line-height: 1.5; margin: 0 0 10px; }}
.rx-composer-formats {{ font-size: .76rem; color: {SLATE}; margin: 0; letter-spacing: .01em;
                        font-family: 'IBM Plex Mono', ui-monospace, Menlo, monospace; }}
div[data-testid="stTextArea"] textarea {{
  font-family: 'Source Sans 3', 'Segoe UI', sans-serif !important;
  font-size: 1.02rem !important; line-height: 1.5 !important;
  border-radius: 4px !important; min-height: 110px !important;
}}
div[data-testid="stFileUploader"] {{
  background: {SURFACE}; border: 1px dashed {LINE}; border-radius: 4px; padding: 4px 8px 8px;
  margin-bottom: 8px;
}}

.rx-pagehead {{ display: flex; align-items: flex-end; justify-content: space-between; gap: 24px;
                padding-bottom: 16px; margin-bottom: 22px; border-bottom: 1px solid {LINE}; }}
.rx-pagehead .rx-eyebrow {{ color: {TEAL}; }}
.rx-pagehead-title {{ font-family: 'Newsreader', Georgia, serif; font-size: 2.1rem; font-weight: 600;
                      letter-spacing: -.02em; color: {INK}; margin: 4px 0 6px; line-height: 1.15; }}
.rx-pagehead p {{ color: {MUTED}; max-width: 760px; margin: 0; line-height: 1.55; }}

.rx-card {{ background: {SURFACE}; border: 1px solid {LINE}; border-radius: 4px; padding: 16px 18px;
            margin-bottom: 12px; line-height: 1.6; color: {INK}; box-shadow: none; }}

.rx-stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px;
             margin: 6px 0 18px; }}
.rx-stat {{ display: flex; gap: 12px; align-items: center; background: {SURFACE}; border: 1px solid {LINE};
            border-radius: 4px; padding: 14px 16px; }}
.rx-stat-icon {{ display: flex; align-items: center; justify-content: center; width: 38px; height: 38px;
                 border-radius: 4px; font-size: 19px; background: {WASH}; color: {TEAL}; }}
.rx-stat-value {{ font-family: 'Newsreader', Georgia, serif; font-size: 1.5rem; font-weight: 600;
                  color: {INK}; line-height: 1.1; font-variant-numeric: tabular-nums; }}
.rx-stat-label {{ font-size: .74rem; color: {MUTED}; margin-top: 2px; }}

.rx-verdict {{ position: relative; overflow: hidden; display: flex; flex-wrap: wrap; align-items: center;
               justify-content: space-between; gap: 18px; padding: 22px 26px; margin: 6px 0 14px;
               border-radius: 4px; background: {SURFACE}; border: 1px solid {LINE};
               border-left: 3px solid {TEAL}; }}
.rx-verdict-gene {{ font-family: 'Newsreader', Georgia, serif; font-size: 2.6rem; font-weight: 600;
                    color: {TEAL}; letter-spacing: -.03em; line-height: 1; margin: 2px 0 12px; }}
.rx-verdict-side {{ text-align: right; color: {MUTED}; font-size: .85rem; line-height: 1.7; }}
.rx-verdict-failed {{ border-left-color: {CORAL}; }}

.rx-pill {{ display: inline-flex; align-items: center; gap: 6px; padding: 3px 9px; border-radius: 3px;
            font-size: .76rem; font-weight: 600; margin: 2px 6px 2px 0; border: 1px solid transparent; }}
.rx-pill-teal {{ background: #e8f2f3; color: {TEAL}; border-color: #c5dce0; }}
.rx-pill-violet {{ background: #eaf0f4; color: {VIOLET}; border-color: #c9d5df; }}
.rx-pill-coral {{ background: #f5eaea; color: {CORAL}; border-color: #e0c8c8; }}
.rx-pill-amber {{ background: #f3eee6; color: {AMBER}; border-color: #e0d2bc; }}
.rx-pill-slate {{ background: {WASH}; color: {MUTED}; border-color: {LINE}; }}
.rx-mono {{ font-family: 'IBM Plex Mono', ui-monospace, Menlo, monospace; font-size: .78rem; }}

.rx-funnel {{ display: flex; flex-direction: column; gap: 7px; }}
.rx-fun-row {{ display: grid; grid-template-columns: 200px 1fr; align-items: center; gap: 12px; }}
.rx-fun-label {{ font-size: .82rem; color: {MUTED}; text-align: right; }}
.rx-fun-bar {{ height: 26px; border-radius: 3px; display: flex; align-items: center; justify-content: flex-end;
               padding: 0 10px; font-weight: 650; font-size: .82rem; min-width: 38px;
               font-variant-numeric: tabular-nums; }}

.rx-tl {{ position: relative; padding: 0 0 4px 44px; margin: 0; }}
.rx-tl::before {{ content: ""; position: absolute; left: 15px; top: 34px; bottom: -18px; width: 1px;
                  background: {LINE}; }}
.rx-tl-last::before {{ display: none; }}
.rx-tl-dot {{ position: absolute; left: 0; top: 0; width: 32px; height: 32px; border-radius: 50%;
              display: flex; align-items: center; justify-content: center; font-size: 15px; }}
.rx-tl-head {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; min-height: 32px; }}
.rx-tl-step {{ font-size: .72rem; font-weight: 700; color: {SLATE}; letter-spacing: .06em; }}
.rx-tl-tool {{ font-family: 'IBM Plex Mono', ui-monospace, Menlo, monospace; font-size: .8rem;
               font-weight: 500; color: {INK}; word-break: break-word; }}
.rx-tl-meta {{ font-size: .74rem; color: {SLATE}; }}
.rx-tl-why {{ color: {MUTED}; font-size: .86rem; line-height: 1.5; margin: 2px 0; }}
.rx-tl-out {{ color: {INK}; font-size: .88rem; line-height: 1.5; background: {WASH}; border: 1px solid {LINE};
              border-radius: 3px; padding: 7px 11px; margin-top: 4px; }}

.rx-pipe {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; margin: 6px 0 12px; }}
@media (max-width: 980px) {{ .rx-pipe {{ grid-template-columns: repeat(2, 1fr); }} }}
.rx-pipe-step {{ position: relative; background: {SURFACE}; border: 1px solid {LINE}; border-radius: 4px;
                 padding: 14px 14px 12px; min-height: 100%; }}
.rx-pipe-step.rx-pipe-on {{ border-color: {TEAL}; box-shadow: inset 3px 0 0 {TEAL}; }}
.rx-pipe-icon {{ width: 36px; height: 36px; border-radius: 4px; display: flex; align-items: center;
                 justify-content: center; font-size: 18px; background: {WASH}; color: {TEAL};
                 margin-bottom: 10px; }}
.rx-pipe-num {{ font-size: .7rem; font-weight: 700; letter-spacing: .1em; color: {SLATE}; }}
.rx-pipe-title {{ font-family: 'Newsreader', Georgia, serif; font-weight: 600; font-size: 1.05rem;
                  color: {INK}; margin: 2px 0 4px; }}
.rx-pipe-text {{ font-size: .8rem; color: {MUTED}; line-height: 1.4; }}
.rx-pipe-src {{ font-size: .72rem; color: {TEAL}; margin-top: 8px; font-weight: 600; }}
.rx-pipe-badge {{ display: inline-block; margin-top: 8px; font-size: .65rem; font-weight: 700;
                  letter-spacing: .06em; text-transform: uppercase; color: {NAVY};
                  background: {WASH}; border: 1px solid {LINE}; border-radius: 3px; padding: 2px 6px; }}
.rx-pipe-detail {{ background: {SURFACE}; border: 1px solid {LINE}; border-left: 3px solid {TEAL};
                   border-radius: 4px; padding: 14px 16px; margin: 0 0 22px; }}
.rx-pipe-detail strong {{ color: {INK}; }}

/* Method / markdown tables: never blow out the layout */
[data-testid="stMarkdownContainer"] table {{
  width: 100% !important; max-width: 100% !important;
  table-layout: fixed !important; border-collapse: collapse;
}}
[data-testid="stMarkdownContainer"] th,
[data-testid="stMarkdownContainer"] td {{
  white-space: normal !important; overflow-wrap: anywhere; word-break: break-word;
  vertical-align: top; font-size: .84rem; line-height: 1.4;
}}
[data-testid="stVerticalBlockBorderWrapper"] {{
  max-width: 100%; overflow-x: auto;
}}
</style>
"""


def esc(value):
    return html.escape(str(value if value is not None else ""))


def icon(name):
    return f'<svg class="rx-icon" viewBox="0 0 24 24" aria-hidden="true">{ICONS[name]}</svg>'


def _html(markup):
    """Render HTML. Lines are joined so Markdown never mistakes indentation for a code block."""
    st.markdown(" ".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)


def apply_theme():
    st.markdown(CSS, unsafe_allow_html=True)


# --- graphics ----------------------------------------------------------------------------
def helix(width=380, height=150, turns=2.2, strand_a=TEAL_LIGHT, strand_b="#93c5fd", rung="#ffffff"):
    """A DNA double helix drawn from two sine waves; rungs and beads fade with depth."""
    mid, amp, n = height / 2, height * 0.36, 120
    points_a, points_b, parts = [], [], []
    for i in range(n + 1):
        x = 8 + (width - 16) * i / n
        phase = 2 * math.pi * turns * i / n
        points_a.append(f"{x:.1f},{mid + amp * math.sin(phase):.1f}")
        points_b.append(f"{x:.1f},{mid - amp * math.sin(phase):.1f}")
    for i in range(0, n + 1, 5):
        x = 8 + (width - 16) * i / n
        phase = 2 * math.pi * turns * i / n
        ya, yb, front = mid + amp * math.sin(phase), mid - amp * math.sin(phase), math.cos(phase) > 0
        parts.append(f'<line x1="{x:.1f}" y1="{ya:.1f}" x2="{x:.1f}" y2="{yb:.1f}" stroke="{rung}" '
                     f'stroke-opacity="{0.10 + 0.22 * abs(math.cos(phase)):.2f}" stroke-width="2"/>')
        parts.append(f'<circle cx="{x:.1f}" cy="{ya:.1f}" r="{3.8 if front else 2.2}" fill="{strand_a}" '
                     f'fill-opacity="{1 if front else 0.55}"/>')
        parts.append(f'<circle cx="{x:.1f}" cy="{yb:.1f}" r="{2.2 if front else 3.8}" fill="{strand_b}" '
                     f'fill-opacity="{0.55 if front else 1}"/>')
    return (f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" aria-hidden="true">'
            f'<polyline points="{" ".join(points_b)}" fill="none" stroke="{strand_b}" stroke-opacity=".55" '
            f'stroke-width="2.4"/>{"".join(parts)}'
            f'<polyline points="{" ".join(points_a)}" fill="none" stroke="{strand_a}" stroke-width="2.6"/></svg>')


LOGO = ('<svg width="32" height="32" viewBox="0 0 40 40" aria-hidden="true">'
        '<rect width="40" height="40" rx="3" fill="#1a5f6a"/>'
        '<path d="M13 8c0 7 14 7 14 12s-14 5-14 12" stroke="#d7e8eb" stroke-width="2.2" fill="none" '
        'stroke-linecap="round"/>'
        '<path d="M27 8c0 7-14 7-14 12s14 5 14 12" stroke="#ffffff" stroke-width="2.2" fill="none" '
        'stroke-linecap="round"/></svg>')


def sidebar_brand():
    _html(f'<div style="display:flex;align-items:center;gap:11px;margin:0 0 20px">{LOGO}'
          '<div><div style="font-family:\'Newsreader\',Georgia,serif;font-weight:600;font-size:1.35rem;'
          f'color:{INK};line-height:1">RareDx</div>'
          f'<div style="font-size:.66rem;color:{MUTED};letter-spacing:.12em;margin-top:4px">'
          'RARE DISEASE AGENT</div></div></div>')


def sidebar_sources(sources):
    rows = "".join(f'<div style="display:flex;justify-content:space-between;gap:8px;padding:6px 0;'
                   f'border-bottom:1px solid {LINE};font-size:.8rem">'
                   f'<span style="color:{INK}">{esc(name)}</span>'
                   f'<span style="color:{MUTED}">{esc(role)}</span></div>' for name, role in sources)
    _html(f'<div class="rx-label" style="margin-top:6px">Data sources</div>{rows}')


def hero(eyebrow, title, subtitle, chips=None):
    """Brand-first first viewport: product name is the hero signal."""
    _html(f'<div class="rx-hero"><div class="rx-eyebrow">{esc(eyebrow)}</div>'
          f'<div class="rx-brand">RareDx</div>'
          f'<div class="rx-hero-sub">{esc(subtitle)}</div></div>')


def composer_banner(hint, formats_line):
    """Editorial chat tray intro above the Streamlit inputs."""
    _html(f'<div class="rx-composer"><p class="rx-composer-hint">{esc(hint)}</p>'
          f'<p class="rx-composer-formats">{esc(formats_line)}</p></div>')


def page_header(eyebrow, title, subtitle):
    art = helix(220, 64, 1.6, TEAL, "#93c5fd", rung=SLATE)
    _html(f'<div class="rx-pagehead"><div><div class="rx-eyebrow">{esc(eyebrow)}</div>'
          f'<div class="rx-pagehead-title">{esc(title)}</div><p>{esc(subtitle)}</p></div>'
          f'<div class="rx-hero-art">{art}</div></div>')


def label(text, icon_name=None):
    _html(f'<div class="rx-label">{icon(icon_name) if icon_name else ""}{esc(text)}</div>')


def card(title, body, icon_name=None):
    head = f'<div class="rx-label">{icon(icon_name) if icon_name else ""}{esc(title)}</div>' if title else ""
    _html(f'<div class="rx-card">{head}{esc(body)}</div>')


def pills(items):
    """items: [(text, colour), ...] with colour in teal / violet / coral / amber / slate."""
    _html("".join(f'<span class="rx-pill rx-pill-{c}">{esc(t)}</span>' for t, c in items))


def stats(items):
    """items: [(icon, value, label), ...]"""
    tiles = "".join(f'<div class="rx-stat"><div class="rx-stat-icon">{icon(i)}</div><div>'
                    f'<div class="rx-stat-value">{esc(v)}</div><div class="rx-stat-label">{esc(t)}</div>'
                    f'</div></div>' for i, v, t in items)
    _html(f'<div class="rx-stats">{tiles}</div>')


def verdict(gene, fit, variant_ids, side_lines):
    fit_colour = {"strong": "teal", "partial": "amber", "weak": "coral"}.get(fit, "slate")
    chips = "".join(f'<span class="rx-pill rx-pill-slate rx-mono">{esc(v)}</span>' for v in variant_ids)
    side = "<br>".join(esc(line) for line in side_lines)
    _html(f'<div class="rx-verdict"><div><div class="rx-label">{icon("target")}Most likely candidate</div>'
          f'<div class="rx-verdict-gene">{esc(gene)}</div>'
          f'<span class="rx-pill rx-pill-{fit_colour}">Phenotype fit: {esc(fit or "unknown")}</span>'
          f'{chips}</div><div class="rx-verdict-side">{side}</div></div>')


def verdict_failed(text):
    _html(f'<div class="rx-verdict rx-verdict-failed"><div><div class="rx-label">{icon("alert")}No conclusion'
          f'</div><div style="color:{INK}">{esc(text)}</div></div></div>')


def funnel(stages):
    """stages: [(label, count), ...], widest first. Bar width follows log(count)."""
    top = max((c for _, c in stages), default=1) or 1
    colours = ["#0b1f3a", "#12406a", "#0f766e", "#14a394", "#5eead4"]
    rows = []
    for i, (text, count) in enumerate(stages):
        width = 14 + 86 * math.log1p(count) / math.log1p(top)
        colour = colours[min(i, len(colours) - 1)]
        ink = NAVY if colour == colours[-1] else "#ffffff"
        rows.append(f'<div class="rx-fun-row"><div class="rx-fun-label">{esc(text)}</div><div>'
                    f'<div class="rx-fun-bar" style="width:{width:.0f}%;background:{colour};color:{ink}">'
                    f'{esc(count)}</div></div></div>')
    _html(f'<div class="rx-funnel">{"".join(rows)}</div>')


def step(event, last=False):
    """One agent step as a timeline entry (used live and in the Agent steps tab)."""
    name, icon_name, colour = TOOLS.get(event["tool"], (event["tool"], "chip", SLATE))
    args = ", ".join(f"{k}={v}" for k, v in (event.get("args") or {}).items())
    args = f"({args[:100]}{'...' if len(args) > 100 else ''})" if args else "()"
    meta = []
    if event.get("seconds") is not None:
        meta.append(f"{event['seconds']} s")
    if event.get("llm_cached"):
        meta.append("cached")
    _html(f'<div class="rx-tl{" rx-tl-last" if last else ""}">'
          f'<div class="rx-tl-dot" style="background:{colour}1a;color:{colour}">{icon(icon_name)}</div>'
          f'<div class="rx-tl-head"><span class="rx-tl-step">STEP {esc(event["step"])}</span>'
          f'<span class="rx-pill" style="background:{colour}14;color:{colour};border-color:{colour}33">'
          f'{esc(name)}</span><span class="rx-tl-tool">{esc(event["tool"])}{esc(args)}</span>'
          f'<span class="rx-tl-meta">{esc(" · ".join(meta))}</span></div>'
          f'<div class="rx-tl-why">{esc(event.get("reason"))}</div>'
          f'<div class="rx-tl-out">{esc(event.get("summary"))}</div></div>')


def category_scale(points=None):
    """The point scale (Tavtigian 2020) as a coloured band, with an optional marker."""
    lo, hi, w = -12, 16, 640

    def x(p):
        return 20 + (w - 40) * (min(max(p, lo), hi) - lo) / (hi - lo)

    bands = [(lo, -6.5, "#be123c", "Benign"), (-6.5, -0.5, "#fda4af", "Likely benign"),
             (-0.5, 5.5, "#cbd5e1", "Uncertain"), (5.5, 9.5, "#5eead4", "Likely pathogenic"),
             (9.5, hi, "#0f766e", "Pathogenic")]
    parts = []
    for a, b, colour, name in bands:
        parts.append(f'<rect x="{x(a):.1f}" y="30" width="{x(b) - x(a):.1f}" height="14" fill="{colour}"/>')
        parts.append(f'<text x="{(x(a) + x(b)) / 2:.1f}" y="62" text-anchor="middle" font-size="11" '
                     f'fill="{MUTED}">{name}</text>')
    for tick in (-7, 0, 6, 10):
        parts.append(f'<text x="{x(tick - 0.5):.1f}" y="24" text-anchor="middle" font-size="10" '
                     f'fill="{SLATE}">{tick:+d}</text>')
    if points is not None:
        px = x(points)
        parts.append(f'<path d="M{px - 7:.1f} 12 L{px + 7:.1f} 12 L{px:.1f} 27 z" fill="{INK}"/>'
                     f'<text x="{px:.1f}" y="9" text-anchor="middle" font-size="11" font-weight="700" '
                     f'fill="{INK}">{points:+d}</text>')
    _html(f'<svg viewBox="0 0 {w} 70" width="100%" style="max-width:{w}px" role="img" '
          f'aria-label="Point scale">{"".join(parts)}</svg>')


PIPELINE = [
    ("user", "Phenotype", "Clinical text becomes verified HPO terms", "Monarch",
     "Free-text features are mapped to HPO IDs and checked against Monarch. Invented IDs are rejected."),
    ("filter", "Triage", "Every variant annotated, filtered and scored", "VEP · gnomAD · ClinVar",
     "Deterministic (no LLM): VEP annotation, frequency, ClinVar, ACMG-inspired points, optional trio/CNV."),
    ("target", "Match", "Each gene's diseases compared with the patient", "Monarch · HPO · PanelApp",
     "Gene–disease phenotypes are scored against the patient; PanelApp can add a soft prior."),
    ("chip", "Investigate", "The agent decides which tools to call next", "Grok",
     "Grok picks which candidates to dig into (literature, therapy, extra evidence) and records why. "
     "This is one step in the middle of the pipeline — not the end."),
    ("check", "Report", "Grounded conclusion with downloadable evidence", "PubMed · Open Targets · checks",
     "finish_report is validated: variant IDs, HPO IDs, PMIDs and drug names must come from tools."),
]


def pipeline():
    """Five equal steps; click one to read detail. Step 4 is the agent — not a dead end."""
    if "pipe_step" not in st.session_state:
        st.session_state["pipe_step"] = 1

    def _select(step):
        # on_click runs before the next script body, so primary styling updates on first click
        st.session_state["pipe_step"] = step

    cols = st.columns(5, gap="small")
    for i, (_icon_name, title, _text, _source, _detail) in enumerate(PIPELINE, 1):
        with cols[i - 1]:
            st.button(
                f"{i}. {title}",
                key=f"pipe_btn_{i}",
                width="stretch",
                type="primary" if st.session_state["pipe_step"] == i else "secondary",
                on_click=_select,
                args=(i,),
            )
    selected = st.session_state["pipe_step"]
    cards = []
    for i, (icon_name, title, text, source, _detail) in enumerate(PIPELINE, 1):
        on = " rx-pipe-on" if i == selected else ""
        badge = '<div class="rx-pipe-badge">Agent (Grok)</div>' if title == "Investigate" else ""
        cards.append(
            f'<div class="rx-pipe-step{on}"><div class="rx-pipe-icon">{icon(icon_name)}</div>'
            f'<div class="rx-pipe-num">STEP {i} of 5</div><div class="rx-pipe-title">{esc(title)}</div>'
            f'<div class="rx-pipe-text">{esc(text)}</div>'
            f'<div class="rx-pipe-src">{esc(source)}</div>{badge}</div>')
    _html(f'<div class="rx-pipe">{"".join(cards)}</div>')
    icon_name, title, _text, source, detail = PIPELINE[selected - 1]
    _html(f'<div class="rx-pipe-detail"><div class="rx-label">{icon(icon_name)}'
          f'Step {selected} of 5 — {esc(title)}</div>'
          f'<p style="margin:0 0 6px;color:{INK};line-height:1.5">{esc(detail)}</p>'
          f'<div class="rx-pipe-src">{esc(source)}</div></div>')
    st.caption("Click a step above to inspect it. The flow is Phenotype → Triage → Match → Investigate → Report.")


# --- charts ------------------------------------------------------------------------------
def _show(chart):
    chart = chart.configure(background="transparent", font="Source Sans 3").configure_view(stroke=None).configure_axis(
        labelColor=MUTED, titleColor=MUTED, labelFontSize=11.5, titleFontSize=11.5, titleFontWeight=500,
        domainColor=LINE, tickColor=LINE, gridColor="#eef2f7").configure_legend(
        orient="bottom", title=None, labelColor=INK, labelFontSize=11.5, symbolType="square")
    st.altair_chart(chart, width="stretch", theme=None)


SCORE_PARTS = {"two_hits": "Two hits", "two_hits_unphased": "Two hits (unphased)",
               "PP4_heuristic": "Phenotype (heuristic)",
               "inheritance_heuristic": "Inheritance (heuristic)", "panel_prior": "PanelApp",
               "phenotype_match": "Phenotype (heuristic)",  # legacy runs
               "inheritance_mismatch": "Inheritance (heuristic)"}


def score_composition(genes, limit=8):
    """Stacked bars: what each candidate gene's score is made of."""
    rows, totals = [], []
    for g in genes[:limit]:
        parts = [("Best variant", g["variants"][0]["points"])]
        parts += [(SCORE_PARTS.get(e["code"], e["code"]), e["points"]) for e in g["gene_evidence"]]
        rows += [{"gene": g["gene"], "part": p, "points": v} for p, v in parts if v]
        totals.append({"gene": g["gene"], "score": g["score"],
                       "end": max(sum(v for _, v in parts if v > 0), 0)})
    if not rows:
        return
    order = [t["gene"] for t in totals]
    y = alt.Y("gene:N", sort=order, title=None, axis=alt.Axis(labelFontWeight=600, labelColor=INK))
    part_order = ["Best variant", "Two hits", "Two hits (unphased)", "Phenotype (heuristic)",
                  "Inheritance (heuristic)", "PanelApp"]
    part_colors = [TEAL, TEAL_LIGHT, AMBER, VIOLET, CORAL, BLUE]
    bars = alt.Chart(pd.DataFrame(rows)).mark_bar(height=18, cornerRadius=3).encode(
        x=alt.X("sum(points):Q", title="Points", axis=alt.Axis(format="d", tickMinStep=1)), y=y,
        color=alt.Color("part:N", scale=alt.Scale(domain=part_order, range=part_colors),
                        legend=alt.Legend(title=None)),
        order=alt.Order("part:N"), tooltip=["gene", "part", "points"])
    labels = alt.Chart(pd.DataFrame(totals)).mark_text(align="left", dx=7, fontWeight=700, color=INK,
                                                       fontSize=12).encode(x="end:Q", y=y, text="score:Q")
    _show((bars + labels).properties(height=34 * len(order) + 10))


def evidence_bars(variant):
    """Diverging bars: evidence for pathogenicity to the right, against to the left."""
    rows = [{"code": e["code"], "points": e["points"], "reason": e["reason"][:160],
             "side": "For pathogenicity" if e["points"] > 0 else "Against"}
            for e in variant["evidence"] if e["points"]]
    if not rows:
        st.caption("No scored evidence for this variant.")
        return
    chart = alt.Chart(pd.DataFrame(rows)).mark_bar(height=16, cornerRadius=3).encode(
        x=alt.X("points:Q", title="Points", axis=alt.Axis(format="d", tickMinStep=1)),
        y=alt.Y("code:N", sort=None, title=None, axis=alt.Axis(labelColor=INK)),
        color=alt.Color("side:N", scale=alt.Scale(domain=["For pathogenicity", "Against"], range=[TEAL, CORAL])),
        tooltip=["code", "points", "reason"])
    rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=SLATE).encode(x="x:Q")
    _show((chart + rule).properties(height=30 * len(rows) + 10))


def drug_stages(therapy, chosen, limit=14):
    """Highest clinical stage of each Open Targets drug, coloured by how it relates to the gene.
    Returns False when there is nothing to draw."""
    best = {}
    for gene, result in therapy.items():
        sources = [("Acts on the gene", d) for d in result["target"].get("drugs", [])]
        sources += [("Disease-level", d) for dis in result.get("diseases", []) for d in dis.get("drugs", [])]
        for kind, d in sources:
            stage, stage_name = STAGES.get(d.get("stage"), (0.5, "Unknown"))
            if d.get("direction_caution"):
                kind = "Caution: may act in the wrong direction"
            name = (d.get("drug") or "?").upper()
            if name not in best or stage > best[name]["stage"]:
                best[name] = {"drug": name.title(), "stage": stage, "stage_name": stage_name, "kind": kind,
                              "mechanism": d.get("mechanism") or "", "gene": gene,
                              "agent": "named by the agent" if name in chosen else "not named"}
    if not best:
        return False
    rows = sorted(best.values(), key=lambda r: (-r["stage"], r["drug"]))[:limit]
    chart = alt.Chart(pd.DataFrame(rows)).mark_bar(height=15, cornerRadius=3).encode(
        x=alt.X("stage:Q", title="Highest clinical stage", scale=alt.Scale(domain=[0, 4]),
                axis=alt.Axis(values=[1, 2, 3, 4], labelExpr="['', 'Phase 1', 'Phase 2', 'Phase 3', "
                                                             "'Approved'][datum.value]")),
        y=alt.Y("drug:N", sort=None, title=None, axis=alt.Axis(labelColor=INK)),
        color=alt.Color("kind:N", scale=alt.Scale(
            domain=["Disease-level", "Acts on the gene", "Caution: may act in the wrong direction"],
            range=[TEAL, BLUE, CORAL])),
        opacity=alt.Opacity("agent:N", scale=alt.Scale(domain=["named by the agent", "not named"],
                                                       range=[1, 0.4]), legend=None),
        tooltip=["drug", "stage_name", "kind", "mechanism", "agent"])
    _show(chart.properties(height=26 * len(rows) + 10))
    return True


def rank_shift(rows):
    """Dumbbell chart: rank of the true gene from variant scoring alone, then with phenotype."""
    frame = pd.DataFrame(rows)
    worst = max(4, int(frame[["without", "with"]].max().max()) + 1)
    x = alt.X("without:Q", title="Rank of the true gene (1 is best)",
              scale=alt.Scale(domain=[worst + 0.5, 0.5]),
              axis=alt.Axis(values=list(range(1, worst + 1)), format="d"))
    y = alt.Y("case:N", sort=None, title=None, axis=alt.Axis(labelColor=INK, labelFontWeight=600))
    base = alt.Chart(frame)
    line = base.mark_rule(color=LINE, strokeWidth=4).encode(x=x, x2="with:Q", y=y)
    before = base.mark_circle(size=170, color=SLATE, opacity=1).encode(
        x="without:Q", y=y, tooltip=[alt.Tooltip("without:Q", title="Variant scoring only")])
    after = base.mark_circle(size=190, color=TEAL, opacity=1).encode(
        x="with:Q", y=y, tooltip=[alt.Tooltip("with:Q", title="With phenotype and inheritance")])
    _show((line + before + after).properties(height=52 * len(frame) + 10))
    pills([("Variant scoring only", "slate"), ("With phenotype and inheritance", "teal")])
