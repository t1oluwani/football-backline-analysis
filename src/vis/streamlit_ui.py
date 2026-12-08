"""Stylings for the Streamlit frontend: color tokens, global CSS, HTML components."""
import html as _html

import streamlit as st

# ---------------------------------------------------------------- tokens
PALETTE = {
    "bg":          "#0B0F0D",
    "bg2":         "#111915",
    "card":        "#17211B",
    "elevated":    "#1D2921",
    "green":       "#22C55E",
    "green_dark":  "#16A34A",
    "pitch":       "#183D2A",
    "text":        "#F5F7F5",
    "text2":       "#A1ADA4",
    "muted":       "#6F7C73",
    "border":      "#29372E",
    "white":       "#FFFFFF",
    "red":         "#EF4444",
    "amber":       "#F59E0B",
    "blue":        "#3B82F6",
}

VERDICT_COLORS = {       # banner accent per label
    "BREAKDOWN":    PALETTE["red"],
    "BREAKTHROUGH": PALETTE["green"],
    "INCONCLUSIVE": PALETTE["amber"],
}

FONT_STACK = ("'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, "
              "'Helvetica Neue', Arial, sans-serif")

CHART_COLORS = [PALETTE["green"], PALETTE["amber"], "#60A5FA"]   # series colors for st.line_chart

FAULT_STATUS = {         # glossary status -> (badge text, accent)
    "fault":   ("Occurred",      PALETTE["red"]),
    "clear":   ("Not triggered", PALETTE["green"]),
    "unknown": ("Not assessed",  PALETTE["amber"]),
}

_CSS = f"""
<style>
:root {{
  --bg: {PALETTE['bg']};
  --bg2: {PALETTE['bg2']};
  --card: {PALETTE['card']};
  --elevated: {PALETTE['elevated']};
  --green: {PALETTE['green']};
  --green-dark: {PALETTE['green_dark']};
  --text: {PALETTE['text']};
  --text2: {PALETTE['text2']};
  --muted: {PALETTE['muted']};
  --border: {PALETTE['border']};
  --radius: 12px;
  --radius-sm: 8px;
  --shadow: 0 4px 18px rgba(0, 0, 0, 0.35);
}}

/* ---------- base ---------- */
html, body, [data-testid="stAppViewContainer"] {{
  font-family: {FONT_STACK};
  background: var(--bg);
  color: var(--text);
}}
[data-testid="stHeader"] {{
  background: transparent;
}}
.block-container {{
  padding-top: 1.6rem;
  padding-bottom: 3rem;
  max-width: 1280px;
}}
h1, h2, h3 {{
  font-weight: 700;
  letter-spacing: -0.02em;
}}
hr {{
  border-color: var(--border);
}}
[data-testid="stCaptionContainer"], .stCaption, small {{
  color: var(--text2) !important;
}}
a {{ color: var(--green); }}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {{
  background: var(--bg2);
  border-right: 1px solid var(--border);
}}
[data-testid="stSidebar"] .block-container {{
  padding-top: 1rem;
}}
[data-testid="stSidebar"] hr {{
  margin: 0.8rem 0;
}}

/* ---------- buttons ---------- */
.stButton > button, [data-testid="stDownloadButton"] > button {{
  border-radius: var(--radius-sm);
  border: 1px solid var(--border);
  background: var(--elevated);
  color: var(--text);
  font-weight: 600;
  transition: border-color 120ms ease, background 120ms ease, transform 80ms ease;
}}
.stButton > button:hover:enabled {{
  border-color: var(--green);
  color: var(--green);
  background: var(--card);
}}
.stButton > button:active:enabled {{
  transform: translateY(1px);
}}
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"] {{
  background: linear-gradient(180deg, var(--green) 0%, var(--green-dark) 100%);
  border: 1px solid var(--green-dark);
  color: #06130B;
}}
.stButton > button[kind="primary"]:hover:enabled {{
  filter: brightness(1.08);
  color: #06130B;
}}
.stButton > button:disabled {{
  background: var(--bg2);
  color: var(--muted);
  border-color: var(--border);
}}

/* ---------- tabs ---------- */
.stTabs [data-baseweb="tab-list"] {{
  gap: 4px;
  border-bottom: 1px solid var(--border);
}}
.stTabs [data-baseweb="tab"] {{
  border-radius: var(--radius-sm) var(--radius-sm) 0 0;
  padding: 0.55rem 1rem;
  color: var(--text2);
  font-weight: 600;
  transition: color 120ms ease, background 120ms ease;
}}
.stTabs [data-baseweb="tab"]:hover {{
  color: var(--text);
  background: var(--card);
}}
.stTabs [aria-selected="true"] {{
  color: var(--green) !important;
}}
.stTabs [data-baseweb="tab-highlight"] {{
  background-color: var(--green);
  height: 3px;
  border-radius: 2px;
}}
.stTabs [data-baseweb="tab-border"] {{
  background-color: var(--border);
}}

/* ---------- metric cards ---------- */
[data-testid="stMetric"] {{
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 0.75rem 0.9rem;
  transition: border-color 120ms ease;
}}
[data-testid="stMetric"]:hover {{
  border-color: var(--green-dark);
}}
[data-testid="stMetricLabel"] {{
  color: var(--text2);
  font-size: 0.78rem;
  letter-spacing: 0.02em;
}}
[data-testid="stMetricValue"] {{
  color: var(--text);
  font-weight: 700;
}}

/* ---------- expanders / status / popovers / tooltips ---------- */
[data-testid="stExpander"] {{
  background: var(--card);
  border: 1px solid var(--border) !important;
  border-radius: var(--radius) !important;
  overflow: hidden;
}}
[data-testid="stExpander"] summary {{
  font-weight: 600;
}}
[data-testid="stExpander"] summary:hover {{
  color: var(--green);
}}
[data-testid="stStatusWidget"], div[data-testid="stStatus"] {{
  background: var(--card);
  border-radius: var(--radius);
}}
div[data-baseweb="popover"] > div, div[data-baseweb="tooltip"] {{
  background: var(--elevated) !important;
  border: 1px solid var(--border) !important;
  border-radius: var(--radius-sm) !important;
  box-shadow: var(--shadow) !important;
  color: var(--text);
}}

/* ---------- file uploader ---------- */
[data-testid="stFileUploaderDropzone"] {{
  background: var(--card);
  border: 1px dashed var(--border);
  border-radius: var(--radius);
  transition: border-color 120ms ease;
}}
[data-testid="stFileUploaderDropzone"]:hover {{
  border-color: var(--green);
}}
[data-testid="stFileUploaderDropzone"] button {{
  border-radius: var(--radius-sm);
  border: 1px solid var(--border);
  background: var(--elevated);
  color: var(--text);
}}

/* ---------- alerts ---------- */
[data-testid="stAlert"] {{
  border-radius: var(--radius);
  border: 1px solid var(--border);
}}

/* ---------- tables / json / code ---------- */
[data-testid="stTable"] table {{
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  overflow: hidden;
}}
[data-testid="stTable"] th {{
  background: var(--elevated);
  color: var(--text2);
  font-weight: 600;
  text-transform: uppercase;
  font-size: 0.72rem;
  letter-spacing: 0.05em;
}}
[data-testid="stTable"] td {{
  color: var(--text);
  border-color: var(--border) !important;
}}
.stJson, [data-testid="stJson"] {{
  background: var(--bg2);
  border-radius: var(--radius-sm);
}}

/* ---------- video (annotated footage + tactical board) ---------- */
[data-testid="stVideo"], video {{
  border-radius: 22px;
  border: 2px solid {PALETTE['green']};
  outline: 1px solid rgba(34, 197, 94, 0.45);
  outline-offset: 4px;
  overflow: hidden;
  background: #000;
}}

/* ---------- scrollbars ---------- */
::-webkit-scrollbar {{ width: 10px; height: 10px; }}
::-webkit-scrollbar-track {{ background: var(--bg); }}
::-webkit-scrollbar-thumb {{
  background: var(--elevated);
  border-radius: 6px;
  border: 2px solid var(--bg);
}}
::-webkit-scrollbar-thumb:hover {{ background: var(--border); }}

/* ---------- custom components ---------- */
.fb-brand {{
  display: flex; align-items: center; gap: 10px;
  padding: 2px 0 10px 0;
}}
.fb-brand .crest {{
  width: 38px; height: 38px; border-radius: 10px;
  background: linear-gradient(145deg, var(--green) 0%, var(--green-dark) 90%);
  display: flex; align-items: center; justify-content: center;
  font-size: 20px; box-shadow: var(--shadow);
}}
.fb-brand .name {{
  font-weight: 800; font-size: 1.02rem; letter-spacing: -0.01em; line-height: 1.15;
}}
.fb-brand .sub {{
  color: var(--text2); font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08em;
}}

.fb-banner {{
  background: linear-gradient(180deg, var(--card) 0%, var(--bg2) 100%);
  border: 1px solid var(--border);
  border-left: 5px solid var(--accent, var(--green));
  border-radius: var(--radius);
  padding: 1.1rem 1.4rem;
  margin: 0.4rem 0 1.1rem 0;
  box-shadow: var(--shadow);
}}
.fb-banner .label {{
  font-size: 1.9rem; font-weight: 800; letter-spacing: 0.04em;
  color: var(--accent, var(--green));
  display: flex; align-items: center; gap: 12px;
}}
.fb-banner .dot {{
  width: 14px; height: 14px; border-radius: 50%;
  background: var(--accent, var(--green));
  box-shadow: 0 0 12px var(--accent, var(--green));
}}
.fb-banner .meaning {{ color: var(--text); font-weight: 600; margin-top: 0.35rem; }}
.fb-banner .reason {{ color: var(--text2); margin-top: 0.3rem; line-height: 1.5; }}
.fb-banner .chips {{ margin-top: 0.75rem; display: flex; gap: 8px; flex-wrap: wrap; }}

.fb-chip {{
  display: inline-flex; align-items: center; gap: 6px;
  background: var(--elevated);
  border: 1px solid var(--border);
  color: var(--text2);
  border-radius: 999px;
  padding: 3px 12px;
  font-size: 0.74rem; font-weight: 600; letter-spacing: 0.02em;
}}
.fb-chip b {{ color: var(--text); }}

.fb-card {{
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 1rem 1.2rem;
  margin-bottom: 0.8rem;
  transition: border-color 120ms ease;
}}
.fb-card:hover {{ border-color: var(--green-dark); }}
.fb-card h4 {{
  margin: 0 0 0.5rem 0; font-size: 0.78rem; font-weight: 700;
  color: var(--text2); text-transform: uppercase; letter-spacing: 0.07em;
}}
.fb-card ul {{ margin: 0; padding-left: 1.1rem; color: var(--text); line-height: 1.65; }}

.fb-hero {{
  background:
    radial-gradient(1200px 400px at 15% -10%, rgba(34, 197, 94, 0.10) 0%, transparent 60%),
    linear-gradient(180deg, var(--card) 0%, var(--bg2) 100%);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 2rem 2.2rem;
  margin-bottom: 1.2rem;
  box-shadow: var(--shadow);
}}
.fb-hero h1 {{ margin: 0 0 0.5rem 0; font-size: 1.9rem; }}
.fb-hero .accent {{ color: var(--green); }}
.fb-hero p {{ color: var(--text2); line-height: 1.6; max-width: 62rem; margin: 0; }}

.fb-steps {{ display: flex; gap: 10px; flex-wrap: wrap; margin-top: 1.1rem; }}
.fb-steps .step {{
  background: var(--elevated); border: 1px solid var(--border);
  border-radius: var(--radius-sm); padding: 0.55rem 0.9rem;
  font-size: 0.8rem; color: var(--text2); font-weight: 600;
}}
.fb-steps .step b {{ color: var(--green); margin-right: 6px; }}

/* ---------- fault glossary ---------- */
.fb-glossary {{ display: grid; gap: 10px; margin-bottom: 0.8rem; }}
.fb-fault {{
  background: var(--card);
  border: 1px solid var(--border);
  border-left: 4px solid var(--accent, var(--muted));
  border-radius: var(--radius);
  padding: 0.8rem 1.1rem;
}}
.fb-fault .head {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; }}
.fb-fault .name {{ font-weight: 700; }}
.fb-fault .def {{ color: var(--text2); margin-top: 0.3rem; line-height: 1.5; font-size: 0.9rem; }}
.fb-fault .evidence {{ color: var(--text); margin-top: 0.4rem; font-size: 0.85rem; font-weight: 600; }}
.fb-badge {{
  color: var(--accent, var(--muted));
  border: 1px solid var(--accent, var(--muted));
  border-radius: 999px;
  padding: 2px 10px;
  font-size: 0.7rem; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase;
  white-space: nowrap;
}}
</style>
"""


# ---------------------------------------------------------------- API
def inject_css():
    """Apply the design system's global CSS. Call once per page, right after set_page_config."""
    st.markdown(_CSS, unsafe_allow_html=True)


def _esc(s):
    return _html.escape(str(s))


def chip(label, value=None):
    """One pill chip. chip("coverage", "92%") -> 'coverage **92%**'."""
    inner = f"{_esc(label)} <b>{_esc(value)}</b>" if value is not None else _esc(label)
    return f'<span class="fb-chip">{inner}</span>'


def verdict_banner(label, meaning, reason, chips=()):
    """The conclusion banner: big verdict, what it means, why, and metadata chips."""
    accent = VERDICT_COLORS.get(label, PALETTE["green"])
    chips_html = "".join(chips)
    return f"""
<div class="fb-banner" style="--accent: {accent};">
  <div class="label"><span class="dot"></span>{_esc(label)}</div>
  <div class="meaning">{_esc(meaning)}</div>
  <div class="reason">{_esc(reason)}</div>
  <div class="chips">{chips_html}</div>
</div>"""


def card(title, body_html):
    """A titled panel. body_html is trusted HTML built by the caller (escape data first)."""
    return f'<div class="fb-card"><h4>{_esc(title)}</h4>{body_html}</div>'


def summary_card(lines):
    """The summary as a card with a clean list."""
    items = "".join(f"<li>{_esc(l)}</li>" for l in lines)
    return card("Key observations", f"<ul>{items}</ul>")

def fault_glossary(items):
    """One card per fault: what it means, and whether it happened in this clip.

    items: [{"title", "definition", "status": "fault" | "clear" | "unknown", "evidence"}]
    """
    cards = []
    for it in items:
        badge, accent = FAULT_STATUS[it["status"]]
        cards.append(
            f'<div class="fb-fault" style="--accent: {accent};">'
            f'<div class="head"><span class="name">{_esc(it["title"])}</span>'
            f'<span class="fb-badge">{badge}</span></div>'
            f'<div class="def">{_esc(it["definition"])}</div>'
            f'<div class="evidence">{_esc(it["evidence"])}</div></div>')
    return f'<div class="fb-glossary">{"".join(cards)}</div>'


def brand_block():
    """Sidebar brand header."""
    return """
<div class="fb-brand">
  <div class="crest">⚽</div>
  <div>
    <div class="name">Backline</div>
    <div class="sub">Defensive Analysis</div>
  </div>
</div>"""


def hero():
    """Landing hero for the empty state."""
    return """
<div class="fb-hero">
  <h1>Diagnosing goals: <span class="accent">Breakdown</span> vs <span class="accent">Breakthrough</span></h1>
  <p>Upload a short tactical-cam clip of the build-up to a goal. The system recovers every player's
  position on the pitch, overlays defensive radii and inter-defender lines on the footage, and rules
  on whether the defense lost its structure, formational and positional faults only, measured in
  meters, with the evidence shown for every call.</p>
  <div class="fb-steps">
    <div class="step"><b>01</b> Upload clip</div>
    <div class="step"><b>02</b> Annotated video</div>
    <div class="step"><b>03</b> Tactical board</div>
    <div class="step"><b>04</b> Verdict &amp; evidence</div>
    <div class="step"><b>05</b> Coach narration</div>
  </div>
</div>"""
