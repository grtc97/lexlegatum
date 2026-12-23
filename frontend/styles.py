"""Colours and CSS for the Streamlit app (navy, brass, white)."""
import streamlit as st

_CSS = """
<style>
:root { --navy: #1B365D; --brass: #C29B3A; --text: #1F2937; --muted: #5B6675; --panel: #F4F6F9; }
h1, h2, h3 { color: var(--navy); }
/* Streamlit outlines the whole page while the arrow keys scroll it. Buttons and fields keep their own outline. */
[data-testid="stMain"]:focus-visible::before { box-shadow: none !important; }
div[data-testid="stMetric"] { background: #fff; border: 1px solid #E1E6ED; border-top: 3px solid var(--brass);
  border-radius: 8px; padding: 12px 16px; }
div[data-testid="stMetricValue"] { font-size: 1.45rem; line-height: 1.3; }
div[data-testid="stMetricValue"], div[data-testid="stMetricValue"] * { white-space: normal !important;
  overflow: visible !important; text-overflow: clip !important; }
.stTabs [data-baseweb="tab-highlight"] { background: var(--brass); }
.steps { display: flex; gap: 8px; flex-wrap: wrap; margin: 4px 0 14px; }
.steps span { background: var(--panel); color: var(--navy); border-radius: 999px; padding: 4px 14px; font-size: .9rem; }
.steps span.on { background: var(--navy); color: #fff; }
.law { white-space: pre-wrap; background: #FBF8F0; border-left: 4px solid var(--brass); padding: 10px 14px;
  font-family: Georgia, serif; font-size: .95rem; color: var(--text); max-height: 320px; overflow-y: auto; }
.lawhead { color: var(--navy); font-weight: 600; margin: 8px 0 4px; }
.lawnote { color: var(--muted); font-size: .82rem; margin: 2px 0 10px; }
.irac { color: var(--brass); font-weight: 700; letter-spacing: .04em; font-size: .8rem; margin: 8px 0 0; }
</style>
"""


def inject_css() -> None:
    """Add the app's CSS once per run."""
    st.markdown(_CSS, unsafe_allow_html=True)
