"""Custom CSS design system for TrustChain AI (dark glass UI, hidden sidebar/chrome)."""

import streamlit as st

CUSTOM_CSS = """
<style>
/* System font stack & dark canvas */
html, body, [class*="css"] {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, "Helvetica Neue", Arial, sans-serif;
}

.stApp {
    background: radial-gradient(circle at 12% 8%, rgba(59, 130, 246, 0.14), transparent 36%),
                radial-gradient(circle at 88% 12%, rgba(20, 184, 166, 0.12), transparent 34%),
                #0B0F19;
    color: #E5E7EB;
}

/* Completely hide sidebar, collapse button, and default Streamlit header/footer */
[data-testid="stSidebar"],
[data-testid="collapsedControl"],
#MainMenu,
header,
footer,
[data-testid="stToolbar"],
[data-testid="stDecoration"] {
    display: none !important;
    visibility: hidden !important;
    height: 0 !important;
}

.block-container {
    padding-top: 1.2rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1400px !important;
}

@keyframes fadeSlideIn {
    from { opacity: 0; transform: translateY(6px); }
    to { opacity: 1; transform: translateY(0); }
}

/* Hero Banner */
.tc-hero {
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.96) 0%, rgba(30, 41, 59, 0.90) 55%, rgba(19, 78, 74, 0.72) 100%);
    border: 1px solid rgba(148, 163, 184, 0.20);
    border-radius: 16px;
    padding: 1.3rem 1.7rem;
    margin-bottom: 1.0rem;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    animation: fadeSlideIn 0.35s ease-out;
}
.tc-hero-title {
    font-size: 1.85rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    background: linear-gradient(90deg, #F8FAFC 0%, #93C5FD 55%, #5EEAD4 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
}
.tc-hero-sub {
    color: #CBD5E1;
    font-size: 0.92rem;
    margin-top: 0.25rem;
}
.tc-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    align-items: center;
}
.tc-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.34rem 0.8rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    border: 1px solid rgba(255, 255, 255, 0.14);
    backdrop-filter: blur(8px);
}
.tc-chip-green { background: rgba(16, 185, 129, 0.16); color: #6EE7B7; border-color: rgba(16, 185, 129, 0.38); }
.tc-chip-red { background: rgba(239, 68, 68, 0.16); color: #FCA5A5; border-color: rgba(239, 68, 68, 0.38); }
.tc-chip-amber { background: rgba(245, 158, 11, 0.16); color: #FCD34D; border-color: rgba(245, 158, 11, 0.38); }
.tc-chip-blue { background: rgba(59, 130, 246, 0.16); color: #93C5FD; border-color: rgba(59, 130, 246, 0.38); }
.tc-chip-teal { background: rgba(20, 184, 166, 0.18); color: #5EEAD4; border-color: rgba(20, 184, 166, 0.45); }
.tc-chip-purple { background: rgba(139, 92, 246, 0.18); color: #DDD6FE; border-color: rgba(139, 92, 246, 0.45); }
.tc-chip-gray { background: rgba(148, 163, 184, 0.16); color: #CBD5E1; border-color: rgba(148, 163, 184, 0.32); }

/* Horizontal 5-step Guided Demo bar */
.tc-demo-steps {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 0.55rem;
    margin-bottom: 1rem;
}
.tc-demo-step {
    background: rgba(15, 23, 42, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 10px;
    padding: 0.55rem 0.75rem;
    font-size: 0.8rem;
    font-weight: 600;
    color: #94A3B8;
    text-align: center;
}
.tc-demo-step.active {
    background: rgba(37, 99, 235, 0.22);
    border-color: rgba(96, 165, 250, 0.55);
    color: #F8FAFC;
}
.tc-demo-step.done {
    background: rgba(16, 185, 129, 0.15);
    border-color: rgba(52, 211, 153, 0.45);
    color: #6EE7B7;
}

/* Glass cards & metric tiles */
.tc-card {
    background: rgba(19, 26, 42, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 14px;
    padding: 1.1rem 1.25rem;
    margin-bottom: 0.9rem;
    backdrop-filter: blur(12px);
    animation: fadeSlideIn 0.3s ease-out;
}
.tc-skeleton {
    border: 1px dashed rgba(148, 163, 184, 0.32);
    border-radius: 14px;
    padding: 1.25rem;
    background: rgba(15, 23, 42, 0.55);
}
.tc-tile-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.65rem;
    margin: 0.65rem 0 0.9rem 0;
}
.tc-tile {
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 12px;
    padding: 0.68rem 0.8rem;
    text-align: center;
}
.tc-tile-label {
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94A3B8;
}
.tc-tile-value {
    font-size: 1.25rem;
    font-weight: 700;
    color: #F8FAFC;
    margin-top: 0.15rem;
}

/* Large decision badge */
.tc-badge-lg {
    display: inline-block;
    padding: 0.42rem 1.05rem;
    border-radius: 10px;
    font-size: 0.95rem;
    font-weight: 800;
    letter-spacing: 0.06em;
    margin-bottom: 0.5rem;
}
.tc-badge-APPROVE { background: rgba(16, 185, 129, 0.2); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.5); }
.tc-badge-REJECT { background: rgba(239, 68, 68, 0.2); color: #F87171; border: 1px solid rgba(239, 68, 68, 0.5); }
.tc-badge-ESCALATE { background: rgba(245, 158, 11, 0.2); color: #FBBF24; border: 1px solid rgba(245, 158, 11, 0.5); }

/* Vertical reasoning stepper */
.tc-stepper {
    position: relative;
    padding-left: 1.5rem;
    border-left: 2px solid rgba(59, 130, 246, 0.35);
    margin: 0.5rem 0 0.8rem 0.5rem;
}
.tc-step {
    position: relative;
    background: rgba(15, 23, 42, 0.7);
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 10px;
    padding: 0.62rem 0.85rem;
    margin-bottom: 0.5rem;
    font-size: 0.88rem;
    color: #E2E8F0;
}
.tc-step::before {
    content: attr(data-step);
    position: absolute;
    left: -2.25rem;
    top: 0.55rem;
    width: 1.45rem;
    height: 1.45rem;
    border-radius: 999px;
    background: #1D4ED8;
    color: #F8FAFC;
    font-size: 0.72rem;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
    border: 2px solid #0B0F19;
}

/* Styled tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.4rem;
    background: rgba(15, 23, 42, 0.72);
    padding: 0.35rem;
    border-radius: 12px;
    border: 1px solid rgba(148, 163, 184, 0.14);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 9px;
    padding: 0.45rem 0.9rem;
    color: #94A3B8;
    font-weight: 600;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #2563EB, #0D9488) !important;
    color: #FFFFFF !important;
}

.stButton > button {
    border-radius: 10px !important;
    font-weight: 600 !important;
    transition: transform 0.12s ease, box-shadow 0.15s ease;
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 14px rgba(59, 130, 246, 0.25);
}
</style>
"""


def inject_styles() -> None:
    """Inject TrustChain AI custom dark glass CSS into the Streamlit page."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
