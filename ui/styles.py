"""TrustChain AI design system.

A calm, audit-grade dark interface built on the OpenDesign craft rules:

* one accent colour, semantic colour reserved for state
* a 3-weight sans + mono type system (mono carries all instrument labels)
* 8-point spacing, hairline borders, no decorative gradients or glass blur
* explicit hover / focus-visible / disabled states and reduced-motion support

The stylesheet is intentionally token-driven (CSS custom properties) so the
rest of the app never hard-codes a colour or a type size.
"""

import streamlit as st

CUSTOM_CSS = """
<style>
/* ------------------------------------------------------------------ *
 * 1. Design tokens
 * ------------------------------------------------------------------ */
:root {
    /* Surfaces — near-black, never pure black; 70–90% of the screen */
    --tc-bg: #0B0D12;
    --tc-surface: #11151C;
    --tc-surface-2: #161B24;
    --tc-surface-3: #1D2430;
    --tc-surface-hover: #202836;

    /* Ink */
    --tc-fg: #F2F5F9;
    --tc-fg-2: #D5DCE6;
    --tc-muted: #A7B1C0;
    --tc-subtle: #8792A3;

    /* Structure */
    --tc-border: rgba(255, 255, 255, 0.08);
    --tc-border-strong: rgba(255, 255, 255, 0.16);

    /* Single accent + semantic state colours */
    --tc-accent: #2C5BD6;
    --tc-accent-hover: #3568E8;
    --tc-accent-text: #8FB4FF;
    --tc-accent-soft: rgba(79, 125, 243, 0.14);
    --tc-success: #3DD68C;
    --tc-success-soft: rgba(61, 214, 140, 0.12);
    --tc-warn: #F5B942;
    --tc-warn-soft: rgba(245, 185, 66, 0.12);
    --tc-danger: #FF7B7B;
    --tc-danger-soft: rgba(255, 123, 123, 0.12);
    --tc-teal: #4ECDC4;
    --tc-violet: #B18CFF;

    /* Type */
    --tc-font-sans: Inter, "SF Pro Text", -apple-system, BlinkMacSystemFont,
        "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    --tc-font-mono: "SF Mono", ui-monospace, SFMono-Regular, Menlo, Consolas,
        "Liberation Mono", monospace;
    --tc-fs-display: 2.5rem;
    --tc-fs-h1: 1.875rem;
    --tc-fs-h2: 1.375rem;
    --tc-fs-h3: 1.125rem;
    --tc-fs-body: 0.9375rem;
    --tc-fs-sm: 0.8125rem;
    --tc-fs-xs: 0.75rem;
    --tc-fs-2xs: 0.6875rem;

    /* Geometry */
    --tc-radius-sm: 6px;
    --tc-radius: 10px;
    --tc-radius-lg: 14px;
    --tc-gap: 8px;
    --tc-gap-lg: 24px;

    /* Chart tokens (also consumed by viz/theme.py) */
    --tc-grid: rgba(255, 255, 255, 0.08);
}

/* ------------------------------------------------------------------ *
 * 2. Canvas & base type
 * ------------------------------------------------------------------ */
html, body, [class*="css"] {
    font-family: var(--tc-font-sans);
    font-feature-settings: "cv02", "cv03", "cv04", "cv11";
}

.stApp {
    background: var(--tc-bg);
    color: var(--tc-fg-2);
}

[data-testid="stAppViewContainer"] {
    background: transparent;
}

/* Hide Streamlit chrome; the product supplies its own navigation. */
[data-testid="stSidebar"],
[data-testid="collapsedControl"],
#MainMenu,
header,
footer,
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"] {
    display: none !important;
    visibility: hidden !important;
    height: 0 !important;
}

.block-container,
[data-testid="stMainBlockContainer"] {
    max-width: 1240px !important;
    padding-top: 1.5rem !important;
    padding-bottom: 3rem !important;
    padding-left: 1.5rem !important;
    padding-right: 1.5rem !important;
}

h1, h2, h3, h4, h5, h6 {
    font-family: var(--tc-font-sans);
    color: var(--tc-fg);
    font-weight: 650;
    letter-spacing: -0.015em;
    line-height: 1.2;
}

h1 { font-size: var(--tc-fs-h1); }
h2 { font-size: var(--tc-fs-h2); }
h3 { font-size: var(--tc-fs-h3); }
h4 { font-size: 1.0rem; }

p, li, [data-testid="stMarkdown"] p, [data-testid="stMarkdown"] li {
    font-size: var(--tc-fs-body);
    line-height: 1.6;
    color: var(--tc-fg-2);
}

[data-testid="stCaptionContainer"] p,
[data-testid="stCaptionContainer"] {
    color: var(--tc-subtle) !important;
    font-size: var(--tc-fs-sm) !important;
    line-height: 1.5;
}

a, [data-testid="stMarkdown"] a {
    color: var(--tc-accent-text);
    text-decoration: underline;
    text-underline-offset: 2px;
}
a:hover { color: var(--tc-fg); }

::selection { background: var(--tc-accent-soft); color: var(--tc-fg); }

hr, [data-testid="stDivider"] {
    border: 0 !important;
    border-top: 1px solid var(--tc-border) !important;
    margin: 1.5rem 0 !important;
}

code {
    font-family: var(--tc-font-mono);
    font-size: 0.86em;
    color: var(--tc-fg);
    background: var(--tc-surface-3);
    border: 1px solid var(--tc-border);
    border-radius: var(--tc-radius-sm);
    padding: 0.1em 0.35em;
}
pre {
    background: var(--tc-surface) !important;
    border: 1px solid var(--tc-border) !important;
    border-radius: var(--tc-radius) !important;
    padding: 14px 16px !important;
}
pre code { background: transparent; border: 0; padding: 0; }

/* ------------------------------------------------------------------ *
 * 3. Hero — flat surface, type-led hierarchy, no decorative gradient
 * ------------------------------------------------------------------ */
.tc-hero {
    display: flex;
    flex-wrap: wrap;
    align-items: flex-start;
    justify-content: space-between;
    gap: 24px;
    background: var(--tc-surface);
    border: 1px solid var(--tc-border);
    border-radius: var(--tc-radius-lg);
    padding: 26px 28px;
    margin-bottom: 18px;
    animation: tc-fade 180ms ease-out;
}

.tc-hero-main { min-width: 0; flex: 1 1 520px; }

.tc-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-family: var(--tc-font-mono);
    font-size: var(--tc-fs-2xs);
    font-weight: 500;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--tc-muted);
}
.tc-eyebrow .tc-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--tc-accent-text);
    box-shadow: 0 0 0 3px var(--tc-accent-soft);
}

.tc-hero-title {
    margin: 10px 0 6px 0;
    font-size: var(--tc-fs-display);
    font-weight: 650;
    letter-spacing: -0.025em;
    line-height: 1.1;
    color: var(--tc-fg);
}

.tc-hero-sub {
    margin: 0;
    max-width: 62ch;
    color: var(--tc-muted);
    font-size: var(--tc-fs-body);
    line-height: 1.6;
}

.tc-hero-flow {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    margin-top: 18px;
    font-size: var(--tc-fs-xs);
    color: var(--tc-subtle);
}
.tc-hero-flow b {
    font-family: var(--tc-font-mono);
    font-weight: 500;
    color: var(--tc-muted);
    letter-spacing: 0.04em;
}
.tc-flow-sep {
    width: 18px;
    height: 1px;
    background: var(--tc-border-strong);
}

.tc-hero-meta {
    flex: 0 0 auto;
    min-width: 232px;
    display: flex;
    flex-direction: column;
    gap: 2px;
    border-left: 1px solid var(--tc-border);
    padding-left: 24px;
}
.tc-meta-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    padding: 7px 0;
    border-bottom: 1px solid var(--tc-border);
}
.tc-meta-row:last-child { border-bottom: 0; }
.tc-meta-label {
    font-family: var(--tc-font-mono);
    font-size: var(--tc-fs-2xs);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--tc-subtle);
}
.tc-meta-value {
    font-family: var(--tc-font-mono);
    font-size: var(--tc-fs-xs);
    color: var(--tc-fg-2);
    overflow-wrap: anywhere;
    text-align: right;
}

/* ------------------------------------------------------------------ *
 * 4. Status pills — semantic only
 * ------------------------------------------------------------------ */
.tc-status {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 9px;
    border-radius: 999px;
    border: 1px solid var(--tc-border-strong);
    background: var(--tc-surface-2);
    color: var(--tc-muted);
    font-family: var(--tc-font-mono);
    font-size: var(--tc-fs-2xs);
    font-weight: 500;
    letter-spacing: 0.04em;
    line-height: 1.5;
    white-space: nowrap;
}
.tc-status::before {
    content: "";
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: currentColor;
}
.tc-status.is-live { color: var(--tc-success); border-color: rgba(61, 214, 140, 0.4); background: var(--tc-success-soft); }
.tc-status.is-warn { color: var(--tc-warn); border-color: rgba(245, 185, 66, 0.4); background: var(--tc-warn-soft); }
.tc-status.is-danger { color: var(--tc-danger); border-color: rgba(255, 123, 123, 0.4); background: var(--tc-danger-soft); }
.tc-status.is-accent { color: var(--tc-accent-text); border-color: rgba(143, 180, 255, 0.4); background: var(--tc-accent-soft); }
.tc-status.is-neutral { color: var(--tc-muted); }
.tc-status.is-neutral::before { display: none; }

/* ------------------------------------------------------------------ *
 * 5. Guided-demo progress — one connected sequence (Uniform Connectedness)
 * ------------------------------------------------------------------ */
.tc-steps {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    background: var(--tc-surface);
    border: 1px solid var(--tc-border);
    border-radius: var(--tc-radius);
    overflow: hidden;
    margin-bottom: 18px;
}
.tc-step {
    display: flex;
    align-items: center;
    gap: 9px;
    padding: 11px 14px;
    border-right: 1px solid var(--tc-border);
    color: var(--tc-subtle);
    font-size: var(--tc-fs-sm);
    font-weight: 500;
    line-height: 1.3;
    min-width: 0;
}
.tc-step:last-child { border-right: 0; }
.tc-step-n {
    flex: 0 0 auto;
    width: 22px;
    height: 22px;
    border-radius: 50%;
    border: 1px solid var(--tc-border-strong);
    display: grid;
    place-items: center;
    font-family: var(--tc-font-mono);
    font-size: var(--tc-fs-2xs);
    font-weight: 500;
    color: var(--tc-subtle);
}
.tc-step-label {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}
.tc-step.is-done { color: var(--tc-muted); }
.tc-step.is-done .tc-step-n {
    color: var(--tc-success);
    border-color: rgba(61, 214, 140, 0.45);
    background: var(--tc-success-soft);
}
.tc-step.is-active {
    color: var(--tc-fg);
    background: var(--tc-surface-3);
    box-shadow: inset 0 -2px 0 var(--tc-accent-text);
}
.tc-step.is-active .tc-step-n {
    color: #FFFFFF;
    background: var(--tc-accent);
    border-color: var(--tc-accent);
}

/* ------------------------------------------------------------------ *
 * 6. Section headers & panels
 * ------------------------------------------------------------------ */
.tc-section { margin: 0 0 18px 0; }
.tc-section .tc-eyebrow { margin-bottom: 8px; }
.tc-section h2 {
    margin: 0 0 6px 0;
    font-size: var(--tc-fs-h2);
    line-height: 1.25;
}
.tc-section p {
    margin: 0;
    max-width: 68ch;
    color: var(--tc-muted);
    font-size: var(--tc-fs-sm);
    line-height: 1.55;
}

.tc-panel-head { margin-bottom: 14px; }
.tc-panel-title {
    font-size: var(--tc-fs-h3);
    font-weight: 650;
    letter-spacing: -0.01em;
    color: var(--tc-fg);
    line-height: 1.3;
}
.tc-panel-sub {
    margin-top: 3px;
    font-size: var(--tc-fs-sm);
    color: var(--tc-muted);
    line-height: 1.5;
}

/* Streamlit bordered containers -> panels */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--tc-surface);
    border: 1px solid var(--tc-border);
    border-radius: var(--tc-radius);
    padding: 18px 20px;
}
[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--tc-surface-2);
    padding: 14px 16px;
}

/* ------------------------------------------------------------------ *
 * 7. KPI / metric tiles
 * ------------------------------------------------------------------ */
.tc-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: var(--tc-gap);
    margin: 4px 0 14px 0;
}
.tc-kpi {
    background: var(--tc-surface-2);
    border: 1px solid var(--tc-border);
    border-radius: var(--tc-radius-sm);
    padding: 10px 12px;
    min-width: 0;
}
.tc-kpi-label {
    font-family: var(--tc-font-mono);
    font-size: var(--tc-fs-2xs);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--tc-subtle);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.tc-kpi-value {
    margin-top: 3px;
    font-size: 1.25rem;
    font-weight: 650;
    letter-spacing: -0.02em;
    color: var(--tc-fg);
    font-variant-numeric: tabular-nums;
    line-height: 1.2;
}
.tc-kpi-sub {
    margin-top: 2px;
    font-size: var(--tc-fs-2xs);
    color: var(--tc-subtle);
}

/* Streamlit native metric */
[data-testid="stMetric"] {
    background: var(--tc-surface);
    border: 1px solid var(--tc-border);
    border-radius: var(--tc-radius-sm);
    padding: 12px 14px;
}
[data-testid="stMetricLabel"] p {
    font-family: var(--tc-font-mono);
    font-size: var(--tc-fs-2xs) !important;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--tc-subtle) !important;
}
[data-testid="stMetricValue"] {
    font-size: 1.4rem;
    font-weight: 650;
    letter-spacing: -0.02em;
    color: var(--tc-fg);
    font-variant-numeric: tabular-nums;
}

/* ------------------------------------------------------------------ *
 * 8. Decision badge & cost strip
 * ------------------------------------------------------------------ */
.tc-decision-head {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    margin-bottom: 6px;
}
.tc-badge {
    display: inline-flex;
    align-items: center;
    padding: 5px 10px;
    border-radius: var(--tc-radius-sm);
    border: 1px solid var(--tc-border-strong);
    font-family: var(--tc-font-mono);
    font-size: var(--tc-fs-xs);
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    line-height: 1.4;
}
.tc-badge-APPROVE { color: var(--tc-success); background: var(--tc-success-soft); border-color: rgba(61, 214, 140, 0.42); }
.tc-badge-REJECT { color: var(--tc-danger); background: var(--tc-danger-soft); border-color: rgba(255, 123, 123, 0.42); }
.tc-badge-ESCALATE { color: var(--tc-warn); background: var(--tc-warn-soft); border-color: rgba(245, 185, 66, 0.42); }

.tc-cost {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 14px;
    background: var(--tc-surface-2);
    border: 1px solid var(--tc-border);
    border-radius: var(--tc-radius-sm);
    padding: 12px 14px;
    margin: 2px 0 14px 0;
}
.tc-cost-item { min-width: 0; }
.tc-cost-label {
    font-family: var(--tc-font-mono);
    font-size: var(--tc-fs-2xs);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--tc-subtle);
}
.tc-cost-value {
    margin-top: 3px;
    font-family: var(--tc-font-mono);
    font-size: var(--tc-fs-sm);
    color: var(--tc-fg-2);
    overflow-wrap: anywhere;
}

.tc-callout {
    background: var(--tc-accent-soft);
    border: 1px solid rgba(143, 180, 255, 0.24);
    border-radius: var(--tc-radius-sm);
    padding: 12px 14px;
    color: var(--tc-fg-2);
    font-size: var(--tc-fs-sm);
    line-height: 1.55;
}
.tc-callout strong { color: var(--tc-fg); }

/* ------------------------------------------------------------------ *
 * 9. Reasoning stepper
 * ------------------------------------------------------------------ */
.tc-stepper {
    position: relative;
    padding-left: 34px;
    margin: 10px 0 16px 6px;
}
.tc-stepper::before {
    content: "";
    position: absolute;
    left: 10px;
    top: 6px;
    bottom: 6px;
    width: 1px;
    background: var(--tc-border-strong);
}
.tc-step-item {
    position: relative;
    background: var(--tc-surface-2);
    border: 1px solid var(--tc-border);
    border-radius: var(--tc-radius-sm);
    padding: 10px 12px;
    margin-bottom: 8px;
    font-size: var(--tc-fs-sm);
    line-height: 1.55;
    color: var(--tc-fg-2);
}
.tc-step-item:last-child { margin-bottom: 0; }
.tc-step-item::before {
    content: attr(data-step);
    position: absolute;
    left: -34px;
    top: 9px;
    width: 21px;
    height: 21px;
    border-radius: 50%;
    background: var(--tc-surface-3);
    border: 1px solid var(--tc-border-strong);
    color: var(--tc-muted);
    font-family: var(--tc-font-mono);
    font-size: var(--tc-fs-2xs);
    display: flex;
    align-items: center;
    justify-content: center;
}

/* ------------------------------------------------------------------ *
 * 10. Graph legend
 * ------------------------------------------------------------------ */
.tc-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 8px 20px;
    padding: 12px 0;
    margin-bottom: 4px;
    border-top: 1px solid var(--tc-border);
    border-bottom: 1px solid var(--tc-border);
}
.tc-legend-item {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-size: var(--tc-fs-xs);
    color: var(--tc-muted);
    line-height: 1.4;
}
.tc-swatch { flex: 0 0 auto; display: inline-block; width: 10px; height: 10px; }
.tc-swatch-dot { border-radius: 50%; background: var(--tc-accent-text); }
.tc-swatch-hex { background: var(--tc-teal); clip-path: polygon(25% 6%, 75% 6%, 100% 50%, 75% 94%, 25% 94%, 0 50%); }
.tc-swatch-square { background: var(--tc-subtle); border-radius: 1px; }
.tc-swatch-diamond { background: var(--tc-success); width: 8px; height: 8px; transform: rotate(45deg); }
.tc-swatch-line { width: 16px; height: 0; border-top: 2px dashed var(--tc-danger); }
.tc-swatch-ring { border: 2px solid var(--tc-warn); border-radius: 2px; background: transparent; }

/* ------------------------------------------------------------------ *
 * 11. Empty states
 * ------------------------------------------------------------------ */
.tc-empty {
    background: var(--tc-surface);
    border: 1px dashed var(--tc-border-strong);
    border-radius: var(--tc-radius);
    padding: 24px;
}
.tc-empty h3 {
    margin: 10px 0 6px 0;
    font-size: var(--tc-fs-h3);
}
.tc-empty p, .tc-empty li {
    color: var(--tc-muted);
    font-size: var(--tc-fs-sm);
    line-height: 1.55;
}
.tc-empty ul { margin: 8px 0 0 0; padding-left: 18px; }
.tc-empty li { margin-bottom: 4px; }

.tc-footer {
    margin-top: 36px;
    padding-top: 16px;
    border-top: 1px solid var(--tc-border);
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 8px;
    font-family: var(--tc-font-mono);
    font-size: var(--tc-fs-2xs);
    letter-spacing: 0.04em;
    color: var(--tc-subtle);
}

/* ------------------------------------------------------------------ *
 * 12. Streamlit widgets
 * ------------------------------------------------------------------ */
/* Tabs: neutral selected state, accent reserved for the primary action */
[role="tablist"],
.stTabs [data-baseweb="tab-list"] {
    gap: 3px;
    background: var(--tc-surface);
    border: 1px solid var(--tc-border);
    border-radius: var(--tc-radius);
    padding: 4px;
    overflow-x: auto;
    scrollbar-width: none;
}
[role="tablist"]::-webkit-scrollbar,
.stTabs [data-baseweb="tab-list"]::-webkit-scrollbar { display: none; }

[data-testid="stTab"],
.stTabs [data-baseweb="tab"] {
    height: 36px;
    padding: 0 13px;
    border-radius: var(--tc-radius-sm);
    color: var(--tc-muted);
    font-family: var(--tc-font-sans);
    font-size: var(--tc-fs-sm);
    font-weight: 550;
    letter-spacing: 0.01em;
    white-space: nowrap;
    display: inline-flex;
    align-items: center;
    cursor: pointer;
}
[data-testid="stTab"] p {
    margin: 0 !important;
    color: inherit !important;
    font-size: inherit !important;
    font-weight: inherit !important;
    line-height: 1.4 !important;
}
[data-testid="stTab"]:hover,
.stTabs [data-baseweb="tab"]:hover {
    color: var(--tc-fg);
    background: var(--tc-surface-2);
}
[data-testid="stTab"][aria-selected="true"],
.stTabs [aria-selected="true"] {
    background: var(--tc-surface-3) !important;
    color: var(--tc-fg) !important;
    box-shadow: inset 0 0 0 1px var(--tc-border-strong);
}
[data-testid="stTab"] .react-aria-SelectionIndicator,
[data-baseweb="tab-highlight"],
[data-baseweb="tab-border"] { display: none !important; }
[data-testid="stTabPanel"],
[role="tabpanel"] { padding-top: 18px; }

/* Buttons */
.stButton > button,
.stDownloadButton > button,
[data-testid="stBaseButton-secondary"],
[data-testid="stBaseButton-primary"] {
    min-height: 40px;
    border-radius: var(--tc-radius-sm);
    border: 1px solid var(--tc-border-strong);
    background: var(--tc-surface-2);
    color: var(--tc-fg);
    font-family: var(--tc-font-sans);
    font-size: var(--tc-fs-sm);
    font-weight: 550;
    letter-spacing: 0.01em;
    transition: background-color 120ms ease, border-color 120ms ease, color 120ms ease;
}
.stButton > button:hover,
.stDownloadButton > button:hover,
[data-testid="stBaseButton-secondary"]:hover {
    background: var(--tc-surface-hover);
    border-color: var(--tc-border-strong);
    color: var(--tc-fg);
}
.stButton > button:active,
.stDownloadButton > button:active { background: var(--tc-surface-3); }
[data-testid="stBaseButton-primary"],
.stButton > button[kind="primary"] {
    background: var(--tc-accent);
    border-color: var(--tc-accent);
    color: #FFFFFF;
}
[data-testid="stBaseButton-primary"]:hover,
.stButton > button[kind="primary"]:hover {
    background: var(--tc-accent-hover);
    border-color: var(--tc-accent-hover);
    color: #FFFFFF;
}
.stButton > button:focus-visible,
.stDownloadButton > button:focus-visible,
[data-testid="stBaseButton-secondary"]:focus-visible,
[data-testid="stBaseButton-primary"]:focus-visible,
.stTabs [data-baseweb="tab"]:focus-visible,
summary:focus-visible {
    outline: 2px solid var(--tc-accent-text);
    outline-offset: 2px;
}
.stButton > button:disabled,
.stDownloadButton > button:disabled {
    background: var(--tc-surface);
    color: var(--tc-subtle);
    border-color: var(--tc-border);
    cursor: not-allowed;
}

/* Inputs */
[data-testid="stTextInputRootElement"],
[data-testid="stNumberInputContainer"],
[data-testid="stTextAreaRootElement"],
[data-baseweb="select"] > div {
    background: var(--tc-surface-2) !important;
    border: 1px solid var(--tc-border-strong) !important;
    border-radius: var(--tc-radius-sm) !important;
    color: var(--tc-fg) !important;
}
[data-testid="stTextInputRootElement"]:focus-within,
[data-testid="stNumberInputContainer"]:focus-within,
[data-testid="stTextAreaRootElement"]:focus-within,
[data-baseweb="select"] > div:focus-within {
    border-color: var(--tc-accent-text) !important;
    box-shadow: 0 0 0 2px var(--tc-accent-soft);
}
[data-testid="stTextInputRootElement"] input,
[data-testid="stNumberInputContainer"] input,
[data-testid="stTextAreaRootElement"] textarea,
[data-baseweb="select"] input {
    background: transparent !important;
    color: var(--tc-fg) !important;
    font-family: var(--tc-font-sans);
    font-size: var(--tc-fs-sm);
    caret-color: var(--tc-accent-text);
}
input::placeholder, textarea::placeholder { color: var(--tc-subtle) !important; }
[data-testid="stWidgetLabel"] p {
    font-size: var(--tc-fs-sm) !important;
    font-weight: 550 !important;
    color: var(--tc-muted) !important;
    letter-spacing: 0;
}

/* Radio / checkbox / toggle labels */
[data-testid="stRadio"] label p,
[data-testid="stCheckbox"] label p,
[data-testid="stToggle"] label p,
[data-testid="stRadioOption"] p {
    color: var(--tc-fg-2) !important;
    font-size: var(--tc-fs-sm) !important;
    line-height: 1.5;
}
[data-testid="stRadio"] label:hover p { color: var(--tc-fg) !important; }

/* Slider */
[data-testid="stSlider"] [role="slider"] {
    border: 2px solid var(--tc-bg);
    box-shadow: 0 0 0 1px var(--tc-accent-text);
}

/* Expander */
[data-testid="stExpander"] {
    border: 1px solid var(--tc-border) !important;
    border-radius: var(--tc-radius) !important;
    background: var(--tc-surface) !important;
    overflow: hidden;
}
[data-testid="stExpander"] summary {
    padding: 12px 16px !important;
    font-size: var(--tc-fs-sm) !important;
    font-weight: 550 !important;
    color: var(--tc-fg) !important;
}
[data-testid="stExpander"] summary:hover { background: var(--tc-surface-2); }
[data-testid="stExpander"] [data-testid="stExpanderDetails"] {
    border-top: 1px solid var(--tc-border);
    padding: 14px 16px 4px 16px;
}

/* File uploader */
[data-testid="stFileUploaderDropzone"] {
    background: var(--tc-surface) !important;
    border: 1px dashed var(--tc-border-strong) !important;
    border-radius: var(--tc-radius) !important;
    padding: 18px !important;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--tc-accent-text) !important; }
[data-testid="stFileUploaderDropzoneInstructions"] span { color: var(--tc-muted); font-size: var(--tc-fs-sm); }

/* Alerts: keep Streamlit's semantic tint, normalise geometry */
[data-testid="stAlertContainer"] {
    border-radius: var(--tc-radius-sm) !important;
    border: 1px solid var(--tc-border-strong) !important;
    padding: 12px 14px !important;
    font-size: var(--tc-fs-sm) !important;
}
[data-testid="stAlertContainer"] p { font-size: var(--tc-fs-sm) !important; line-height: 1.55; }

/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid var(--tc-border);
    border-radius: var(--tc-radius-sm);
    overflow: hidden;
    background: var(--tc-surface);
}
[data-testid="stDataFrame"] [role="columnheader"] {
    font-family: var(--tc-font-mono) !important;
    font-size: var(--tc-fs-2xs) !important;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--tc-muted) !important;
    background: var(--tc-surface-2) !important;
}

/* Plotly charts sit on the canvas, not in another box */
[data-testid="stPlotlyChart"] {
    background: transparent;
    border-radius: var(--tc-radius);
}
[data-testid="stPlotlyChart"] .modebar { background: transparent !important; }

/* Scrollbars */
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-track { background: var(--tc-bg); }
::-webkit-scrollbar-thumb { background: #2A3240; border-radius: 999px; border: 2px solid var(--tc-bg); }
::-webkit-scrollbar-thumb:hover { background: #394354; }

/* ------------------------------------------------------------------ *
 * 13. Motion & responsive
 * ------------------------------------------------------------------ */
@keyframes tc-fade {
    from { opacity: 0; }
    to { opacity: 1; }
}

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: 0.001ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.001ms !important;
        scroll-behavior: auto !important;
    }
}

@media (max-width: 900px) {
    .tc-hero { padding: 20px; }
    .tc-hero-meta {
        flex-basis: 100%;
        border-left: 0;
        border-top: 1px solid var(--tc-border);
        padding-left: 0;
        padding-top: 12px;
    }
    .tc-steps { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .tc-step { border-bottom: 1px solid var(--tc-border); }
    .tc-step:nth-child(2n) { border-right: 0; }
    .tc-step:last-child { border-bottom: 0; }
    .tc-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .tc-cost { grid-template-columns: 1fr; gap: 10px; }
}

@media (max-width: 560px) {
    .tc-hero-title { font-size: 2rem; }
    .tc-steps { grid-template-columns: 1fr; }
    .tc-step { border-right: 0; }
    .tc-kpi-grid { grid-template-columns: 1fr; }
}
</style>
"""


def inject_styles() -> None:
    """Inject the TrustChain AI design-system CSS into the Streamlit page."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
