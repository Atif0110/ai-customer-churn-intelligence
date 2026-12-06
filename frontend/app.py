from __future__ import annotations

import logging
from html import escape
from pathlib import Path
import sys
import time
from datetime import datetime
from enum import Enum
from typing import Any, Dict, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from frontend.batch_validation import parse_batch_csv  # noqa: E402

# ── Page config (must be first Streamlit call) ──────────────────────────────
st.set_page_config(
    page_title="Churn Intelligence",
    page_icon="◉",
    layout="wide",
    initial_sidebar_state="collapsed",
)

logger = logging.getLogger(__name__)

# ── CSS ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    :root {
        --studio-bg: #faf6ee;
        --studio-surface: #fffdf9;
        --studio-ink: #1c1917;
        --studio-muted: #6e675c;
        --studio-border: #d6cfc2;
        --studio-accent: #b84231;
        --studio-accent-soft: #f2ece0;
        --studio-mint: #e8f0e8;
    }
    .stApp { background: var(--studio-bg); color: var(--studio-ink); }
    [data-testid="stSidebar"] { border-right: 1px solid var(--studio-border); }
    .sidebar-brand {
        display: flex;
        align-items: center;
        gap: .8rem;
        padding: .3rem .1rem 1.1rem;
        margin: 0 0 1.15rem;
    }
    .sidebar-brand__mark { display: block; width: 44px; height: 44px; flex: 0 0 auto; }
    .sidebar-brand__name {
        color: #26372d;
        font: 500 1.35rem/1.05 Georgia, "Times New Roman", serif;
        letter-spacing: -.025em;
    }
    .sidebar-brand__caption {
        margin-top: .32rem;
        color: var(--studio-muted);
        font: 600 .58rem/1.4 "Cascadia Code", Consolas, monospace;
        letter-spacing: .12em;
        text-transform: uppercase;
    }
    .sidebar-insight {
        display: grid;
        grid-template-columns: .55rem minmax(0, 1fr);
        gap: .5rem;
        align-items: start;
        margin: .55rem 0;
        color: #26372d;
        line-height: 1.55;
    }
    .sidebar-insight__marker {
        padding-top: .15rem;
        color: var(--studio-accent);
        font-size: .48rem;
        line-height: 1.8;
    }
    .block-container { max-width: 1380px; padding-top: 1.8rem; padding-bottom: 3rem; }
    h1, h2, h3, h4, p, label { font-family: "Segoe UI", system-ui, sans-serif; }
    h2, h3, h4 { color: var(--studio-ink); letter-spacing: -.02em; }
    [data-testid="stBaseButton-primary"] { background: var(--studio-accent); border-color: var(--studio-accent); color: #fff; }
    [data-testid="stBaseButton-primary"]:hover { background: #963526; border-color: #963526; color: #fff; }
    button:focus-visible, input:focus-visible, [role="slider"]:focus-visible { outline: 3px solid #1e6b43 !important; outline-offset: 2px; }
    .header-band {
        padding: 1.2rem 0 1.35rem;
        margin: 0 0 1.5rem;
        border-top: 3px solid var(--studio-ink);
        border-bottom: 1px solid var(--studio-border);
        background: transparent;
    }
    .header-band .eyebrow {
        display: block;
        margin-bottom: .8rem;
        color: #8c3b2b;
        font: 700 .7rem/1.4 "Cascadia Code", Consolas, monospace;
        letter-spacing: .12em;
        text-transform: uppercase;
    }
    .header-band h1 {
        margin: 0 0 .75rem;
        color: var(--studio-ink);
        font: 500 clamp(2rem, 4vw, 3.1rem)/1.05 Georgia, "Times New Roman", serif;
        letter-spacing: -.025em;
    }
    .header-band p { max-width: 72ch; margin: 0; color: var(--studio-muted); font-size: 1rem; line-height: 1.7; }
    .divider { margin: 1.7rem 0; border-top: 1px solid var(--studio-border); }
    .service-state { display: inline-flex; align-items: center; gap: .55rem; margin: .25rem 0 1rem; color: var(--studio-muted); font: 600 .68rem/1.4 "Cascadia Code", Consolas, monospace; letter-spacing: .07em; text-transform: uppercase; }
    .service-state::before { content: ""; width: 8px; height: 8px; border-radius: 50%; background: #1e6b43; }
    .service-state--offline::before { background: #b84231; }
    .risk-critical, .risk-high, .risk-medium, .risk-low {
        position: relative;
        overflow: hidden;
        padding: 1.1rem 1.3rem;
        border: 1px solid var(--studio-border);
        border-left: 3px solid currentColor;
        border-radius: 14px;
        line-height: 1.65;
    }
    .risk-critical { color: #8c3b2b; background: #fdf0ec; }
    .risk-high { color: #89572f; background: #f6eee1; }
    .risk-medium { color: #78602c; background: #f5f0df; }
    .risk-low { color: #1e6b43; background: var(--studio-mint); }
    .driver-pill {
        display: inline-block;
        margin: .2rem .3rem .2rem 0;
        padding: .28rem .6rem;
        border: 1px solid #c9bfb0;
        border-radius: 2px;
        background: var(--studio-accent-soft);
        color: #4a4136;
        font: 600 .76rem/1.4 "Cascadia Code", Consolas, monospace;
    }
    .action-card { padding: 1rem 1.2rem; border-left: 3px solid var(--studio-accent); background: var(--studio-surface); }
    .action-card strong { color: var(--studio-ink); }
    @media (max-width: 680px) {
        .block-container { padding: 1rem 1rem 2rem; }
        .header-band { padding: 1.1rem 0; margin-bottom: 1.25rem; }
    }
</style>
""", unsafe_allow_html=True)


# ── Config ───────────────────────────────────────────────────────────────────
try:
    API_URL = st.secrets["API_URL"]
except (KeyError, FileNotFoundError):
    API_URL = "https://ai-customer-churn-intelligence.onrender.com"

TIMEOUT = 30   # seconds


# ── Session state ─────────────────────────────────────────────────────────────
class _S(str, Enum):
    IDLE    = "idle"
    LOADING = "loading"
    ERROR   = "error"
    SUCCESS = "success"


def _init_state() -> None:
    defaults = {
        "result":       None,
        "result_profile": None,
        "state":        _S.IDLE,
        "error_msg":    None,
        "last_run":     None,
        "analyses_done": 0,
        "batch_results": None,
        "batch_errors": [],
        "batch_error": None,
        "batch_filename": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ── Backend communication ─────────────────────────────────────────────────────
def _backend_ok() -> bool:
    try:
        r = requests.get(f"{API_URL}/health", timeout=5)
        return r.status_code == 200
    except Exception:
        return False


def _refresh_backend_health() -> None:
    st.session_state["backend_ok"] = _backend_ok()


def _analyze(v1: float, v2: float, v3: float) -> Dict[str, Any]:
    try:
        r = requests.post(
            f"{API_URL}/analyze",
            params={"v1": v1, "v2": v2, "v3": v3},
            timeout=TIMEOUT,
        )
    except requests.Timeout as exc:
        raise TimeoutError("The backend did not respond before the 30 second timeout.") from exc
    except requests.RequestException as exc:
        raise ConnectionError("The churn API could not be reached. Check its URL and availability.") from exc
    if r.status_code == 200:
        return r.json()
    try:
        body = r.json()
    except ValueError:
        body = {}
    err = body.get("error", body.get("detail", f"Backend returned HTTP {r.status_code}."))
    raise ValueError(err) if r.status_code == 400 else Exception(err)


def _simulate(v1: float, v2: float, v3: float, change: float) -> Dict[str, Any]:
    try:
        r = requests.post(
            f"{API_URL}/simulate",
            params={"v1": v1, "v2": v2, "v3": v3, "change": change / 100},
            timeout=TIMEOUT,
        )
    except requests.Timeout as exc:
        raise TimeoutError("The simulation timed out after 30 seconds.") from exc
    except requests.RequestException as exc:
        raise ConnectionError("The churn API could not be reached for simulation.") from exc
    if r.status_code == 200:
        return r.json()
    try:
        body = r.json()
    except ValueError:
        body = {}
    err = body.get("error", body.get("detail", f"Simulation failed with HTTP {r.status_code}."))
    raise Exception(err)


# ── Helpers ───────────────────────────────────────────────────────────────────
def _risk_dot(prob: float) -> str:
    return "●"


def _risk_color(prob: float) -> str:
    if prob >= 0.50: return "#b84231"
    if prob >= 0.03: return "#89672d"
    return "#1e6b43"


def _risk_css_class(risk: str) -> str:
    if risk == "High": return "risk-critical"
    if risk == "Medium": return "risk-medium"
    return "risk-low"


def _customer_story(prob: float, risk: str) -> str:
    """Avoid turning a toy model score into a customer outcome claim."""
    return "Illustrative score from synthetic demo profiles; it is not a calibrated churn probability."


# ── Plotly helpers ────────────────────────────────────────────────────────────
def _gauge(prob: float) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(prob * 100, 1),
        number={"suffix": "%", "font": {"size": 36, "color": _risk_color(prob), "family": "monospace"}},
        title={"text": "Illustrative demo score", "font": {"size": 14, "color": "#6e675c", "family": "Georgia, serif"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#9ca3af"},
            "bar":  {"color": _risk_color(prob), "thickness": 0.25},
            "bgcolor": "#ffffff",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 3], "color": "rgba(65,102,77,.13)"},
                {"range": [3, 50], "color": "rgba(137,103,45,.13)"},
                {"range": [50, 100], "color": "rgba(135,59,50,.13)"},
            ],
            "threshold": {
                "line": {"color": "#b84231", "width": 2},
                "thickness": 0.75,
                "value": 50,
            },
        },
    ))
    fig.update_layout(
        height=240,
        margin={"t": 30, "b": 0, "l": 20, "r": 20},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Georgia, Times New Roman, serif", "color": "#1c1917"},
    )
    return fig


def _before_after_chart(before: float, after: float, change_pct: float) -> go.Figure:
    labels = ["Before intervention", "After intervention"]
    values = [round(before * 100, 1), round(after * 100, 1)]
    colors = [_risk_color(before), _risk_color(after)]

    fig = go.Figure(go.Bar(
        x=labels,
        y=values,
        marker_color=colors,
        text=[f"{v:.1f}%" for v in values],
        textposition="outside",
        width=0.4,
    ))
    fig.update_layout(
        title=f"Illustrative score after changing usage input by +{change_pct:.0f}%",
        yaxis={"title": "Illustrative demo score (%)", "range": [0, max(values) * 1.3]},
        xaxis={"title": ""},
        height=320,
        margin={"t": 50, "b": 40, "l": 50, "r": 20},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        font={"family": "Georgia, Times New Roman, serif", "color": "#1c1917"},
    )
    return fig


# ── Page sections ─────────────────────────────────────────────────────────────
def _render_header() -> None:
    st.markdown("""
    <div class="header-band">
        <span class="eyebrow">CUSTOMER RETENTION · ANALYTICAL DESK</span>
        <h1>AI Customer Churn Intelligence</h1>
        <p>Explore an illustrative churn score and simple profile signals. This demo uses
        hand-authored toy profiles and has not been validated on real customer outcomes.</p>
    </div>
    """, unsafe_allow_html=True)


def _render_inputs() -> tuple[float, float, float]:
    """Render the customer input sliders and return (v1, v2, v3)."""
    st.markdown("### Behavioral signals")
    st.caption(
        "Use synthetic values only. The three numeric values are sent to the configured API. "
        "When Groq commentary is enabled, profile values and score context are also sent to Groq."
    )

    v1 = st.slider(
        "Monthly usage hours",
        min_value=0, max_value=100, value=50,
        key="profile_usage",
        help="How many hours per month does this customer actively use the product?",
    )
    v2 = st.slider(
        "Support tickets per month",
        min_value=0, max_value=15, value=5,
        key="profile_tickets",
        help="Average number of support tickets raised each month.",
    )
    v3 = st.slider(
        "Customer tenure in months",
        min_value=0, max_value=60, value=24,
        key="profile_tenure",
        help="How many months has this customer been with you?",
    )
    return float(v1), float(v2), float(v3)


def _render_result(result: Dict[str, Any], v1: float, v2: float, v3: float) -> None:
    """Render the full analysis result panel."""
    ds   = result.get("ds_output", {})
    expl = result.get("explanation", "")
    prob = float(ds.get("churn_probability", 0))
    risk = ds.get("risk_level", "Unknown")
    drivers   = ds.get("drivers", [])
    interp    = ds.get("interpretation", "")

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    st.markdown("### Analysis Results")

    # ── Customer story headline ──
    css_class = _risk_css_class(risk)
    story     = _customer_story(prob, risk)
    st.markdown(
        f'<div class="{css_class}">'
        f'<strong style="color:{_risk_color(prob)}">{_risk_dot(prob)}</strong> '
        f'<strong>{risk} Demo Band · {prob*100:.1f}% illustrative score</strong>'
        f'<br><br>{story}</div>',
        unsafe_allow_html=True,
    )

    st.markdown("")  # spacer

    # ── Metrics row ──
    st.warning(ds.get("score_notice", "Demo score is not validated and must not guide real customer decisions."))
    m1, m2, m3 = st.columns(3)
    m1.metric("Illustrative score", f"{prob*100:.1f}%")
    m2.metric("Demo band", risk)
    m3.metric("Validation status", "Not validated")

    # ── Gauge + interpretation ──
    g_col, i_col = st.columns([1, 1])
    with g_col:
        st.plotly_chart(
            _gauge(prob), width="stretch", key="gauge_chart",
            alt="Illustrative demo score gauge. The score is not calibrated or validated.",
        )
    with i_col:
        st.markdown("#### What this score means")
        st.markdown(f"**{interp}**")
        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("**Risk signals detected:**")
        driver_html = " ".join(
            f'<span class="driver-pill">{escape(str(d))}</span>' for d in drivers
        )
        st.markdown(driver_html, unsafe_allow_html=True)

    # ── AI Explanation ──
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    st.markdown("### Generated commentary")
    st.caption("Commentary is based on the illustrative score and may not describe a real customer.")
    with st.expander("Read the explanation", expanded=True):
        st.markdown(expl)

    # ── What-if simulation ──
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    st.markdown("### What-If Simulation")
    st.caption("Explore how this demo score changes when the usage input is adjusted; this is not a causal estimate.")

    sim_change = st.slider(
        "Simulate usage increase (%)",
        min_value=5, max_value=100, value=30, step=5,
        key="sim_slider",
    )

    if st.button("Run Simulation", key="sim_btn", type="primary"):
        with st.spinner("Running simulation …"):
            try:
                sim = _simulate(v1, v2, v3, float(sim_change))
                before = float(sim["before"])
                after  = float(sim["after"])
                impact = float(sim["impact"])
                score_change = float(
                    sim.get("metadata", {}).get("relative_score_reduction_percent", 0.0)
                )

                sc1, sc2, sc3 = st.columns(3)
                sc1.metric("Risk Before", f"{before*100:.1f}%")
                sc2.metric("Risk After",  f"{after*100:.1f}%",  delta=f"{impact*100:+.1f}%")
                sc3.metric("Relative score reduction", f"{score_change:+.1f}%")

                st.plotly_chart(
                    _before_after_chart(before, after, float(sim_change)),
                    width="stretch",
                    key="sim_chart",
                    alt="Comparison of illustrative demo scores before and after an input change.",
                )

                st.info(
                    f"The illustrative score changed by {impact * 100:+.1f} percentage points "
                    "for this input adjustment. This is not evidence of an intervention effect."
                )

            except Exception as exc:
                st.error(f"Simulation failed: {exc}")


def _render_single_analysis_page() -> None:
    """Main single-customer analysis page."""
    input_column, result_column = st.columns([0.9, 1.7], gap="large")
    with input_column:
        with st.container(border=True):
            v1, v2, v3 = _render_inputs()
            run_clicked = st.button("Analyse this profile", type="primary", width="stretch")

    with result_column:
        if run_clicked:
            st.session_state["state"] = _S.LOADING
            with st.spinner("Checking the profile and preparing the demo explanation…"):
                try:
                    t0 = time.time()
                    result = _analyze(v1, v2, v3)
                    elapsed = time.time() - t0

                    st.session_state["result"] = result
                    st.session_state["result_profile"] = (v1, v2, v3)
                    st.session_state["state"] = _S.SUCCESS
                    st.session_state["error_msg"] = None
                    st.session_state["last_run"] = datetime.now()
                    st.session_state["analyses_done"] += 1

                    st.success(f"Analysis complete in {elapsed:.1f} s")

                except ValueError as exc:
                    st.session_state["state"] = _S.ERROR
                    st.session_state["error_msg"] = str(exc)
                except ConnectionError:
                    st.session_state["state"] = _S.ERROR
                    st.session_state["error_msg"] = (
                        "Cannot reach the backend API. "
                        "It may still be waking up. Wait 30 seconds and try again."
                    )
                except TimeoutError:
                    st.session_state["state"] = _S.ERROR
                    st.session_state["error_msg"] = (
                        "The request timed out. The backend may be busy or unavailable; "
                        "please try again shortly."
                    )
                except Exception as exc:
                    logger.error("Single-profile analysis failed (%s)", type(exc).__name__)
                    st.session_state["state"] = _S.ERROR
                    st.session_state["error_msg"] = (
                        "The analysis could not be completed. Check the API connection and retry."
                    )

        if st.session_state["state"] == _S.ERROR:
            st.error(st.session_state.get("error_msg", "The analysis could not be completed."))

        if st.session_state["state"] == _S.SUCCESS and st.session_state["result"]:
            if st.session_state.get("result_profile") == (v1, v2, v3):
                _render_result(st.session_state["result"], v1, v2, v3)
            else:
                st.warning("The profile changed after this analysis. Run it again to refresh the result.")
        elif st.session_state["state"] != _S.ERROR:
            st.info("Set the profile signals, then analyse to see the illustrative demo score and its limits.")


def _render_batch_results(rdf: pd.DataFrame) -> None:
    """Render a completed batch report without making additional API calls."""
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    st.markdown("### Batch summary")

    high = len(rdf[rdf["Demo score %"] >= 50])
    medium = len(rdf[(rdf["Demo score %"] >= 3) & (rdf["Demo score %"] < 50)])
    low = len(rdf[rdf["Demo score %"] < 3])

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("High demo band", high)
    s2.metric("Medium demo band", medium)
    s3.metric("Low demo band", low)
    s4.metric("Average demo score", f"{rdf['Demo score %'].mean():.1f}%")

    fig = px.histogram(
        rdf, x="Demo score %", nbins=20,
        title="Illustrative demo score distribution",
        color_discrete_sequence=["#b84231"],
    )
    fig.update_layout(
        height=320,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Georgia, Times New Roman, serif", "color": "#1c1917"},
    )
    st.plotly_chart(
        fig, width="stretch", key="batch_hist",
        alt="Histogram of illustrative demo scores across the uploaded sample profiles.",
    )

    st.dataframe(
        rdf.sort_values("Demo score %", ascending=False),
        width="stretch", height=400,
    )
    st.download_button(
        "Download results (CSV)",
        rdf.to_csv(index=False),
        f"churn_demo_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        "text/csv",
    )


def _render_batch_page() -> None:
    """Collect, validate, then explicitly submit a bounded batch of demo profiles."""
    st.markdown("## Batch profile studio")
    st.caption("Upload a bounded CSV, review the disclosure, then choose when to run the analysis.")
    st.warning(
        "Use synthetic or de-identified numeric data only. Submitting sends each profile to the configured API; "
        "when Groq commentary is enabled, profile values and score context are also sent to Groq. "
        "This toy model is not validated for customer decisions."
    )
    st.info(
        "**CSV fields:** `v1`, `v2`, `v3` or `usage_hours`, `support_tickets`, `tenure_months`. "
        "Limits: 2 MB, 20 profiles; usage 0 to 100 hours, tickets 0 to 15 whole numbers, tenure 0 to 60 months."
    )

    sample_csv = "usage_hours,support_tickets,tenure_months\n75,2,36\n15,10,8\n50,5,24"
    st.download_button("Download sample CSV", sample_csv, "sample.csv", "text/csv")

    uploaded = st.file_uploader("Choose a CSV file", type="csv", help="The file is not sent to the API until you select Analyze.")
    submitted = st.button(
        "Validate CSV and analyze",
        type="primary",
        width="stretch",
        disabled=uploaded is None,
    )

    if submitted:
        st.session_state["batch_results"] = None
        st.session_state["batch_errors"] = []
        st.session_state["batch_error"] = None
        st.session_state["batch_filename"] = None

        if uploaded is None:
            st.session_state["batch_error"] = "Choose a CSV file before submitting."
        else:
            try:
                profiles = parse_batch_csv(uploaded.getvalue())
            except ValueError as exc:
                st.session_state["batch_error"] = str(exc)
            else:
                records: list[dict[str, Any]] = []
                failures: list[str] = []
                progress = st.progress(0)
                status = st.empty()
                with st.spinner("Checking profiles and requesting bounded demo results…"):
                    for idx, row in profiles.iterrows():
                        try:
                            result = _analyze(float(row["v1"]), float(row["v2"]), float(row["v3"]))
                            demo = result.get("ds_output", {})
                            records.append({
                                "Customer #": idx + 1,
                                "Usage hrs": round(float(row["v1"]), 1),
                                "Support tkts": int(row["v2"]),
                                "Tenure (mo)": int(row["v3"]),
                                "Demo score %": round(float(demo.get("churn_probability", 0)) * 100, 1),
                                "Risk": demo.get("risk_level", "Unknown"),
                                "Interpretation": demo.get("interpretation", ""),
                            })
                        except Exception as exc:
                            logger.warning("Batch profile %d failed (%s)", idx + 1, type(exc).__name__)
                            failures.append(f"Profile {idx + 1} could not be analyzed. Check the API connection and retry.")

                        progress.progress((idx + 1) / len(profiles))
                        status.text(f"Analyzed {idx + 1} of {len(profiles)} profiles…")
                        if idx + 1 < len(profiles):
                            time.sleep(0.25)

                progress.empty()
                status.empty()
                st.session_state["batch_results"] = records
                st.session_state["batch_errors"] = failures
                st.session_state["batch_filename"] = uploaded.name
                if not records:
                    st.session_state["batch_error"] = "No profiles could be analyzed. Check the API connection and retry."

    if st.session_state.get("batch_error"):
        st.error(st.session_state["batch_error"])

    results = st.session_state.get("batch_results")
    if results:
        st.success(f"Analysis complete · {len(results)} profiles · {st.session_state.get('batch_filename') or 'selected CSV'}")
        failures = st.session_state.get("batch_errors") or []
        if failures:
            st.warning(f"{len(failures)} profile(s) could not be analyzed. No additional requests will run unless you submit the form again.")
        st.caption("Results stay in this Streamlit session. Selecting or downloading files does not repeat API calls.")
        _render_batch_results(pd.DataFrame(results))
    elif not st.session_state.get("batch_error"):
        st.caption("Choose a CSV and select **Validate CSV and analyze**. Uploading a file alone does not start requests.")


def _render_sidebar(v1: float = 0, v2: float = 0, v3: float = 0) -> None:
    with st.sidebar:
        st.markdown("""
<div class="sidebar-brand">
  <svg class="sidebar-brand__mark" viewBox="0 0 48 48" aria-hidden="true" focusable="false">
    <rect x="2" y="2" width="44" height="44" rx="14" fill="#26372d"/>
    <circle cx="24" cy="24" r="15.5" fill="none" stroke="#f7f3ea" stroke-opacity=".42" stroke-width="1.4"/>
    <path d="M10.8 25h7l3.1-6.1 5.2 11.4 3.1-6.2h7.6" fill="none" stroke="#f7f3ea" stroke-linecap="round" stroke-linejoin="round" stroke-width="2.2"/>
    <circle cx="36.8" cy="24.1" r="2.5" fill="#e4a06b"/>
  </svg>
  <div>
    <div class="sidebar-brand__name">Tenureline</div>
    <div class="sidebar-brand__caption">Retention intelligence</div>
  </div>
</div>
""", unsafe_allow_html=True)

        # Live profile insights
        if v1 or v2 or v3:
            try:
                from backend.core.validators import get_profile_insights
                insights = get_profile_insights(v1, v2, v3)
            except Exception:
                logger.exception("Profile insights are unavailable; continuing without sidebar guidance.")
                insights = []
            if insights:
                st.markdown("---")
                st.markdown("**Profile insights:**")
                for tip in insights:
                    display_tip = tip.replace("—", "·").replace("–", "·")
                    st.markdown(
                        '<div class="sidebar-insight">'
                        '<span class="sidebar-insight__marker" aria-hidden="true">●</span>'
                        f'<span>{escape(display_tip)}</span>'
                        '</div>',
                        unsafe_allow_html=True,
                    )

        st.markdown("---")
        st.markdown("""
**How It Works**
1. Enter customer metrics
2. Click Analyse
3. Read the AI strategy
4. Run what-if simulations

**Risk signals to watch:**
- Usage under 20 h/mo: possible disengagement
- More than 7 tickets/mo: possible support friction
- Tenure under 18 mo: active evaluation period
""")

        st.markdown("---")
        analyses = st.session_state.get("analyses_done", 0)
        if analyses > 0:
            st.metric("Analyses this session", analyses)



# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    _init_state()

    # Check backend health once per session (not on every rerun)
    if "backend_ok" not in st.session_state:
        st.session_state["backend_ok"] = _backend_ok()
    backend_ok: bool = st.session_state["backend_ok"]

    # Keep sidebar guidance tied to the same profile values shown in the inputs.
    profile = (
        float(st.session_state.get("profile_usage", 50)),
        float(st.session_state.get("profile_tickets", 5)),
        float(st.session_state.get("profile_tenure", 24)),
    )
    _render_sidebar(*profile)
    _render_header()

    mode_column, status_column = st.columns([1.1, 1.9], vertical_alignment="center")
    with mode_column:
        page = st.radio(
            "Analysis mode",
            ["Single Analysis", "Batch Upload"],
            horizontal=True,
            label_visibility="collapsed",
            key="analysis_mode",
        )
    with status_column:
        if backend_ok:
            st.markdown("<div class='service-state'>Analysis API online · inputs sent only on submit</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='service-state service-state--offline'>Analysis API offline</div>", unsafe_allow_html=True)
            st.button(
                "Retry backend connection",
                key="retry_backend_connection",
                on_click=_refresh_backend_health,
            )

    if page == "Single Analysis":
        _render_single_analysis_page()
    else:
        _render_batch_page()

    st.markdown("""
    <div class="divider"></div>
    <div style='text-align:center;color:#6e675c;font-size:12px;padding-bottom:20px;'>
        Churn Intelligence Platform · FastAPI + Streamlit
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
