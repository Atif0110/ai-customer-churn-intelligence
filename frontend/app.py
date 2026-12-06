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

# ── Page config (must be first Streamlit call) ──────────────────────────────
st.set_page_config(
    page_title="Churn Intelligence",
    page_icon="◉",
    layout="wide",
    initial_sidebar_state="expanded",
)

logger = logging.getLogger(__name__)

# ── CSS ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .block-container { max-width: 1320px; padding-top: 2.5rem; }
    .header-band {
        padding: 2rem 0 1.8rem;
        margin: 0 0 2rem;
        border-top: 1px solid #c9c0b1;
        border-bottom: 1px solid #c9c0b1;
    }
    .header-band .eyebrow {
        display: block;
        margin-bottom: .8rem;
        color: #873b32;
        font: 600 .72rem/1.4 monospace;
        letter-spacing: .14em;
        text-transform: uppercase;
    }
    .header-band h1 {
        margin: 0 0 .75rem;
        color: #20382d;
        font: 500 clamp(2rem, 4vw, 3.1rem)/1.05 Georgia, 'Times New Roman', serif;
        letter-spacing: -.035em;
    }
    .header-band p { max-width: 72ch; margin: 0; color: #4d594e; font-size: 1rem; line-height: 1.7; }
    .divider { margin: 2rem 0; border-top: 1px solid #d9d1c3; }
    .risk-critical, .risk-high, .risk-medium, .risk-low {
        position: relative;
        overflow: hidden;
        padding: 1.1rem 1.3rem;
        border: 1px solid #d9d1c3;
        border-left: 3px solid currentColor;
        border-radius: 0;
        line-height: 1.65;
    }
    .risk-critical { color: #873b32; background: #f5e8e4; }
    .risk-high { color: #89572f; background: #f6eee1; }
    .risk-medium { color: #78602c; background: #f5f0df; }
    .risk-low { color: #41664d; background: #eaf0e7; }
    .driver-pill {
        display: inline-block;
        margin: .2rem .3rem .2rem 0;
        padding: .28rem .6rem;
        border: 1px solid #d2c8b7;
        border-radius: 2px;
        background: #f0eadf;
        color: #34493a;
        font: 500 .78rem/1.4 monospace;
    }
    .action-card { padding: 1rem 1.2rem; border-left: 2px solid #873b32; background: #fffdf8; }
    .action-card strong { color: #20382d; }
    @media (max-width: 680px) {
        .block-container { padding-top: 1.25rem; }
        .header-band { padding: 1.35rem 0; margin-bottom: 1.25rem; }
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
        "state":        _S.IDLE,
        "error_msg":    None,
        "last_run":     None,
        "analyses_done": 0,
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
    if prob >= 0.50: return "#873b32"
    if prob >= 0.03: return "#89672d"
    return "#41664d"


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
        title={"text": "Illustrative demo score", "font": {"size": 14, "color": "#536052", "family": "Georgia"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#9ca3af"},
            "bar":  {"color": _risk_color(prob), "thickness": 0.25},
            "bgcolor": "#fffdf8",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 3], "color": "rgba(65,102,77,.13)"},
                {"range": [3, 50], "color": "rgba(137,103,45,.13)"},
                {"range": [50, 100], "color": "rgba(135,59,50,.13)"},
            ],
            "threshold": {
                "line": {"color": "#873b32", "width": 2},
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
        font={"family": "Georgia, Times New Roman, serif", "color": "#26372d"},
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
        font={"family": "Georgia, Times New Roman, serif", "color": "#26372d"},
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
    st.markdown("### Customer Profile")
    st.caption(
        "Use synthetic values only. The three numeric values are sent to the configured API. "
        "When Groq commentary is enabled, profile values and score context are also sent to Groq."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        v1 = st.slider(
            "Monthly Usage Hours",
            min_value=0, max_value=100, value=50,
            key="profile_usage",
            help="How many hours per month does this customer actively use the product?",
        )
        st.caption("0 = no engagement · 100 = power user")
    with c2:
        v2 = st.slider(
            "Support Tickets / Month",
            min_value=0, max_value=15, value=5,
            key="profile_tickets",
            help="Average number of support tickets raised each month.",
        )
        st.caption("0 = self-sufficient · 15 = constant friction")
    with c3:
        v3 = st.slider(
            "Tenure (months)",
            min_value=0, max_value=60, value=24,
            key="profile_tenure",
            help="How many months has this customer been with you?",
        )
        st.caption("0 = brand new · 60 = 5-year loyal customer")

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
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
        f'<strong>{risk} Demo Band — {prob*100:.1f}% illustrative score</strong>'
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
    v1, v2, v3 = _render_inputs()

    run_col, _ = st.columns([1, 3])
    with run_col:
        run_clicked = st.button("Analyse This Customer", type="primary", width="stretch")

    if run_clicked:
        st.session_state["state"] = _S.LOADING
        with st.spinner("Thinking … this usually takes 5–10 seconds …"):
            try:
                t0 = time.time()
                result = _analyze(v1, v2, v3)
                elapsed = time.time() - t0

                st.session_state["result"]        = result
                st.session_state["state"]         = _S.SUCCESS
                st.session_state["error_msg"]     = None
                st.session_state["last_run"]      = datetime.now()
                st.session_state["analyses_done"] += 1

                st.success(f"Analysis complete in {elapsed:.1f} s")

            except ValueError as exc:
                st.session_state["state"]     = _S.ERROR
                st.session_state["error_msg"] = str(exc)
            except ConnectionError:
                st.session_state["state"]     = _S.ERROR
                st.session_state["error_msg"] = (
                    "Cannot reach the backend API. "
                    "It may still be waking up — wait 30 seconds and try again."
                )
            except TimeoutError:
                st.session_state["state"]     = _S.ERROR
                st.session_state["error_msg"] = (
                    "The request timed out. The backend may be busy or unavailable; "
                    "please try again shortly."
                )
            except Exception as exc:
                st.session_state["state"]     = _S.ERROR
                st.session_state["error_msg"] = str(exc)

    # ── Show error if any ──
    if st.session_state["state"] == _S.ERROR:
        err = st.session_state.get("error_msg", "Unknown error")
        st.error(err)

    # ── Show result ──
    if st.session_state["state"] == _S.SUCCESS and st.session_state["result"]:
        _render_result(st.session_state["result"], v1, v2, v3)


def _render_batch_page() -> None:
    """Batch CSV upload page."""
    st.markdown("## Batch Analysis")
    st.markdown("Upload at most 2 MB containing up to 20 rows. Each row can trigger an explanation request.")
    st.warning(
        "Use synthetic or de-identified numeric data only. Each row is sent to the configured API; "
        "when Groq commentary is enabled, profile values and score context are also sent to Groq. "
        "The demo model is not validated for customer decisions."
    )

    st.info(
        "**CSV format:** columns must be named `v1`, `v2`, `v3` "
        "(or `usage_hours`, `support_tickets`, `tenure_months`)."
    )

    sample_csv = "usage_hours,support_tickets,tenure_months\n75,2,36\n15,10,8\n50,5,24"
    st.download_button("Download sample CSV", sample_csv, "sample.csv", "text/csv")

    uploaded = st.file_uploader("Choose your CSV file", type="csv")
    if uploaded is None:
        return
    if uploaded.size > 2 * 1024 * 1024:
        st.error("CSV is larger than the 2 MB limit.")
        return

    try:
        df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read CSV: {exc}")
        return

    # Normalise column names
    col_map = {
        "usage_hours": "v1", "usage": "v1",
        "support_tickets": "v2", "tickets": "v2",
        "tenure_months": "v3", "tenure": "v3",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

    missing = {"v1", "v2", "v3"} - set(df.columns)
    if missing:
        st.error(f"CSV is missing columns: {', '.join(missing)}")
        return

    if len(df) == 0:
        st.error("CSV contains no profile rows.")
        return
    if len(df) > 20:
        st.error("CSV contains more than the 20 row limit.")
        return

    st.success(f"Loaded {len(df)} demo profiles")

    progress = st.progress(0)
    status   = st.empty()
    results  = []

    for idx, row in df.iterrows():
        try:
            res = _analyze(float(row["v1"]), float(row["v2"]), float(row["v3"]))
            ds  = res.get("ds_output", {})
            results.append({
                "Customer #":    idx + 1,
                "Usage hrs":     round(float(row["v1"]), 1),
                "Support tkts":  int(round(float(row["v2"]))),
                "Tenure (mo)":   int(round(float(row["v3"]))),
                "Demo score %":  round(float(ds.get("churn_probability", 0)) * 100, 1),
                "Risk":          ds.get("risk_level", "Unknown"),
                "Interpretation": ds.get("interpretation", ""),
            })
        except Exception as exc:
            status.warning(f"Row {idx+1} failed: {exc}")

        progress.progress((idx + 1) / len(df))
        status.text(f"Processing customer {idx+1} of {len(df)} …")
        time.sleep(0.25)   # gentle rate limiting

    progress.empty()
    status.empty()

    if not results:
        st.error("No valid records could be processed.")
        return

    rdf = pd.DataFrame(results)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    st.markdown("### Summary")

    high   = len(rdf[rdf["Demo score %"] >= 50])
    medium = len(rdf[(rdf["Demo score %"] >= 3) & (rdf["Demo score %"] < 50)])
    low    = len(rdf[rdf["Demo score %"] < 3])

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("High Risk",   high)
    s2.metric("Medium Risk", medium)
    s3.metric("Low Risk",    low)
    s4.metric("Avg demo score", f"{rdf['Demo score %'].mean():.1f}%")

    fig = px.histogram(
        rdf, x="Demo score %", nbins=20,
        title="Illustrative demo score distribution",
        color_discrete_sequence=["#873b32"],
    )
    fig.update_layout(height=300, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                       font={"family": "Georgia, Times New Roman, serif", "color": "#26372d"})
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
        f"churn_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        "text/csv",
    )


def _render_sidebar(backend_online: bool, v1: float = 0, v2: float = 0, v3: float = 0) -> str:
    with st.sidebar:
        st.markdown("## Navigation")
        page = st.radio(
            "Select mode",
            ["Single Analysis", "Batch Upload"],
            label_visibility="collapsed",
        )

        st.markdown("---")

        # Backend status
        if backend_online:
            st.success("Backend: online")
        else:
            st.warning(
                "Backend offline.\n\n"
                "Check the API URL and service status, then try again."
            )
            st.button(
                "Retry backend connection",
                key="retry_backend_connection",
                width="stretch",
                on_click=_refresh_backend_health,
            )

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
                    st.markdown(f"- {tip}")

        st.markdown("---")
        st.markdown("""
**How It Works**
1. Enter customer metrics
2. Click Analyse
3. Read the AI strategy
4. Run what-if simulations

**Risk signals to watch:**
- Usage < 20 h/mo → disengagement
- Tickets > 7/mo → friction
- Tenure < 18 mo → evaluation window
""")

        st.markdown("---")
        analyses = st.session_state.get("analyses_done", 0)
        if analyses > 0:
            st.metric("Analyses this session", analyses)

    return page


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
    page = _render_sidebar(backend_ok, *profile)

    _render_header()

    if page == "Single Analysis":
        _render_single_analysis_page()
    else:
        _render_batch_page()

    st.markdown("""
    <div class="divider"></div>
    <div style='text-align:center;color:#657064;font-size:12px;padding-bottom:20px;'>
        Churn Intelligence Platform · FastAPI + Streamlit
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
