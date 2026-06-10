import os
import sys
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, os.path.dirname(__file__))

from src.bandit.linucb import LinUCBBandit
from src.data.simulator import SEODataSimulator, EVENTS, N_WEEKS
from src.analytics.anomaly_detector import detect_anomalies
from src.agent.tools import initialize_tools
from src.agent.agent import (
    create_brief_agent, create_investigation_agent, create_opportunity_agent,
    build_brief_prompt, build_investigation_prompt, build_opportunity_prompt,
)

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SEO Intelligence Platform · Expedia Group",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Brand CSS ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  [data-testid="stAppViewContainer"] { background: #f0f2f6; }
  [data-testid="stSidebar"] { background: #003580; }
  [data-testid="stSidebar"] * { color: #ffffff !important; }
  [data-testid="stSidebar"] input,
  [data-testid="stSidebar"] select { color: #000 !important; }
  [data-testid="stSidebar"] .stSelectbox label,
  [data-testid="stSidebar"] .stSlider label { color: #FFC72C !important; font-weight: 600 !important; }

  .kpi-card {
    background: white; border-radius: 10px; padding: 16px 20px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.08); border-left: 4px solid #FFC72C;
  }
  .kpi-label { font-size: 0.75rem; color: #888; font-weight: 700;
                text-transform: uppercase; letter-spacing: .06em; }
  .kpi-value { font-size: 1.7rem; font-weight: 700; color: #003580; margin-top: 2px; }
  .kpi-delta-pos { font-size: 0.82rem; color: #27ae60; margin-top: 2px; font-weight: 600; }
  .kpi-delta-neg { font-size: 0.82rem; color: #e74c3c; margin-top: 2px; font-weight: 600; }

  .alert-critical { background:#fdf0f0; border-left:4px solid #e74c3c;
                    border-radius:6px; padding:10px 14px; margin-bottom:8px; }
  .alert-high     { background:#fff8f0; border-left:4px solid #f39c12;
                    border-radius:6px; padding:10px 14px; margin-bottom:8px; }
  .alert-medium   { background:#fffff0; border-left:4px solid #f1c40f;
                    border-radius:6px; padding:10px 14px; margin-bottom:8px; }

  .brief-box {
    background: white; border-radius: 10px; padding: 24px 28px;
    box-shadow: 0 1px 6px rgba(0,0,0,0.08); border-top: 3px solid #FFC72C;
    white-space: pre-wrap; font-family: inherit; line-height: 1.6;
  }
  .event-badge {
    display:inline-block; padding:4px 12px; border-radius:20px;
    font-size:0.78rem; font-weight:700; margin-right:6px;
  }
  .badge-hcu  { background:#fdecea; color:#c0392b; }
  .badge-aeo  { background:#f3e8fd; color:#7d3c98; }
  .bandit-badge {
    display:inline-block; background:#003580; color:#FFC72C !important;
    font-weight:700; padding:6px 16px; border-radius:20px; font-size:0.9rem;
  }
  h1,h2,h3 { color: #003580; }
  .stTabs [data-baseweb="tab-list"] { gap:6px; }
  .stTabs [data-baseweb="tab"] {
    background:white; border-radius:8px 8px 0 0;
    padding:8px 20px; font-weight:600; color:#003580;
  }
  .stTabs [aria-selected="true"] { background:#FFC72C !important; color:#003580 !important; }
</style>
""", unsafe_allow_html=True)

CONTEXT_DIM = 7
WARMUP_ROUNDS = 30
_EXPEDIA_BLUE = "#003580"
_EXPEDIA_YELLOW = "#FFC72C"


# ── Helpers ────────────────────────────────────────────────────────────────────

def kpi_card(label: str, value: str, delta_pct: float, invert: bool = False) -> str:
    good = delta_pct >= 0 if not invert else delta_pct <= 0
    cls = "kpi-delta-pos" if good else "kpi-delta-neg"
    arrow = "▲" if delta_pct >= 0 else "▼"
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="{cls}">{arrow} {abs(delta_pct):.1%} WoW</div>'
        f'</div>'
    )


def run_agent_stream(agent_graph, prompt: str, steps_container):
    brief = ""
    for event in agent_graph.stream({"messages": [("human", prompt)]}):
        if "tools" in event:
            for msg in event["tools"]["messages"]:
                with steps_container.expander(f"🔧 `{msg.name}`", expanded=False):
                    st.code(msg.content, language=None)
        elif "agent" in event:
            content = event["agent"]["messages"][-1].content
            if content:
                brief = content
    return brief


def event_annotation(fig: go.Figure, week_labels: list):
    # add_vline fails on categorical (string) axes — use add_shape + add_annotation instead
    for week, evt in EVENTS.items():
        if week < len(week_labels):
            fig.add_shape(
                type="line",
                x0=week_labels[week], x1=week_labels[week],
                y0=0, y1=1, yref="paper",
                line=dict(dash="dash", color=evt["color"], width=1.5),
            )
            fig.add_annotation(
                x=week_labels[week], y=1.04, yref="paper",
                text=evt["short"], showarrow=False,
                font=dict(color=evt["color"], size=11),
                yanchor="bottom",
            )
    return fig


# ── Session init ───────────────────────────────────────────────────────────────

def init_session():
    if "initialized" not in st.session_state:
        simulator = SEODataSimulator()
        pages = simulator.get_pages()
        initialize_tools(simulator)

        bandit = LinUCBBandit(
            arms=simulator.get_actions(),
            context_dim=CONTEXT_DIM,
            alpha=st.session_state.get("alpha", 1.2),
        )
        rng = np.random.default_rng(0)
        for i in range(WARMUP_ROUNDS):
            page = pages[i % len(pages)]
            ctx = simulator.encode_context(page)
            arm_idx, action = bandit.select_arm(ctx)
            reward = simulator.simulate_reward(page, action)
            bandit.update(arm_idx, ctx, reward)

        st.session_state.simulator = simulator
        st.session_state.pages = pages
        st.session_state.history = simulator.get_history()
        st.session_state.bandit = bandit
        st.session_state.analysis_log = []
        st.session_state.initialized = True


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ✈️ SEO Intelligence\n**Expedia Group**")
    st.markdown("---")
    model = st.selectbox("Model", ["gpt-4o-mini", "gpt-4o"], index=0)
    alpha = st.slider("Bandit α (exploration)", 0.5, 3.0, 1.2, 0.1,
                      help="Higher α = more exploration of uncertain arms")
    st.markdown("---")
    st.markdown("**System Architecture**")
    st.markdown(
        "**Data layer** — 13-week Search Console–style time series with two simulated "
        "algorithm updates (HCU · AEO).\n\n"
        "**Analytics layer** — Rolling z-score anomaly detection flags statistical deviations "
        "against a 4-week baseline.\n\n"
        "**Agent layer** — Three specialised LangGraph ReAct agents: Weekly Brief, "
        "Anomaly Investigator, Opportunity Scout.\n\n"
        "**Optimisation layer** — LinUCB contextual bandit learns which SEO intervention "
        "maximises reward for each page context."
    )
    st.markdown("---")
    st.markdown(
        '<span class="event-badge badge-hcu">HCU wk 5</span>'
        '<span class="event-badge badge-aeo">AEO wk 10</span>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    if st.button("🔄 Reset Session", width='stretch'):
        for key in ["initialized", "simulator", "pages", "history", "bandit", "analysis_log"]:
            st.session_state.pop(key, None)
        st.rerun()

st.session_state["alpha"] = alpha
api_key = os.getenv("OPENAI_API_KEY", "")

init_session()
initialize_tools(st.session_state.simulator)  # re-sync on hot-reload

simulator: SEODataSimulator = st.session_state.simulator
pages = st.session_state.pages
history: pd.DataFrame = st.session_state.history
bandit: LinUCBBandit = st.session_state.bandit
week_labels = simulator.get_week_labels()
anomalies = detect_anomalies(history)

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown(
    "<h1 style='margin-bottom:2px'>SEO Performance Intelligence Platform</h1>"
    "<p style='color:#666;margin-top:0'>Automated Analytics · Anomaly Detection · Agentic AI · Contextual Bandits  ·  Expedia Group</p>",
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📋 Weekly Brief",
    "🚨 Anomaly Radar",
    "🎯 Opportunity Scout",
    "📈 Trend Explorer",
    "🧠 Adaptive Decisions",
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Weekly Brief
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("### Portfolio Health — Current Week")

    cur_wk = history["week"].max()
    prev_wk = cur_wk - 1
    curr = history[history["week"] == cur_wk]
    prev = history[history["week"] == prev_wk]

    tc_c = int(curr["clicks"].sum());      tc_p = int(prev["clicks"].sum())
    ti_c = int(curr["impressions"].sum()); ti_p = int(prev["impressions"].sum())
    ctr_c = tc_c / max(1, ti_c);          ctr_p = tc_p / max(1, ti_p)
    ap_c  = float(curr["position"].mean()); ap_p = float(prev["position"].mean())

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(kpi_card("Total Clicks", f"{tc_c:,}", (tc_c - tc_p) / max(1, tc_p)), unsafe_allow_html=True)
    with col2:
        st.markdown(kpi_card("Total Impressions", f"{ti_c / 1e6:.2f}M", (ti_c - ti_p) / max(1, ti_p)), unsafe_allow_html=True)
    with col3:
        st.markdown(kpi_card("Avg CTR", f"{ctr_c:.2%}", (ctr_c - ctr_p) / max(0.0001, ctr_p)), unsafe_allow_html=True)
    with col4:
        st.markdown(kpi_card("Avg Position", f"{ap_c:.1f}", (ap_c - ap_p) / max(0.1, ap_p), invert=True), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Winners / Losers bar ──────────────────────────────────────────────────
    changes = []
    for url in curr["url"].unique():
        c = int(curr[curr["url"] == url]["clicks"].iloc[0])
        p_row = prev[prev["url"] == url]
        if not p_row.empty:
            p = int(p_row["clicks"].iloc[0])
            changes.append({"url": url.split("/")[-1], "full_url": url,
                             "clicks": c, "change_pct": (c - p) / max(1, p)})

    df_chg = pd.DataFrame(changes).sort_values("change_pct")
    colors = [_EXPEDIA_BLUE if x >= 0 else "#e74c3c" for x in df_chg["change_pct"]]

    fig_chg = go.Figure(go.Bar(
        y=df_chg["url"], x=df_chg["change_pct"],
        orientation="h", marker_color=colors,
        text=[f"{v:+.1%}" for v in df_chg["change_pct"]],
        textposition="outside",
        hovertext=df_chg["full_url"],
    ))
    fig_chg.update_layout(
        title="Week-over-Week Click Change by Page",
        title_font_color=_EXPEDIA_BLUE,
        height=400, plot_bgcolor="white", paper_bgcolor="white",
        xaxis=dict(title="WoW Click Change", tickformat=".0%", gridcolor="#eee"),
        yaxis=dict(title=""),
        margin=dict(l=10, r=60, t=40, b=10),
    )
    fig_chg.add_vline(x=0, line_color="#ccc", line_width=1)
    st.plotly_chart(fig_chg, width='stretch')

    # ── Anomaly summary row ───────────────────────────────────────────────────
    crit_count = sum(1 for a in anomalies if a.severity == "CRITICAL")
    high_count = sum(1 for a in anomalies if a.severity == "HIGH")
    med_count  = sum(1 for a in anomalies if a.severity == "MEDIUM")

    ac1, ac2, ac3, ac4 = st.columns(4)
    ac1.metric("Total Anomalies", len(anomalies))
    ac2.metric("🔴 Critical", crit_count)
    ac3.metric("🟠 High", high_count)
    ac4.metric("🟡 Medium", med_count)

    st.markdown("---")
    st.markdown("### Automated Weekly Brief")
    st.caption("Agent uses 5 tools across the full 15-page portfolio to write the VP-ready Monday brief.")

    if not api_key:
        st.error("OPENAI_API_KEY not found — set it in your .env file to run the agent.")
    else:
        col_btn, col_note = st.columns([1, 3])
        with col_btn:
            brief_btn = st.button("📝 Generate Weekly Brief", type="primary", width='stretch')
        with col_note:
            st.caption(f"Model: **{model}** · {len(pages)} pages · {len(anomalies)} anomalies detected")

        if brief_btn or "weekly_brief" in st.session_state:
            if brief_btn:
                steps = st.container()
                with st.spinner("Agent is gathering data and writing the brief…"):
                    agent = create_brief_agent(api_key, model)
                    brief_text = run_agent_stream(agent, build_brief_prompt(), steps)
                st.session_state["weekly_brief"] = brief_text

            if "weekly_brief" in st.session_state:
                st.markdown(
                    f'<div class="brief-box">{st.session_state["weekly_brief"]}</div>',
                    unsafe_allow_html=True,
                )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Anomaly Radar
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### Statistical Anomaly Radar")
    st.caption(
        "Z-score detection against a 4-week rolling baseline. "
        "Threshold: |z| ≥ 2.0σ.  Severity: CRITICAL > 3.0σ · HIGH > 2.5σ · MEDIUM ≥ 2.0σ."
    )

    if not anomalies:
        st.success("No anomalies detected this week — all metrics within 2σ of baseline.")
    else:
        _sev_color = {"CRITICAL": "#e74c3c", "HIGH": "#f39c12", "MEDIUM": "#f1c40f"}
        _sev_cls   = {"CRITICAL": "alert-critical", "HIGH": "alert-high", "MEDIUM": "alert-medium"}
        _metric_icon = {"clicks": "🖱", "ctr": "📉", "position": "📍", "impressions": "👁"}

        alert_labels = []
        for a in anomalies:
            icon = _metric_icon.get(a.metric, "•")
            alert_labels.append(
                f"[{a.severity}] {icon} {a.url}  ·  {a.metric.upper()}  {a.pct_change:+.0%}"
            )

        sel_idx = st.selectbox(
            "Select anomaly to investigate",
            range(len(anomalies)),
            format_func=lambda i: alert_labels[i],
        )
        selected_alert = anomalies[sel_idx]

        # Render all anomaly cards
        for a in anomalies:
            st.markdown(
                f'<div class="{_sev_cls[a.severity]}">'
                f'<strong>{a.severity}</strong> &nbsp;|&nbsp; {_metric_icon.get(a.metric,"•")} '
                f'<code>{a.url}</code> &nbsp;·&nbsp; {a.description}'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.markdown("---")

        col_chart, col_invest = st.columns([2, 1])

        with col_chart:
            page_hist = history[history["url"] == selected_alert.url].sort_values("week")
            metric = selected_alert.metric
            metric_label = {"clicks": "Clicks", "ctr": "CTR (%)", "position": "Avg Position",
                            "impressions": "Impressions"}[metric]

            y_vals = page_hist[metric].tolist()
            if metric == "ctr":
                y_vals = [v * 100 for v in y_vals]

            fig_a = go.Figure()
            fig_a.add_trace(go.Scatter(
                x=page_hist["week_label"], y=y_vals,
                mode="lines+markers", name=metric_label,
                line=dict(color=_EXPEDIA_BLUE, width=2),
                marker=dict(size=7),
            ))
            # Highlight anomalous week
            cur_label = page_hist.iloc[-1]["week_label"]
            cur_y = y_vals[-1]
            fig_a.add_trace(go.Scatter(
                x=[cur_label], y=[cur_y],
                mode="markers", marker=dict(color="#e74c3c", size=14, symbol="x"),
                name="Anomaly",
            ))
            # Baseline band
            bl_vals = y_vals[-5:-1]
            if bl_vals:
                bl_mean = np.mean(bl_vals)
                bl_std  = np.std(bl_vals)
                bl_hi = [bl_mean + 2 * bl_std] * len(y_vals)
                bl_lo = [max(0, bl_mean - 2 * bl_std)] * len(y_vals)
                fig_a.add_trace(go.Scatter(
                    x=page_hist["week_label"].tolist() + page_hist["week_label"].tolist()[::-1],
                    y=bl_hi + bl_lo[::-1],
                    fill="toself", fillcolor="rgba(0,53,128,0.07)", line=dict(color="rgba(0,0,0,0)"),
                    name="±2σ baseline band", showlegend=True,
                ))

            event_annotation(fig_a, week_labels)
            fig_a.update_layout(
                title=f"{selected_alert.url} — {metric_label} (13-week history)",
                title_font_color=_EXPEDIA_BLUE,
                plot_bgcolor="white", paper_bgcolor="white",
                xaxis=dict(gridcolor="#eee"),
                yaxis=dict(title=metric_label, gridcolor="#eee"),
                height=320,
                legend=dict(orientation="h", y=-0.2),
            )
            st.plotly_chart(fig_a, width='stretch')

        with col_invest:
            st.markdown(f"**Selected Alert**")
            st.markdown(
                f'<div class="{_sev_cls[selected_alert.severity]}">'
                f'<strong>{selected_alert.severity}</strong><br>'
                f'<code>{selected_alert.url}</code><br>'
                f'{selected_alert.description}'
                f'</div>',
                unsafe_allow_html=True,
            )
            st.markdown(f"Z-score: **{selected_alert.z_score:+.2f}σ**")
            st.markdown(
                f"Baseline: **{selected_alert.baseline_value:.4g}** → "
                f"Current: **{selected_alert.current_value:.4g}**"
            )

            if not api_key:
                st.warning("Set OPENAI_API_KEY to enable AI investigation.")
            else:
                if st.button("🔍 Investigate with AI", type="primary", width='stretch'):
                    steps2 = st.container()
                    with st.spinner("Diagnosing root cause…"):
                        inv_agent = create_investigation_agent(api_key, model)
                        inv_text = run_agent_stream(
                            inv_agent,
                            build_investigation_prompt(selected_alert.url, selected_alert.description),
                            steps2,
                        )
                    st.session_state[f"inv_{sel_idx}"] = inv_text

                if f"inv_{sel_idx}" in st.session_state:
                    st.markdown("---")
                    st.markdown("**Root Cause Analysis**")
                    st.markdown(
                        f'<div class="brief-box" style="font-size:0.88rem">'
                        f'{st.session_state[f"inv_{sel_idx}"]}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Opportunity Scout
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### Opportunity Scout")
    st.caption(
        "Composite 0–100 score: ranking gap (50 pts) · CTR gap vs position benchmark (30 pts) · "
        "impression volume demand signal (20 pts)."
    )

    # Compute scores for all pages
    opp_rows = []
    for page in pages:
        pos_score    = min(50, max(0, (page.position - 1) * 3.5))
        ctr_gap      = max(0.0, 0.096 - page.ctr)
        ctr_score    = min(30, ctr_gap * page.impressions / 5_000)
        volume_score = min(20, np.log1p(page.impressions) / 15.0 * 20)
        score        = pos_score + ctr_score + volume_score
        pot_ctr      = min(page.ctr * 2.5, 0.15)
        delta        = max(0, int(page.impressions * pot_ctr) - page.clicks)
        aeo_eligible = page.query_intent == "informational"
        opp_rows.append({
            "URL":        page.url,
            "Type":       page.page_type.replace("_", " ").title(),
            "Intent":     page.query_intent.title(),
            "Position":   page.position,
            "CTR":        round(page.ctr * 100, 2),
            "Impressions": page.impressions,
            "Score":      round(score, 0),
            "Est. +Clicks/mo": delta,
            "AEO?":       "✅" if aeo_eligible else "—",
        })

    df_opp = pd.DataFrame(opp_rows).sort_values("Score", ascending=False)

    col_chart3, col_table3 = st.columns([1, 1])

    with col_chart3:
        fig_opp = px.bar(
            df_opp.head(10), x="Score", y=df_opp.head(10)["URL"].str.split("/").str[-1],
            orientation="h", color="Score",
            color_continuous_scale=[[0, "#d0d8e8"], [1, _EXPEDIA_BLUE]],
            title="Opportunity Score — Top 10 Pages",
            text="Score",
        )
        fig_opp.update_traces(textposition="outside")
        fig_opp.update_layout(
            height=400, plot_bgcolor="white", paper_bgcolor="white",
            title_font_color=_EXPEDIA_BLUE,
            xaxis=dict(title="Score (0–100)", gridcolor="#eee", range=[0, 110]),
            yaxis=dict(title=""),
            coloraxis_showscale=False,
            margin=dict(l=10, r=60, t=40, b=10),
        )
        st.plotly_chart(fig_opp, width='stretch')

    with col_table3:
        def color_score(val):
            if val > 60: return "background-color:#d4edda"
            if val > 30: return "background-color:#fff3cd"
            return "background-color:#f8d7da"

        styled = (
            df_opp.style
            .map(color_score, subset=["Score"])
            .format({"CTR": "{:.2f}%", "Impressions": "{:,}", "Est. +Clicks/mo": "{:,}"})
        )
        st.dataframe(styled, width='stretch', height=380)

    st.markdown("---")
    st.markdown("### AI Opportunity Scan")
    st.caption("Agent investigates the full portfolio, scores each page, and produces a prioritised action plan.")

    if not api_key:
        st.error("OPENAI_API_KEY not found — set it in .env to run the agent.")
    else:
        scout_btn = st.button("🎯 Scout Opportunities with AI", type="primary")
        if scout_btn or "scout_output" in st.session_state:
            if scout_btn:
                steps3 = st.container()
                with st.spinner("Scanning portfolio for opportunities…"):
                    scout_agent = create_opportunity_agent(api_key, model)
                    scout_text = run_agent_stream(scout_agent, build_opportunity_prompt(), steps3)
                st.session_state["scout_output"] = scout_text

            if "scout_output" in st.session_state:
                st.markdown(
                    f'<div class="brief-box">{st.session_state["scout_output"]}</div>',
                    unsafe_allow_html=True,
                )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — Trend Explorer
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("### 13-Week Trend Explorer")
    st.caption(
        "Vertical dashed lines mark algorithm update events. "
        "HCU (week 5) impacted commercial pages. AEO (week 10) reduced CTR on informational guides."
    )

    page_labels4 = [f"{p.url}  ({p.query_intent})" for p in pages]
    sel4 = st.selectbox("Select page", range(len(pages)), format_func=lambda i: page_labels4[i], key="trend_page")
    sel_page4 = pages[sel4]
    page_hist4 = history[history["url"] == sel_page4.url].sort_values("week")

    metric_sel = st.radio("Metric", ["Clicks", "CTR (%)", "Position", "Impressions"], horizontal=True, key="trend_metric")
    metric_col = {"Clicks": "clicks", "CTR (%)": "ctr", "Position": "position", "Impressions": "impressions"}[metric_sel]

    y4 = page_hist4[metric_col].tolist()
    if metric_col == "ctr":
        y4 = [v * 100 for v in y4]

    fig4 = go.Figure()
    fig4.add_trace(go.Scatter(
        x=page_hist4["week_label"], y=y4,
        mode="lines+markers", name=metric_sel,
        line=dict(color=_EXPEDIA_BLUE, width=2.5),
        marker=dict(size=8),
        fill="tozeroy", fillcolor="rgba(0,53,128,0.07)",
    ))
    event_annotation(fig4, week_labels)
    fig4.update_layout(
        title=f"{sel_page4.url} — {metric_sel}",
        title_font_color=_EXPEDIA_BLUE,
        plot_bgcolor="white", paper_bgcolor="white",
        height=340,
        xaxis=dict(title="Week", gridcolor="#eee"),
        yaxis=dict(title=metric_sel, gridcolor="#eee"),
        margin=dict(t=50),
    )
    st.plotly_chart(fig4, width='stretch')

    # WoW cards for selected page
    cur_row4  = page_hist4.iloc[-1]
    prev_row4 = page_hist4.iloc[-2]
    st.markdown("**Current Week vs Previous Week**")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Clicks",      f"{int(cur_row4['clicks']):,}",
              delta=f"{int(cur_row4['clicks'] - prev_row4['clicks']):+,}")
    m2.metric("CTR",         f"{cur_row4['ctr']:.2%}",
              delta=f"{(cur_row4['ctr'] - prev_row4['ctr']):.3%}")
    m3.metric("Position",    f"{cur_row4['position']:.1f}",
              delta=f"{(cur_row4['position'] - prev_row4['position']):+.1f}",
              delta_color="inverse")
    m4.metric("Impressions", f"{int(cur_row4['impressions']):,}",
              delta=f"{int(cur_row4['impressions'] - prev_row4['impressions']):+,}")

    st.markdown("---")
    # Portfolio heatmap: position by page over time
    st.markdown("**Portfolio Position Heatmap (all pages, 13 weeks)**")
    pivot = history.pivot(index="url", columns="week_label", values="position")
    pivot.index = [u.split("/")[-1] for u in pivot.index]

    fig_heat = go.Figure(go.Heatmap(
        z=pivot.values,
        x=pivot.columns.tolist(),
        y=pivot.index.tolist(),
        colorscale=[[0, "#d4edda"], [0.3, _EXPEDIA_YELLOW], [1, "#e74c3c"]],
        zmin=1, zmax=18,
        text=pivot.values.round(1),
        texttemplate="%{text}",
        textfont=dict(size=9),
        colorbar=dict(title="Position"),
    ))
    fig_heat.update_layout(
        title="Average Position by Page and Week (green = top rank, red = low rank)",
        title_font_color=_EXPEDIA_BLUE,
        height=420, plot_bgcolor="white", paper_bgcolor="white",
        xaxis=dict(title=""),
        yaxis=dict(title=""),
        margin=dict(t=50, b=10),
    )
    st.plotly_chart(fig_heat, width='stretch')


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — Adaptive Decisions (LinUCB Bandit)
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown("### Adaptive SEO Decision Engine")
    st.caption(
        "A LinUCB contextual bandit learns which intervention maximises reward for each page context. "
        "Context vector: 7 features (position, CTR, log-impressions, page type, query intent, below-fold flag, low-CTR flag)."
    )

    col_left5, col_right5 = st.columns([1, 2])

    with col_left5:
        page_labels5 = [f"{p.url}  ({p.query})" for p in pages]
        sel5 = st.selectbox("Select page", range(len(pages)), format_func=lambda i: page_labels5[i], key="bandit_page")
        sel_page5 = pages[sel5]

        ctx5 = simulator.encode_context(sel_page5)
        arm_idx5, rec_action5 = bandit.select_arm(ctx5)
        ucb_scores5 = bandit.get_ucb_scores(ctx5)

        st.markdown("**Page Context Vector**")
        feat_names = ["Position (norm)", "CTR ×10", "Log-impressions", "Page type", "Intent", "Below fold", "Low CTR"]
        for name, val in zip(feat_names, ctx5):
            st.markdown(f"  `{name}`: **{val:.3f}**")

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**Bandit Recommendation**")
        st.markdown(
            f'<div class="bandit-badge">⚡ {simulator.action_label(rec_action5)}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<small style='color:#666'>{simulator.action_description(rec_action5)}</small>",
            unsafe_allow_html=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)
        ucb_df5 = pd.DataFrame({
            "Action": [simulator.action_label(a) for a in simulator.get_actions()],
            "UCB Score": [ucb_scores5[a] for a in simulator.get_actions()],
        }).sort_values("UCB Score", ascending=True)

        fig_ucb5 = go.Figure(go.Bar(
            x=ucb_df5["UCB Score"], y=ucb_df5["Action"],
            orientation="h",
            marker_color=[_EXPEDIA_YELLOW if simulator.action_label(rec_action5) == a else "#d0d8e8"
                          for a in ucb_df5["Action"]],
        ))
        fig_ucb5.update_layout(
            title="UCB Scores",
            title_font_size=12, title_font_color=_EXPEDIA_BLUE,
            height=240, plot_bgcolor="white", paper_bgcolor="white",
            margin=dict(l=0, r=0, t=30, b=0),
            xaxis=dict(gridcolor="#eee"),
        )
        st.plotly_chart(fig_ucb5, width='stretch')

        run_btn5 = st.button("🚀 Run Agent Analysis", type="primary", width='stretch',
                             disabled=not api_key)

    with col_right5:
        st.markdown("### Agent Analysis")

        if run_btn5:
            from src.agent.agent import build_investigation_prompt as _bip
            prompt5 = _bip(
                url=sel_page5.url,
                anomaly_description=(
                    f"Bandit recommends '{simulator.action_label(rec_action5)}' "
                    f"({simulator.action_description(rec_action5)}) "
                    f"for this page at position {sel_page5.position:.1f} with CTR {sel_page5.ctr:.2%}. "
                    "Validate this recommendation with data and produce an optimisation brief."
                ),
            )
            steps5 = st.container()
            with st.spinner("Agent is reasoning…"):
                agent5 = create_investigation_agent(api_key, model)
                brief5 = run_agent_stream(agent5, prompt5, steps5)

            st.markdown("---")
            st.markdown("**Optimisation Brief**")
            st.markdown(f'<div class="brief-box">{brief5}</div>', unsafe_allow_html=True)

            reward5 = simulator.simulate_reward(sel_page5, rec_action5)
            bandit.update(arm_idx5, ctx5, reward5)
            st.session_state.analysis_log.append({
                "url": sel_page5.url, "action": rec_action5, "reward": reward5,
            })

            rc1, rc2, rc3 = st.columns(3)
            rc1.metric("Reward Signal", f"{reward5:.3f}", help="Fed back to bandit to update arm weights")
            rc2.metric("Bandit Round",  bandit.round)
            rc3.metric("Total Analyses", len(st.session_state.analysis_log))

        elif not api_key:
            st.info("Set OPENAI_API_KEY in .env to run agent analysis.")
        elif st.session_state.analysis_log:
            last = st.session_state.analysis_log[-1]
            st.info(f"Last analysis: **{last['url']}** → {simulator.action_label(last['action'])} (reward: {last['reward']:.3f})")
        else:
            st.markdown(
                "<div style='color:#888;text-align:center;margin-top:60px'>"
                "Select a page on the left and click <b>Run Agent Analysis</b>.</div>",
                unsafe_allow_html=True,
            )

    # ── Learning charts ───────────────────────────────────────────────────────
    if bandit.history:
        st.markdown("---")
        st.markdown("### Bandit Learning Progress")
        df_hist5 = pd.DataFrame(bandit.history)

        lc1, lc2 = st.columns(2)
        with lc1:
            cnt5 = df_hist5["arm"].value_counts().reset_index()
            cnt5.columns = ["Action", "Count"]
            cnt5["Action"] = cnt5["Action"].apply(simulator.action_label)
            fig_f5 = px.bar(cnt5, x="Count", y="Action", orientation="h",
                             title="Action Selection Frequency",
                             color="Count",
                             color_continuous_scale=[[0, "#d0d8e8"], [1, _EXPEDIA_BLUE]])
            fig_f5.update_layout(height=280, plot_bgcolor="white", paper_bgcolor="white",
                                  title_font_color=_EXPEDIA_BLUE, coloraxis_showscale=False,
                                  xaxis=dict(gridcolor="#eee"))
            st.plotly_chart(fig_f5, width='stretch')

        with lc2:
            avg5 = df_hist5.groupby("arm")["reward"].mean().reset_index()
            avg5.columns = ["Action", "Avg Reward"]
            avg5["Action"] = avg5["Action"].apply(simulator.action_label)
            avg5 = avg5.sort_values("Avg Reward", ascending=True)
            fig_r5 = px.bar(avg5, x="Avg Reward", y="Action", orientation="h",
                             title="Average Reward per Action",
                             color="Avg Reward",
                             color_continuous_scale=[[0, "#fff3cd"], [1, _EXPEDIA_YELLOW]])
            fig_r5.update_layout(height=280, plot_bgcolor="white", paper_bgcolor="white",
                                  title_font_color=_EXPEDIA_BLUE, coloraxis_showscale=False,
                                  xaxis=dict(title="", gridcolor="#eee", range=[0, 1]))
            st.plotly_chart(fig_r5, width='stretch')

        window5 = 5
        df_hist5["rolling"] = df_hist5["reward"].rolling(window5, min_periods=1).mean()
        fig_t5 = go.Figure()
        fig_t5.add_trace(go.Scatter(
            x=df_hist5["round"], y=df_hist5["rolling"],
            mode="lines", name=f"{window5}-round avg",
            line=dict(color=_EXPEDIA_BLUE, width=2.5),
        ))
        fig_t5.add_trace(go.Scatter(
            x=df_hist5["round"], y=df_hist5["reward"],
            mode="markers", marker=dict(color=_EXPEDIA_YELLOW, size=6, opacity=0.6),
            name="Individual reward",
        ))
        fig_t5.update_layout(
            title=f"Reward Over Time (rolling {window5}-round avg) — bandit learning to exploit high-reward arms",
            title_font_color=_EXPEDIA_BLUE,
            height=280, plot_bgcolor="white", paper_bgcolor="white",
            xaxis=dict(title="Round", gridcolor="#eee"),
            yaxis=dict(title="Reward", gridcolor="#eee", range=[0, 1]),
        )
        st.plotly_chart(fig_t5, width='stretch')

        st.markdown("---")
        st.markdown("### How LinUCB Works")
        hc1, hc2, hc3 = st.columns(3)
        hc1.markdown(
            "**Context Vector**\n\n"
            "Each page is encoded as 7 features: normalised position, CTR×10, "
            "log-impressions/15, page-type/3, intent/2, below-fold flag, low-CTR flag."
        )
        hc2.markdown(
            "**UCB Selection**\n\n"
            "Score per arm: `θᵀx + α√(xᵀA⁻¹x)`. The second term is the uncertainty bonus — "
            "arms not tried in similar contexts get boosted, driving exploration."
        )
        hc3.markdown(
            "**Reward Update**\n\n"
            "After each action, the arm's `A` matrix and `b` vector are updated via ridge regression. "
            "Over time the bandit discovers the optimal action per context type without being told the ground truth."
        )
