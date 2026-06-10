import numpy as np
import pandas as pd
from langchain_core.tools import tool
from typing import Dict, Optional

from src.data.simulator import SEOPage, SEODataSimulator, EVENTS
from src.analytics.anomaly_detector import detect_anomalies as _run_anomaly_detection

_simulator: Optional[SEODataSimulator] = None
_history: Optional[pd.DataFrame] = None
_pages: Dict[str, SEOPage] = {}

_EXPECTED_CTR = {1: 0.284, 2: 0.146, 3: 0.096, 4: 0.072, 5: 0.053,
                 6: 0.040, 7: 0.031, 8: 0.026, 9: 0.022, 10: 0.019}


def initialize_tools(simulator: SEODataSimulator) -> None:
    global _simulator, _history, _pages
    _simulator = simulator
    _history = simulator.get_history()
    _pages = {p.url: p for p in simulator.get_pages()}


def _find_page(url: str) -> Optional[SEOPage]:
    if url in _pages:
        return _pages[url]
    for k, v in _pages.items():
        if url in k or k in url:
            return v
    return None


def _page_history(url: str) -> Optional[pd.DataFrame]:
    if _history is None:
        return None
    df = _history[_history["url"] == url].sort_values("week")
    return df if not df.empty else None


# ── Tools ──────────────────────────────────────────────────────────────────────

@tool
def query_performance_data(url: str) -> str:
    """
    Get the last 4 weeks of SEO performance data for a URL:
    impressions, clicks, CTR, position, and week-over-week trend summary.
    """
    page = _find_page(url)
    if not page:
        return f"No data found for: {url}"
    hist = _page_history(page.url)
    if hist is None:
        return f"No history available for: {url}"

    last4 = hist.tail(4)
    lines = [
        f"Performance data — {page.url}",
        f"  Query: \"{page.query}\"  |  Type: {page.page_type}  |  Intent: {page.query_intent}",
        "",
        f"  {'Week':<10} {'Impressions':>12} {'Clicks':>8} {'CTR':>8} {'Position':>10}",
        "  " + "─" * 52,
    ]
    for _, row in last4.iterrows():
        lines.append(
            f"  {row['week_label']:<10} {row['impressions']:>12,} "
            f"{row['clicks']:>8,} {row['ctr']:>8.2%} {row['position']:>10.1f}"
        )

    if len(last4) >= 2:
        prev, curr = last4.iloc[-2], last4.iloc[-1]
        ck = (curr["clicks"] - prev["clicks"]) / max(1, prev["clicks"])
        ct = (curr["ctr"] - prev["ctr"]) / max(0.0001, prev["ctr"])
        po = curr["position"] - prev["position"]
        lines += [
            "",
            f"  Week-over-week:  Clicks {ck:+.1%}   CTR {ct:+.1%}   Position {po:+.1f}",
        ]
    return "\n".join(lines)


@tool
def detect_page_anomalies(url: str) -> str:
    """
    Run statistical anomaly detection (z-score vs 4-week baseline) on a page's
    recent metrics. Flags CTR drops, ranking shifts, and impression changes.
    Also surfaces any known algorithm update events affecting this page.
    """
    page = _find_page(url)
    if not page:
        return f"No data found for: {url}"
    if _history is None:
        return "History not initialised."

    all_alerts = _run_anomaly_detection(_history)
    page_alerts = [a for a in all_alerts if a.url == page.url]

    lines = []
    if not page_alerts:
        lines.append(f"No anomalies for {page.url} — all metrics within 2σ of 4-week baseline.")
    else:
        lines.append(f"Anomalies detected for {page.url}:")
        for a in page_alerts:
            lines.append(f"  [{a.severity}] {a.description}")

    for week, event in EVENTS.items():
        impacts = event.get("hcu_impacts", {}) or event.get("aeo_impacts", {})
        if page.url in impacts:
            lines.append(
                f"  ⚡ Context: '{event['name']}' (week {week}) — {event['description'][:80]}…"
            )

    return "\n".join(lines)


@tool
def get_opportunity_score(url: str) -> str:
    """
    Calculate a 0–100 opportunity score for a URL based on ranking gap,
    CTR gap vs position benchmark, and impression volume (demand signal).
    Returns estimated incremental monthly clicks if optimized.
    """
    page = _find_page(url)
    if not page:
        return f"No data found for: {url}"

    pos_score    = min(50, max(0, (page.position - 1) * 3.5))
    exp_ctr_p3   = 0.096
    ctr_gap      = max(0.0, exp_ctr_p3 - page.ctr)
    ctr_score    = min(30, ctr_gap * page.impressions / 5_000)
    volume_score = min(20, np.log1p(page.impressions) / 15.0 * 20)
    score        = pos_score + ctr_score + volume_score

    potential_ctr    = min(page.ctr * 2.5, 0.15)
    potential_clicks = int(page.impressions * potential_ctr)
    delta            = max(0, potential_clicks - page.clicks)
    priority         = "HIGH" if score > 60 else "MEDIUM" if score > 30 else "LOW"

    return (
        f"Opportunity Score for {page.url}: {score:.0f}/100  [{priority}]\n"
        f"  Current position: {page.position:.1f}  →  Target: top 3\n"
        f"  Current CTR: {page.ctr:.2%}  →  Estimated potential: {potential_ctr:.2%}\n"
        f"  Est. additional clicks/month if optimised: +{delta:,}\n"
        f"  Impression volume (demand signal): {page.impressions:,}"
    )


@tool
def get_aeo_readiness(url: str) -> str:
    """
    Assess a page's readiness for AI Overview citation.
    Considers query intent, page format, ranking position, and recent AEO event impact.
    """
    page = _find_page(url)
    if not page:
        return f"No data found for: {url}"

    score, signals = 0, []

    if page.query_intent == "informational":
        signals.append("✅ Informational intent — highest AEO citation potential")
        score += 35
    else:
        signals.append("⚠️  Transactional intent — AI Overviews rarely cite transactional pages")
        score += 8

    if page.page_type == "destination_guide":
        signals.append("✅ Destination guide format — naturally suited for AI citation")
        score += 25
    elif page.page_type == "hotel_listing":
        signals.append("ℹ️  Hotel listing — limited AEO opportunity; prioritise structured data")
        score += 5

    if page.position <= 3:
        signals.append("✅ Top-3 ranking — prime AI Overview inclusion zone")
        score += 25
    elif page.position <= 5:
        signals.append("✅ Top-5 ranking — strong AEO candidacy")
        score += 20
    elif page.position <= 10:
        signals.append("⚠️  Page-1 but below fold — improve to top 3 for reliable AEO inclusion")
        score += 10
    else:
        signals.append("❌ Beyond page 1 — must rank higher before AEO optimisation pays off")

    aeo_impacts = EVENTS.get(10, {}).get("aeo_impacts", {})
    if page.url in aeo_impacts:
        signals.append(
            f"🚨 Active AEO CTR loss detected ({abs(aeo_impacts[page.url]):.0%} reduction) — "
            "this page is already appearing in AI Overviews but losing organic clicks"
        )

    signals.append("📋 Next steps: Add Q&A sections, schema.org entity markup, concise definitions, authoritative citations.")
    grade = "HIGH" if score >= 60 else "MEDIUM" if score >= 35 else "LOW"

    return (
        f"AEO Readiness for {page.url}: {score}/85  [{grade}]\n"
        + "\n".join(f"  {s}" for s in signals)
    )


@tool
def get_portfolio_summary() -> str:
    """
    Portfolio-wide summary: total clicks and impressions with week-over-week change,
    average CTR and position, top 3 gainers and top 3 decliners by click change.
    """
    if _history is None:
        return "History not initialised."

    cur_wk = int(_history["week"].max())
    prev_wk = cur_wk - 1

    curr = _history[_history["week"] == cur_wk]
    prev = _history[_history["week"] == prev_wk]

    tc_c = int(curr["clicks"].sum())
    tc_p = int(prev["clicks"].sum())
    ti_c = int(curr["impressions"].sum())
    ti_p = int(prev["impressions"].sum())
    ctr_c = tc_c / max(1, ti_c)
    ctr_p = tc_p / max(1, ti_p)
    ap_c = float(curr["position"].mean())

    ck_chg = (tc_c - tc_p) / max(1, tc_p)
    im_chg = (ti_c - ti_p) / max(1, ti_p)

    # Per-page WoW click change
    changes = []
    for url in curr["url"].unique():
        c = int(curr[curr["url"] == url]["clicks"].iloc[0])
        p_row = prev[prev["url"] == url]
        if not p_row.empty:
            p = int(p_row["clicks"].iloc[0])
            changes.append((url, c, (c - p) / max(1, p)))
    changes.sort(key=lambda x: x[2], reverse=True)

    lines = [
        "Portfolio Summary — Current Week vs Previous Week",
        f"  Total Clicks:      {tc_c:,}  ({ck_chg:+.1%} WoW)",
        f"  Total Impressions: {ti_c:,}  ({im_chg:+.1%} WoW)",
        f"  Avg CTR:           {ctr_c:.2%}  (prev {ctr_p:.2%})",
        f"  Avg Position:      {ap_c:.1f}",
        "",
        "  Top 3 gainers (by click growth):",
    ]
    for url, clicks, chg in changes[:3]:
        lines.append(f"    {url}: {clicks:,} clicks  ({chg:+.1%})")
    lines.append("  Top 3 decliners:")
    for url, clicks, chg in changes[-3:]:
        lines.append(f"    {url}: {clicks:,} clicks  ({chg:+.1%})")

    # Active anomalies count
    anomalies = _run_anomaly_detection(_history)
    crit = sum(1 for a in anomalies if a.severity == "CRITICAL")
    high = sum(1 for a in anomalies if a.severity == "HIGH")
    lines += [
        "",
        f"  Active anomalies: {len(anomalies)} total  ({crit} CRITICAL, {high} HIGH)",
    ]
    return "\n".join(lines)
