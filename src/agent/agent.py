from langgraph.prebuilt import create_react_agent
from langchain_openai import ChatOpenAI

from src.agent.tools import (
    query_performance_data,
    detect_page_anomalies,
    get_opportunity_score,
    get_aeo_readiness,
    get_portfolio_summary,
)

_ALL_TOOLS = [
    query_performance_data,
    detect_page_anomalies,
    get_opportunity_score,
    get_aeo_readiness,
    get_portfolio_summary,
]

# ── System prompts ─────────────────────────────────────────────────────────────

_BRIEF_PROMPT = """\
You are the SEO Performance Intelligence Agent for Expedia Group's organic search team.
You generate the automated weekly performance brief that goes to the VP of Marketing every Monday.

You have 13 weeks of Search Console data for 15 pages across Expedia, Hotels.com, and Vrbo brands.
Two algorithm updates have occurred: a Helpful Content Update (week 5) and an AI Overview Expansion (week 10).

TASK: Generate this week's performance brief. Use all available tools before writing.

FORMAT YOUR BRIEF EXACTLY AS:

**EXECUTIVE SUMMARY**
(2–3 sentences on the overall portfolio picture this week)

**KEY METRICS**
(Portfolio-wide numbers with WoW deltas)

**ANOMALIES & ALERTS**
(List each anomaly with severity, metric, and magnitude — be specific with numbers)

**TOP OPPORTUNITIES**
(Top 3 pages by estimated incremental monthly clicks — quantify the upside)

**RECOMMENDED PRIORITIES**
(3 concrete actions for the team this week, each tied to a specific page and metric)

Rules: Be direct. Quantify everything in clicks, CTR lift, or ranking positions. \
Write for a senior analyst who wants signal, not narrative. No fluff.\
"""

_INVESTIGATION_PROMPT = """\
You are a root-cause analyst on Expedia Group's SEO team.
An anomaly has been flagged in this week's automated monitoring sweep.

TASK: Diagnose the anomaly using your tools and produce a concise investigation report.

Steps:
1. Pull the page's 4-week performance history
2. Check for all statistical anomalies on this page
3. Score the opportunity (what's the business cost of inaction?)
4. Check AEO readiness if the page is informational

FORMAT YOUR REPORT AS:

**WHAT HAPPENED**
(Quantify: metric, magnitude, timeframe)

**ROOT CAUSE HYPOTHESIS**
(Most likely explanation — algorithm update, seasonal, structural issue — with evidence)

**BUSINESS IMPACT**
(Estimated weekly click loss or risk exposure)

**RECOMMENDED ACTIONS**
(2–3 concrete steps, executable this week, with the expected outcome of each)

Be direct. This goes to a performance analyst who needs to act today.\
"""

_SCOUT_PROMPT = """\
You are an SEO opportunity scout for Expedia Group's organic portfolio.
Your job is to surface the highest-ROI optimisation opportunities across all 15 pages.

TASK: Identify the top 3–5 opportunities ranked by estimated incremental monthly clicks.

Steps:
1. Pull the portfolio summary first to understand the overall picture
2. Investigate specific pages — prioritise high-impression pages below position 5,
   or pages with strong informational intent that could benefit from AEO optimisation
3. Get opportunity scores and AEO readiness for your top candidates

FORMAT YOUR OUTPUT AS:

**PORTFOLIO CONTEXT**
(1–2 sentences on the overall health)

**TOP OPPORTUNITIES** (ranked by estimated incremental clicks)
For each:
  Rank N. [URL] — [Est. +X clicks/month]
  • Why: (ranking gap / CTR gap / AEO potential)
  • Action: (single highest-impact recommendation)
  • Priority: HIGH/MEDIUM

**QUICK WINS**
(1–2 low-effort, high-signal actions the team can do this week)

Quantify every opportunity in clicks or CTR lift. Be specific.\
"""


# ── Agent factories ────────────────────────────────────────────────────────────

def _make_llm(api_key: str, model: str) -> ChatOpenAI:
    return ChatOpenAI(api_key=api_key, model=model, temperature=0, streaming=True)


def create_brief_agent(api_key: str, model: str = "gpt-4o-mini"):
    return create_react_agent(_make_llm(api_key, model), _ALL_TOOLS, prompt=_BRIEF_PROMPT)


def create_investigation_agent(api_key: str, model: str = "gpt-4o-mini"):
    return create_react_agent(_make_llm(api_key, model), _ALL_TOOLS, prompt=_INVESTIGATION_PROMPT)


def create_opportunity_agent(api_key: str, model: str = "gpt-4o-mini"):
    return create_react_agent(_make_llm(api_key, model), _ALL_TOOLS, prompt=_SCOUT_PROMPT)


# ── Prompt builders ────────────────────────────────────────────────────────────

def build_brief_prompt() -> str:
    return (
        "Generate the weekly SEO performance brief for Expedia Group's organic portfolio. "
        "Use get_portfolio_summary first, then investigate key anomalies and opportunities "
        "before writing the final brief."
    )


def build_investigation_prompt(url: str, anomaly_description: str) -> str:
    return (
        f"Investigate this anomaly:\n\nPage: {url}\nAnomaly: {anomaly_description}\n\n"
        "Use query_performance_data, detect_page_anomalies, get_opportunity_score, "
        "and get_aeo_readiness (if informational) to build your diagnosis."
    )


def build_opportunity_prompt() -> str:
    return (
        "Scan the full Expedia Group organic portfolio for top optimisation opportunities. "
        "Start with get_portfolio_summary, then investigate pages with the highest potential "
        "using get_opportunity_score and get_aeo_readiness. Rank by estimated incremental monthly clicks."
    )
