import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from datetime import datetime, timedelta

N_WEEKS = 13  # week 0 = 12 weeks ago, week 12 = current week


@dataclass
class SEOPage:
    url: str
    page_type: str
    query: str
    query_intent: str
    base_impressions: int
    base_position: float

    @property
    def impressions(self) -> int:
        return self.base_impressions

    @property
    def position(self) -> float:
        return self.base_position

    @property
    def ctr(self) -> float:
        return _ctr_at_position(self.base_position)

    @property
    def clicks(self) -> int:
        return int(self.base_impressions * self.ctr)


@dataclass
class WeeklySnapshot:
    week: int
    week_label: str
    url: str
    impressions: int
    clicks: int
    position: float

    @property
    def ctr(self) -> float:
        return self.clicks / self.impressions if self.impressions > 0 else 0.0


def _ctr_at_position(pos: float) -> float:
    benchmarks = {
        1: 0.284, 2: 0.146, 3: 0.096, 4: 0.072, 5: 0.053,
        6: 0.040, 7: 0.031, 8: 0.026, 9: 0.022, 10: 0.019,
    }
    p = max(1.0, float(pos))
    if p <= 10:
        lo = int(p)
        hi = min(10, lo + 1)
        frac = p - lo
        return benchmarks[lo] * (1 - frac) + benchmarks[hi] * frac
    return max(0.004, 0.019 * (10.0 / p) ** 1.5)


# ── Base page definitions ──────────────────────────────────────────────────────
# (url, page_type, query, intent, base_impressions, base_position)
_BASE_PAGES: List[Tuple] = [
    ("/hotels/paris",           "hotel_listing",     "hotels in paris",                "transactional", 45_000,  4.2),
    ("/destinations/london",    "destination_guide", "things to do in london",          "informational", 82_000,  6.1),
    ("/flights/nyc-miami",      "search_landing",    "cheap flights to miami",          "transactional", 120_000, 8.3),
    ("/hotels/new-york",        "hotel_listing",     "new york city hotels",            "transactional", 95_000,  3.1),
    ("/vacation/caribbean",     "vacation_package",  "caribbean vacation packages",     "transactional", 31_000, 11.2),
    ("/destinations/tokyo",     "destination_guide", "tokyo travel guide",              "informational", 67_000,  5.8),
    ("/hotels/las-vegas",       "hotel_listing",     "las vegas hotel deals",           "transactional", 88_000,  2.4),
    ("/flights/london-paris",   "search_landing",    "london to paris flights",         "transactional", 54_000,  7.6),
    ("/destinations/barcelona", "destination_guide", "barcelona travel tips",           "informational", 49_000,  7.1),
    ("/hotels/miami-beach",     "hotel_listing",     "miami beach hotels",              "transactional", 72_000,  2.9),
    ("/vacation/europe-summer", "vacation_package",  "europe summer vacation deals",    "transactional", 28_000, 13.4),
    ("/destinations/rome",      "destination_guide", "rome travel guide best spots",    "informational", 91_000,  4.9),
    ("/hotels/cancun",          "hotel_listing",     "cancun all inclusive hotels",     "transactional", 66_000,  3.5),
    ("/destinations/dubai",     "destination_guide", "dubai tourist guide",             "informational", 55_000,  8.7),
    ("/flights/la-nyc",         "search_landing",    "los angeles to new york flights", "transactional", 98_000,  5.4),
]

# ── Algorithm update events ────────────────────────────────────────────────────
# Each event defines per-URL impacts that accumulate from that week onward.
# HCU impacts: (impression_multiplier_delta, position_delta)
# AEO impacts: max CTR reduction (ramped linearly from event week over 3 weeks)
EVENTS: Dict = {
    5: {
        "name": "Google Helpful Content Update",
        "short": "HCU",
        "color": "#e74c3c",
        "description": (
            "Rewarded in-depth destination content and penalized thin commercial pages. "
            "Vacation package and flight pages lost rankings; destination guides gained."
        ),
        "hcu_impacts": {
            "/vacation/caribbean":     (0.0,   +2.8),
            "/vacation/europe-summer": (0.0,   +3.2),
            "/hotels/paris":           (0.0,   +1.0),
            "/hotels/new-york":        (0.0,   +0.6),
            "/hotels/las-vegas":       (0.0,   +0.4),
            "/hotels/cancun":          (0.0,   +0.3),
            "/flights/nyc-miami":      (-0.12, +1.1),
            "/flights/london-paris":   (0.0,   +0.8),
            "/flights/la-nyc":         (-0.08, +0.7),
            "/destinations/london":    (0.0,   -1.4),
            "/destinations/tokyo":     (0.0,   -1.6),
            "/destinations/rome":      (0.0,   -2.0),
            "/destinations/barcelona": (0.0,   -1.2),
            "/destinations/dubai":     (0.0,   -1.0),
        },
    },
    10: {
        "name": "AI Overview Expansion",
        "short": "AEO",
        "color": "#8e44ad",
        "description": (
            "Google expanded AI Overviews for informational travel queries. "
            "Destination guides retained rankings but lost CTR as AI answers captured clicks before users reach organic results."
        ),
        "aeo_impacts": {
            "/destinations/london":    -0.28,
            "/destinations/tokyo":     -0.22,
            "/destinations/rome":      -0.25,
            "/destinations/barcelona": -0.20,
            "/destinations/dubai":     -0.32,
        },
    },
}


class SEODataSimulator:
    def __init__(self, seed: int = 42):
        self._rng = np.random.default_rng(seed)
        self._base_pages: List[SEOPage] = [SEOPage(*row) for row in _BASE_PAGES]
        self._history: pd.DataFrame = self._generate_history()

    # ── Public interface ───────────────────────────────────────────────────────

    def get_pages(self) -> List[SEOPage]:
        """Return SEOPage objects with current-week (week 12) metrics."""
        current = self._history[self._history["week"] == N_WEEKS - 1]
        pages = []
        for bp in self._base_pages:
            row = current[current["url"] == bp.url]
            if row.empty:
                continue
            r = row.iloc[0]
            pages.append(SEOPage(
                url=bp.url,
                page_type=bp.page_type,
                query=bp.query,
                query_intent=bp.query_intent,
                base_impressions=int(r["impressions"]),
                base_position=float(r["position"]),
            ))
        return pages

    def get_history(self) -> pd.DataFrame:
        return self._history.copy()

    def get_week_labels(self) -> List[str]:
        today = datetime(2026, 6, 9)
        return [
            (today - timedelta(weeks=N_WEEKS - 1 - i)).strftime("%b %d")
            for i in range(N_WEEKS)
        ]

    # ── Bandit interface (backward compatible) ─────────────────────────────────

    def encode_context(self, page: SEOPage) -> np.ndarray:
        page_type_map = {"hotel_listing": 0, "destination_guide": 1, "search_landing": 2, "vacation_package": 3}
        intent_map = {"informational": 0, "transactional": 1, "navigational": 2}
        return np.array([
            page.position / 20.0,
            page.ctr * 10.0,
            np.log1p(page.impressions) / 15.0,
            page_type_map.get(page.page_type, 0) / 3.0,
            intent_map.get(page.query_intent, 0) / 2.0,
            1.0 if page.position > 5 else 0.0,
            1.0 if page.ctr < 0.02 else 0.0,
        ], dtype=float)

    def simulate_reward(self, page: SEOPage, action: str) -> float:
        key = (page.page_type, page.query_intent)
        rewards = _REWARD_MATRIX.get(key, _DEFAULT_REWARDS)
        base = rewards.get(action, 0.1)
        noise = float(self._rng.normal(0, 0.08))
        return float(np.clip(base + noise, 0.0, 1.0))

    @staticmethod
    def get_actions() -> List[str]:
        return [
            "title_optimization", "featured_snippet", "content_depth",
            "internal_links", "aeo_optimization", "monitor_only",
        ]

    @staticmethod
    def action_label(action: str) -> str:
        return {
            "title_optimization": "Optimize Title & Meta",
            "featured_snippet":   "Target Featured Snippet",
            "content_depth":      "Expand Content Depth",
            "internal_links":     "Improve Internal Links",
            "aeo_optimization":   "AEO / AI Overview Optimization",
            "monitor_only":       "Monitor Only",
        }.get(action, action)

    @staticmethod
    def action_description(action: str) -> str:
        return {
            "title_optimization": "Rewrite title tags and meta descriptions to improve click-through rate from SERP.",
            "featured_snippet":   "Restructure content with clear Q&A format and concise definitions to capture position 0.",
            "content_depth":      "Expand topical coverage, add structured sections, and increase E-E-A-T signals.",
            "internal_links":     "Audit and improve internal linking to pass authority and improve crawlability.",
            "aeo_optimization":   "Optimise for AI Overviews — entity markup, concise direct answers, schema.org.",
            "monitor_only":       "No active intervention. Continue monitoring and revisit next performance cycle.",
        }.get(action, "")

    # ── Private: time-series generation ───────────────────────────────────────

    def _generate_history(self) -> pd.DataFrame:
        week_labels = self.get_week_labels()
        hcu_event = EVENTS[5]
        aeo_event = EVENTS[10]
        rows = []

        for bp in self._base_pages:
            # Accumulated impacts
            cum_imp_mult = 0.0
            cum_pos_delta = 0.0

            for week in range(N_WEEKS):
                # Apply HCU (persistent from week 5)
                if week >= 5 and bp.url in hcu_event["hcu_impacts"]:
                    dm, dp = hcu_event["hcu_impacts"][bp.url]
                    cum_imp_mult = dm
                    cum_pos_delta = dp

                # Destination guide slow position recovery post-HCU
                if bp.page_type == "destination_guide" and week > 5:
                    pos_recovery = min(0.5, (week - 5) * 0.06)
                    effective_pos_delta = cum_pos_delta + pos_recovery
                else:
                    effective_pos_delta = cum_pos_delta

                # Seasonal: mild uplift in weeks 2-6 (spring travel), slight dip after
                seasonal_imp = 1.0 + 0.06 * np.sin((week - 1) * np.pi / 7.0)

                # Noise
                imp_noise = float(self._rng.normal(0, 0.035))
                pos_noise = float(self._rng.normal(0, 0.12))

                impressions = max(100, int(
                    bp.base_impressions * (1 + cum_imp_mult) * seasonal_imp * (1 + imp_noise)
                ))
                position = float(np.clip(
                    bp.base_position + effective_pos_delta + pos_noise, 1.0, 28.0
                ))

                # Base CTR from position
                base_ctr = _ctr_at_position(position)

                # AEO CTR reduction: ramps from week 10 over 3 weeks
                aeo_ctr_mult = 0.0
                if week >= 10 and bp.url in aeo_event["aeo_impacts"]:
                    ramp = min(1.0, (week - 9) / 3.0)
                    aeo_ctr_mult = aeo_event["aeo_impacts"][bp.url] * ramp

                ctr_noise = float(self._rng.normal(0, 0.0015))
                ctr = float(np.clip(base_ctr * (1 + aeo_ctr_mult) + ctr_noise, 0.001, 0.40))
                clicks = max(0, int(impressions * ctr))

                rows.append({
                    "week":        week,
                    "week_label":  week_labels[week],
                    "url":         bp.url,
                    "page_type":   bp.page_type,
                    "query_intent": bp.query_intent,
                    "query":       bp.query,
                    "impressions": impressions,
                    "clicks":      clicks,
                    "position":    round(position, 1),
                    "ctr":         round(ctr, 5),
                })

        return pd.DataFrame(rows)


# ── Reward model (bandit ground truth) ────────────────────────────────────────
_REWARD_MATRIX: Dict = {
    ("hotel_listing",     "transactional"): {
        "title_optimization": 0.78, "featured_snippet": 0.20, "content_depth": 0.35,
        "internal_links": 0.55, "aeo_optimization": 0.25, "monitor_only": 0.08,
    },
    ("destination_guide", "informational"): {
        "title_optimization": 0.30, "featured_snippet": 0.65, "content_depth": 0.70,
        "internal_links": 0.40, "aeo_optimization": 0.88, "monitor_only": 0.08,
    },
    ("search_landing",    "transactional"): {
        "title_optimization": 0.60, "featured_snippet": 0.30, "content_depth": 0.40,
        "internal_links": 0.50, "aeo_optimization": 0.22, "monitor_only": 0.08,
    },
    ("vacation_package",  "transactional"): {
        "title_optimization": 0.55, "featured_snippet": 0.25, "content_depth": 0.45,
        "internal_links": 0.48, "aeo_optimization": 0.30, "monitor_only": 0.08,
    },
    ("destination_guide", "transactional"): {
        "title_optimization": 0.50, "featured_snippet": 0.45, "content_depth": 0.60,
        "internal_links": 0.42, "aeo_optimization": 0.55, "monitor_only": 0.08,
    },
}

_DEFAULT_REWARDS: Dict = {
    "title_optimization": 0.40, "featured_snippet": 0.30, "content_depth": 0.40,
    "internal_links": 0.40, "aeo_optimization": 0.30, "monitor_only": 0.08,
}
