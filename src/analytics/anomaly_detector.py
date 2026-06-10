import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import List


@dataclass
class AnomalyAlert:
    url: str
    metric: str        # 'clicks' | 'ctr' | 'position' | 'impressions'
    current_value: float
    baseline_value: float
    z_score: float
    pct_change: float  # signed: negative = drop, positive = rise
    severity: str      # 'CRITICAL' | 'HIGH' | 'MEDIUM'
    description: str
    week: int


def detect_anomalies(
    history: pd.DataFrame,
    lookback_weeks: int = 4,
    threshold: float = 2.0,
) -> List[AnomalyAlert]:
    """
    Z-score anomaly detection against a rolling baseline.

    For each (url, metric), computes mean and std over the `lookback_weeks`
    immediately before the current week, then flags the current week if
    |z_score| >= threshold.
    """
    alerts: List[AnomalyAlert] = []
    current_week = int(history["week"].max())

    for url in history["url"].unique():
        page_df = history[history["url"] == url].sort_values("week")

        for metric in ("clicks", "ctr", "position", "impressions"):
            series = page_df.set_index("week")[metric]

            if len(series) < lookback_weeks + 1:
                continue

            baseline = series.iloc[-(lookback_weeks + 1):-1]
            current_val = float(series.iloc[-1])
            mean_val = float(baseline.mean())
            std_val = float(baseline.std())

            if std_val < 1e-8:
                continue

            z = (current_val - mean_val) / std_val
            if abs(z) < threshold:
                continue

            pct = (current_val - mean_val) / abs(mean_val) if mean_val != 0 else 0.0
            severity = "CRITICAL" if abs(z) > 3.0 else "HIGH" if abs(z) > 2.5 else "MEDIUM"

            alerts.append(AnomalyAlert(
                url=url,
                metric=metric,
                current_value=round(current_val, 5),
                baseline_value=round(mean_val, 5),
                z_score=round(z, 2),
                pct_change=round(pct, 4),
                severity=severity,
                description=_describe(metric, current_val, mean_val, z, pct),
                week=current_week,
            ))

    _severity_rank = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2}
    alerts.sort(key=lambda a: (_severity_rank[a.severity], -abs(a.z_score)))
    return alerts


def _describe(metric: str, current: float, baseline: float, z: float, pct: float) -> str:
    direction = _worsened(metric, pct)
    pct_str = f"{abs(pct):.0%}"
    z_str = f"{abs(z):.1f}σ"

    fmt = {
        "clicks":      f"{baseline:,.0f} → {current:,.0f} clicks/wk",
        "ctr":         f"{baseline:.2%} → {current:.2%}",
        "position":    f"{baseline:.1f} → {current:.1f}",
        "impressions": f"{baseline:,.0f} → {current:,.0f}",
    }
    return f"{'⬇' if direction else '⬆'} {metric.upper()} {'dropped' if direction else 'jumped'} {pct_str} ({z_str}) — {fmt.get(metric, '')}"


def _worsened(metric: str, pct: float) -> bool:
    """Return True when the change is bad for the business."""
    if metric == "position":
        return pct > 0   # higher position number = worse
    return pct < 0       # lower clicks/ctr/impressions = worse
