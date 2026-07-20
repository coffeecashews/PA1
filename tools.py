from __future__ import annotations

from typing import Any

import pandas as pd


def _round(value: Any, digits: int = 2) -> float:
    """Return a rounded Python float for stable report values."""
    return round(float(value), digits)


def _with_gap(data: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the dataset with common gap columns added."""
    df = data.copy()
    df["revenue_gap"] = df["perfect_revenue"] - df["historical_revenue"]
    df["positive_revenue_gap"] = df["revenue_gap"].clip(lower=0)
    return df


def compute_revenue_summary(data: pd.DataFrame) -> dict[str, Any]:
    """Calculate historical revenue, perfect revenue, and total gap."""
    historical = _round(data["historical_revenue"].sum())
    perfect = _round(data["perfect_revenue"].sum())
    gap = _round(perfect - historical)
    return {
        "historical_revenue": historical,
        "perfect_revenue": perfect,
        "revenue_gap": gap,
        "gap_percent_of_perfect": _round((gap / perfect) * 100 if perfect else 0),
    }


def compare_dispatch(data: pd.DataFrame) -> dict[str, Any]:
    """Summarize how historical dispatch compares with perfect dispatch."""
    df = _with_gap(data)
    under_dispatch = df[df["historical_dispatch_mw"] < df["perfect_dispatch_mw"]]
    wrong_direction = df[(df["perfect_dispatch_mw"] > 0) & (df["historical_dispatch_mw"] <= 0)]
    return {
        "under_dispatch_intervals": int(len(under_dispatch)),
        "wrong_direction_intervals": int(len(wrong_direction)),
        "under_dispatch_gap": _round(under_dispatch["positive_revenue_gap"].sum()),
        "wrong_direction_gap": _round(wrong_direction["positive_revenue_gap"].sum()),
    }


def identify_top_gap_intervals(data: pd.DataFrame, top_n: int = 10) -> dict[str, Any]:
    """Return the intervals with the largest perfect-minus-historical revenue gaps."""
    top = _with_gap(data).nlargest(top_n, "revenue_gap")
    intervals = [
        {
            "timestamp": str(row["timestamp"]),
            "price": _round(row["price"]),
            "historical_dispatch_mw": _round(row["historical_dispatch_mw"], 3),
            "perfect_dispatch_mw": _round(row["perfect_dispatch_mw"], 3),
            "revenue_gap": _round(row["revenue_gap"]),
        }
        for _, row in top.iterrows()
    ]
    return {"top_n": top_n, "intervals": intervals, "combined_gap": _round(top["revenue_gap"].sum())}


def analyze_price_capture(data: pd.DataFrame) -> dict[str, Any]:
    """Measure missed opportunities during top-decile price intervals."""
    df = _with_gap(data)
    threshold = float(df["price"].quantile(0.9))
    high_price = df[df["price"] >= threshold]
    missed = high_price[high_price["historical_dispatch_mw"] < high_price["perfect_dispatch_mw"]]
    return {
        "price_threshold_top_decile": _round(threshold),
        "high_price_intervals": int(len(high_price)),
        "missed_opportunities": int(len(missed)),
        "average_peak_price": _round(high_price["price"].mean()),
        "highest_price": _round(high_price["price"].max()),
        "missed_opportunity_gap": _round(missed["positive_revenue_gap"].sum()),
    }


def analyze_soc_constraints(data: pd.DataFrame) -> dict[str, Any]:
    """Summarize low-SOC exposure during high-price intervals when SOC exists."""
    df = _with_gap(data)
    price_threshold = float(df["price"].quantile(0.9))
    low_soc_threshold = float(df["soc_mwh"].quantile(0.25))
    high_soc_threshold = float(df["soc_mwh"].quantile(0.75))
    peak = df[df["price"] >= price_threshold]
    low_soc_peak = peak[peak["soc_mwh"] <= low_soc_threshold]
    high_soc_idle_peak = peak[(peak["soc_mwh"] >= high_soc_threshold) & (peak["historical_dispatch_mw"].abs() < 1e-9)]
    return {
        "available": True,
        "average_soc": _round(df["soc_mwh"].mean(), 3),
        "low_soc_peak_count": int(len(low_soc_peak)),
        "low_soc_peak_gap": _round(low_soc_peak["positive_revenue_gap"].sum()),
        "high_soc_idle_peak_count": int(len(high_soc_idle_peak)),
        "high_soc_idle_peak_gap": _round(high_soc_idle_peak["positive_revenue_gap"].sum()),
    }


def summarize_gap_drivers(data: pd.DataFrame) -> list[dict[str, Any]]:
    """Rank the main business drivers of the revenue gap."""
    dispatch = compare_dispatch(data)
    price = analyze_price_capture(data)
    soc = analyze_soc_constraints(data)
    df = _with_gap(data)
    price_threshold = float(df["price"].quantile(0.9))
    peak = df[df["price"] >= price_threshold]
    peak_charging = peak[peak["historical_dispatch_mw"] < 0]
    high_soc_threshold = float(df["soc_mwh"].quantile(0.75))
    high_soc_idle = peak[(peak["soc_mwh"] >= high_soc_threshold) & (peak["historical_dispatch_mw"].abs() < 1e-9)]
    drivers = [
        {
            "driver": "charging_during_peak_prices",
            "gap": _round(peak_charging["positive_revenue_gap"].sum()),
            "supporting_tool": "analyze_price_capture",
            "evidence": f"{int(len(peak_charging))} top-price intervals had historical charging.",
        },
        {
            "driver": "high_soc_idle_during_peak_prices",
            "gap": soc["high_soc_idle_peak_gap"],
            "supporting_tool": "analyze_soc_constraints",
            "evidence": f"{soc['high_soc_idle_peak_count']} high-SOC peak intervals were idle.",
        },
        {
            "driver": "low_soc_during_peak_prices",
            "gap": soc["low_soc_peak_gap"],
            "supporting_tool": "analyze_soc_constraints",
            "evidence": f"{soc['low_soc_peak_count']} low-SOC intervals during high prices.",
        },
        {
            "driver": "wrong_direction_dispatch",
            "gap": dispatch["wrong_direction_gap"],
            "supporting_tool": "compare_dispatch",
            "evidence": f"{dispatch['wrong_direction_intervals']} intervals charged or idled while perfect dispatched.",
        },
        {
            "driver": "missed_high_price_discharge",
            "gap": price["missed_opportunity_gap"],
            "supporting_tool": "analyze_price_capture",
            "evidence": f"{price['missed_opportunities']} missed opportunities in high-price intervals.",
        },
    ]
    return sorted(drivers, key=lambda row: row["gap"], reverse=True)


def generate_recommendations(data: pd.DataFrame) -> list[dict[str, Any]]:
    """Generate two evidence-backed trader recommendations."""
    drivers = summarize_gap_drivers(data)[:2]
    recommendations: list[dict[str, Any]] = []

    for driver in drivers:
        if driver["driver"] == "wrong_direction_dispatch":
            recommendations.append(
                {
                    "title": "Add a wrong-direction dispatch exception check",
                    "action": "Flag intervals where the battery charges or idles while the benchmark discharges.",
                    "rationale": driver["evidence"],
                    "expected_benefit": f"Targets ${driver['gap']:,.2f} of wrong-direction dispatch gap.",
                    "tradeoff": "May require operator review for intervals affected by external constraints.",
                    "supporting_tool": driver["supporting_tool"],
                }
            )
        elif driver["driver"] == "missed_high_price_discharge":
            recommendations.append(
                {
                    "title": "Tighten peak-price discharge triggers",
                    "action": "Increase discharge priority during top-decile price intervals when energy is available.",
                    "rationale": driver["evidence"],
                    "expected_benefit": f"Targets ${driver['gap']:,.2f} of high-price missed opportunity gap.",
                    "tradeoff": "More aggressive peak discharge can reduce flexibility if prices stay elevated later.",
                    "supporting_tool": driver["supporting_tool"],
                }
            )
        elif driver["driver"] == "low_soc_during_peak_prices":
            recommendations.append(
                {
                    "title": "Reserve energy ahead of expected peak windows",
                    "action": "Set a pre-peak SOC target before historically volatile high-price intervals.",
                    "rationale": driver["evidence"],
                    "expected_benefit": f"Targets ${driver['gap']:,.2f} of low-SOC peak gap.",
                    "tradeoff": "Holding energy in reserve may reduce moderate-price utilization.",
                    "supporting_tool": driver["supporting_tool"],
                }
            )
        elif driver["driver"] == "charging_during_peak_prices":
            recommendations.append(
                {
                    "title": "Block charging during top-price intervals",
                    "action": "Add a price guardrail that prevents charging when prices are in the top decile unless explicitly overridden.",
                    "rationale": driver["evidence"],
                    "expected_benefit": f"Targets ${driver['gap']:,.2f} of peak-price charging gap.",
                    "tradeoff": "May miss rare cases where charging is needed for a later, larger opportunity.",
                    "supporting_tool": driver["supporting_tool"],
                }
            )
        elif driver["driver"] == "high_soc_idle_during_peak_prices":
            recommendations.append(
                {
                    "title": "Discharge available SOC during peak-price idle intervals",
                    "action": "Trigger a dispatch review when SOC is high, prices are in the top decile, and historical dispatch is idle.",
                    "rationale": driver["evidence"],
                    "expected_benefit": f"Targets ${driver['gap']:,.2f} of high-SOC idle peak gap.",
                    "tradeoff": "May increase cycling and reduce flexibility for later intervals.",
                    "supporting_tool": driver["supporting_tool"],
                }
            )

    return recommendations[:2]
