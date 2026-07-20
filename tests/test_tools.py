import pytest
from langchain_core.messages import AIMessage

from graph import collect_tool_outputs
from graph import load_dataset
from graph import run_tool_agent
from tools import (
    analyze_price_capture,
    analyze_soc_constraints,
    compare_dispatch,
    compute_revenue_summary,
    generate_recommendations,
    identify_top_gap_intervals,
    summarize_gap_drivers,
)

SAMPLE_DATASETS = [
    "data/data.csv",
    "data/data1.csv",
    "data/data2.csv",
    "data/data3.csv",
    "data/edge_negative_prices.csv",
    "data/edge_duplicate_flat.csv",
]

ORIGINAL_COLUMNS = {
    "timestamp",
    "market_price_usd_mwh",
    "historical_power_mw",
    "perfect_power_mw",
    "historical_revenue_usd",
    "perfect_revenue_usd",
    "state_of_charge_pct",
    "perfect_state_of_charge_pct",
}


def test_load_bundled_dataset():
    data, summary = load_dataset("data/data.csv")
    assert len(data) == 672
    assert summary["duplicate_timestamps"] == 0
    assert set(summary["required_input_columns"]) == ORIGINAL_COLUMNS


@pytest.mark.parametrize("path", SAMPLE_DATASETS)
def test_all_sample_datasets_load_and_analyze(path):
    dataset, summary = load_dataset(path)
    assert len(dataset) > 0
    assert set(summary["required_input_columns"]) == ORIGINAL_COLUMNS

    revenue = compute_revenue_summary(dataset)
    assert revenue["perfect_revenue"] >= revenue["historical_revenue"]
    assert revenue["revenue_gap"] >= 0

    drivers = summarize_gap_drivers(dataset)
    recommendations = generate_recommendations(dataset)
    assert len(drivers) >= 2
    assert len(recommendations) == 2
    assert "supporting_tool" in drivers[0]
    assert "supporting_tool" in recommendations[0]


def test_duplicate_timestamp_edge_case_is_reported():
    _, summary = load_dataset("data/edge_duplicate_flat.csv")
    assert summary["duplicate_timestamps"] == 1


def test_large_datasets_surface_different_recommendations():
    data2, _ = load_dataset("data/data2.csv")
    data3, _ = load_dataset("data/data3.csv")

    data2_titles = {row["title"] for row in generate_recommendations(data2)}
    data3_titles = {row["title"] for row in generate_recommendations(data3)}

    assert "Block charging during top-price intervals" in data2_titles
    assert "Discharge available SOC during peak-price idle intervals" in data3_titles


def test_revenue_summary():
    data, _ = load_dataset("data/data.csv")
    data = compute_revenue_summary(data)
    assert data["perfect_revenue"] >= data["historical_revenue"]
    assert data["revenue_gap"] == pytest.approx(
        data["perfect_revenue"] - data["historical_revenue"], abs=0.01
    )


def test_top_gap_intervals():
    dataset, _ = load_dataset("data/data.csv")
    data = identify_top_gap_intervals(dataset, top_n=5)
    assert len(data["intervals"]) == 5
    assert data["combined_gap"] > 0


def test_dispatch_comparison():
    dataset, _ = load_dataset("data/data.csv")
    data = compare_dispatch(dataset)
    assert data["under_dispatch_intervals"] > 0
    assert data["wrong_direction_gap"] > 0


def test_price_capture():
    dataset, _ = load_dataset("data/data.csv")
    data = analyze_price_capture(dataset)
    assert data["high_price_intervals"] > 0
    assert data["highest_price"] >= data["average_peak_price"]


def test_soc_constraints():
    dataset, _ = load_dataset("data/data.csv")
    data = analyze_soc_constraints(dataset)
    assert data["available"]
    assert "low_soc_peak_count" in data


def test_driver_summary():
    dataset, _ = load_dataset("data/data.csv")
    data = summarize_gap_drivers(dataset)
    assert len(data) >= 2
    assert data[0]["gap"] >= data[1]["gap"]
    assert "supporting_tool" in data[0]


def test_generate_recommendations():
    dataset, _ = load_dataset("data/data.csv")
    data = generate_recommendations(dataset)
    assert len(data) == 2
    assert "supporting_tool" in data[0]
    assert "tradeoff" in data[0]


def test_collect_tool_outputs_runs_all_required_tools():
    outputs = collect_tool_outputs("data/data.csv")
    assert "load_result" in outputs
    assert "revenue_summary" in outputs
    assert "driver_summary" in outputs
    assert "recommendation_summary" in outputs
    assert outputs["revenue_summary"]["tool"] == "compute_revenue_summary"
    assert outputs["driver_summary"]["tool"] == "summarize_gap_drivers"
    assert outputs["recommendation_summary"]["tool"] == "generate_recommendations"
    assert "supporting_tool" in outputs["driver_summary"]["output"][0]
    assert "supporting_tool" in outputs["recommendation_summary"]["output"][0]


def test_llm_invokes_business_tools_before_report():
    dataset, summary = load_dataset("data/data.csv")

    class FakeToolCallingLLM:
        def __init__(self):
            self.responses = [
                AIMessage(content="", tool_calls=[{"name": "compute_revenue_summary", "args": {}, "id": "1"}]),
                AIMessage(content="", tool_calls=[{"name": "compare_dispatch", "args": {}, "id": "2"}]),
                AIMessage(content="", tool_calls=[{"name": "identify_top_gap_intervals", "args": {"top_n": 3}, "id": "3"}]),
                AIMessage(content="", tool_calls=[{"name": "analyze_price_capture", "args": {}, "id": "4"}]),
                AIMessage(content="", tool_calls=[{"name": "analyze_soc_constraints", "args": {}, "id": "5"}]),
                AIMessage(content="", tool_calls=[{"name": "summarize_gap_drivers", "args": {}, "id": "6"}]),
                AIMessage(content="", tool_calls=[{"name": "generate_recommendations", "args": {}, "id": "7"}]),
                AIMessage(content="# Battery Trading Analysis Report\n\n- Evidence/tool: `generate_recommendations` supported the recommendations."),
            ]
            self.index = 0

        def bind_tools(self, tools):
            self.bound_tool_names = [tool.name for tool in tools]
            return self

        def invoke(self, messages):
            response = self.responses[self.index]
            self.index += 1
            return response

    fake_llm = FakeToolCallingLLM()
    report = run_tool_agent(dataset, summary, fake_llm)

    assert "Battery Trading Analysis Report" in report
    assert fake_llm.bound_tool_names == [
        "compute_revenue_summary",
        "compare_dispatch",
        "identify_top_gap_intervals",
        "analyze_price_capture",
        "analyze_soc_constraints",
        "summarize_gap_drivers",
        "generate_recommendations",
    ]
