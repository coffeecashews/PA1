from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI
import pandas as pd

from prompts import SYSTEM_PROMPT
from tools import (
    analyze_price_capture,
    analyze_soc_constraints,
    compare_dispatch,
    compute_revenue_summary,
    generate_recommendations,
    identify_top_gap_intervals,
    summarize_gap_drivers,
)

REQUIRED_TOOL_NAMES = {
    "compute_revenue_summary",
    "compare_dispatch",
    "identify_top_gap_intervals",
    "analyze_price_capture",
    "analyze_soc_constraints",
    "summarize_gap_drivers",
    "generate_recommendations",
}

REQUIRED_INPUT_COLUMNS = {
    "timestamp",
    "market_price_usd_mwh",
    "historical_power_mw",
    "perfect_power_mw",
    "historical_revenue_usd",
    "perfect_revenue_usd",
    "state_of_charge_pct",
    "perfect_state_of_charge_pct",
}

COLUMN_MAP = {
    "market_price_usd_mwh": "price",
    "historical_power_mw": "historical_dispatch_mw",
    "perfect_power_mw": "perfect_dispatch_mw",
    "historical_revenue_usd": "historical_revenue",
    "perfect_revenue_usd": "perfect_revenue",
    "state_of_charge_pct": "soc_mwh",
    "perfect_state_of_charge_pct": "perfect_soc_mwh",
}


def _build_llm(model: str | None = None) -> ChatOpenAI:
    """Create an OpenAI-compatible chat model.

    Args:
        model: Optional model override from the CLI.

    Returns:
        Configured ChatOpenAI instance.

    Description:
        OpenRouter and OpenAI both support the OpenAI chat-completions API. This
        helper keeps provider selection in one place.
    """
    openrouter_key = os.getenv("OPENROUTER_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")
    if openrouter_key:
        return ChatOpenAI(
            model=model or os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini"),
            temperature=0,
            api_key=openrouter_key,
            base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        )
    if openai_key:
        kwargs = {}
        if os.getenv("OPENAI_BASE_URL"):
            kwargs["base_url"] = os.getenv("OPENAI_BASE_URL")
        return ChatOpenAI(
            model=model or os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            temperature=0,
            api_key=openai_key,
            **kwargs,
        )
    raise RuntimeError("Set OPENROUTER_API_KEY or OPENAI_API_KEY before running the report LLM")


def load_dataset(data_path: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load a CSV and normalize basic column names.

    Args:
        data_path: Path to the input CSV.

    Returns:
        A normalized dataframe and a small load summary.

    Description:
        This is intentionally minimal. It requires the same eight columns as the
        original `data.csv`, then leaves all business analysis to tools.py.
    """
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    df = pd.read_csv(path)
    df.columns = [str(column).strip().lower() for column in df.columns]

    missing = sorted(REQUIRED_INPUT_COLUMNS - set(df.columns))
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    numeric_columns = [column for column in REQUIRED_INPUT_COLUMNS if column != "timestamp"]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    if df[["timestamp", *numeric_columns]].isna().any().any():
        raise ValueError("Dataset contains invalid timestamps or numeric values")

    df = df.rename(columns=COLUMN_MAP)
    df = df.sort_values("timestamp").reset_index(drop=True)
    summary = {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "duplicate_timestamps": int(df["timestamp"].duplicated().sum()),
        "required_input_columns": sorted(REQUIRED_INPUT_COLUMNS),
        "start_timestamp": str(df["timestamp"].min()),
        "end_timestamp": str(df["timestamp"].max()),
    }
    return df, summary


def build_business_tools(data: pd.DataFrame) -> list[StructuredTool]:
    """Wrap business-analysis functions as LLM-callable tools.

    Args:
        data: Normalized battery dataframe.

    Returns:
        List of StructuredTool objects bound to the loaded dataset.

    Description:
        `tools.py` stays simple and only contains business functions that accept a
        dataframe. This wrapper layer adapts those functions into callable LLM tools.
    """

    def revenue_summary() -> dict[str, Any]:
        """Compute historical revenue, perfect revenue, and revenue gap."""
        return compute_revenue_summary(data)

    def dispatch_comparison() -> dict[str, Any]:
        """Compare historical dispatch against perfect-foresight dispatch."""
        return compare_dispatch(data)

    def top_gap_intervals(top_n: int = 10) -> dict[str, Any]:
        """Return intervals with the largest revenue gaps."""
        return identify_top_gap_intervals(data, top_n=top_n)

    def price_capture_analysis() -> dict[str, Any]:
        """Analyze missed opportunities in high-price intervals."""
        return analyze_price_capture(data)

    def soc_constraint_analysis() -> dict[str, Any]:
        """Analyze low-SOC exposure during high-price intervals."""
        return analyze_soc_constraints(data)

    def driver_summary() -> list[dict[str, Any]]:
        """Rank the main business drivers of the revenue gap."""
        return summarize_gap_drivers(data)

    def recommendation_summary() -> list[dict[str, Any]]:
        """Generate exactly two evidence-backed trader recommendations."""
        return generate_recommendations(data)

    return [
        StructuredTool.from_function(
            revenue_summary,
            name="compute_revenue_summary",
            description="Compute historical revenue, perfect revenue, and total revenue gap.",
        ),
        StructuredTool.from_function(
            dispatch_comparison,
            name="compare_dispatch",
            description="Compare historical dispatch against perfect dispatch.",
        ),
        StructuredTool.from_function(
            top_gap_intervals,
            name="identify_top_gap_intervals",
            description="Identify intervals contributing most to the revenue gap.",
        ),
        StructuredTool.from_function(
            price_capture_analysis,
            name="analyze_price_capture",
            description="Analyze missed high-price dispatch opportunities.",
        ),
        StructuredTool.from_function(
            soc_constraint_analysis,
            name="analyze_soc_constraints",
            description="Analyze whether SOC constrained peak-price participation.",
        ),
        StructuredTool.from_function(
            driver_summary,
            name="summarize_gap_drivers",
            description="Rank likely business drivers of the revenue gap.",
        ),
        StructuredTool.from_function(
            recommendation_summary,
            name="generate_recommendations",
            description="Generate exactly two trader recommendations grounded in tool evidence.",
        ),
    ]


def has_tool_citations(report: str) -> bool:
    """Check whether the final report includes explicit tool-citation lines.

    Args:
        report: Candidate markdown report from the LLM.

    Returns:
        True when the report includes at least one `Evidence/tool` citation.

    Description:
        The assignment asks for evidence from tool outputs. This lightweight guard
        prevents returning a report that omits the source tool citations entirely.
    """
    return "Evidence/tool:" in report


def _run_step(name: str, action, verbose: bool) -> Any:
    """Run one workflow step and optionally print it.

    Args:
        name: Human-readable tool or step name.
        action: Zero-argument callable that performs the step.
        verbose: Whether to print the step before execution.

    Returns:
        The result returned by action.

    Description:
        This keeps the runtime workflow visible without mixing print statements into
        the business tools themselves.
    """
    if verbose:
        print(f"Evidence: running {name}...")
    return action()


def _tool_result(tool_name: str, output: Any) -> dict[str, Any]:
    """Wrap a tool output with the tool name that produced it."""
    return {"tool": tool_name, "output": output}


def collect_tool_outputs(data_path: str, verbose: bool = False) -> dict[str, Any]:
    """Run every deterministic analysis tool in reviewer-proof order.

    Args:
        data_path: Path to the input CSV dataset.
        verbose: Print each workflow step before it runs.

    Returns:
        Dictionary containing parsed JSON output from each tool.

    Description:
        This deterministic sequence prevents the LLM from skipping evidence. The LLM
        only receives the structured outputs after Python has completed all required
        calculations.
    """
    data, load_result = _run_step("load_dataset", lambda: load_dataset(data_path), verbose)

    return {
        "load_result": _tool_result("load_dataset", load_result),
        "revenue_summary": _tool_result(
            "compute_revenue_summary",
            _run_step("compute_revenue_summary", lambda: compute_revenue_summary(data), verbose),
        ),
        "dispatch_comparison": _tool_result(
            "compare_dispatch",
            _run_step("compare_dispatch", lambda: compare_dispatch(data), verbose),
        ),
        "top_gap_intervals": _tool_result(
            "identify_top_gap_intervals",
            _run_step("identify_top_gap_intervals", lambda: identify_top_gap_intervals(data, top_n=10), verbose),
        ),
        "price_capture_analysis": _tool_result(
            "analyze_price_capture",
            _run_step("analyze_price_capture", lambda: analyze_price_capture(data), verbose),
        ),
        "soc_constraint_analysis": _tool_result(
            "analyze_soc_constraints",
            _run_step("analyze_soc_constraints", lambda: analyze_soc_constraints(data), verbose),
        ),
        "driver_summary": _tool_result(
            "summarize_gap_drivers",
            _run_step("summarize_gap_drivers", lambda: summarize_gap_drivers(data), verbose),
        ),
        "recommendation_summary": _tool_result(
            "generate_recommendations",
            _run_step("generate_recommendations", lambda: generate_recommendations(data), verbose),
        ),
    }


def run_tool_agent(
    data: pd.DataFrame,
    dataset_summary: dict[str, Any],
    llm: Any,
    *,
    verbose: bool = False,
    max_turns: int = 12,
) -> str:
    """Run the LLM tool-calling loop.

    Args:
        data: Normalized battery dataframe.
        dataset_summary: Small dataset summary to include in the initial prompt.
        llm: Chat model that supports bind_tools.
        verbose: Print each tool call requested by the LLM.
        max_turns: Safety limit for LLM/tool turns.

    Returns:
        Final markdown report from the LLM.

    Description:
        This is the agent path: the LLM requests business tools, Python executes
        them, tool observations are returned to the LLM, and the LLM writes the final
        report only after gathering the required evidence.
    """
    business_tools = build_business_tools(data)
    tool_by_name = {tool.name: tool for tool in business_tools}
    llm_with_tools = llm.bind_tools(business_tools)
    called_tools: list[str] = []
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(
            content=(
                "Analyze this battery trading dataset. Use the callable tools to gather evidence, "
                "then write the final report. Dataset summary:\n"
                f"{json.dumps(dataset_summary, indent=2)}"
            )
        ),
    ]

    for _ in range(max_turns):
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        tool_calls = getattr(response, "tool_calls", None) or []
        if tool_calls:
            for call in tool_calls:
                tool_name = call["name"]
                tool_args = call.get("args") or {}
                if tool_name not in tool_by_name:
                    raise RuntimeError(f"LLM requested unknown tool: {tool_name}")
                if verbose:
                    print(f"Workflow: LLM requested {tool_name}...")
                tool_output = tool_by_name[tool_name].invoke(tool_args)
                called_tools.append(tool_name)
                messages.append(
                    ToolMessage(
                        content=json.dumps(tool_output, default=str),
                        name=tool_name,
                        tool_call_id=call["id"],
                    )
                )
            continue

        missing = sorted(REQUIRED_TOOL_NAMES - set(called_tools))
        if missing:
            messages.append(
                HumanMessage(
                    content=(
                        "You cannot write the final report yet. First call these missing tools: "
                        + ", ".join(missing)
                    )
                )
            )
            continue

        if not has_tool_citations(str(response.content)):
            messages.append(
                HumanMessage(
                    content=(
                        "Revise the final report. Each primary driver, secondary factor, and recommendation "
                        "must include an `Evidence/tool:` line that names the supporting tool and metric."
                    )
                )
            )
            continue

        if verbose:
            print("Workflow: LLM generated final report.")
        return str(response.content)

    raise RuntimeError("LLM did not complete the tool workflow within the turn limit")


def run_analysis(data_path: str, model: str | None = None, verbose: bool = False) -> str:
    """Run the full deterministic-tool plus LLM-report workflow.

    Args:
        data_path: Path to the input CSV dataset.
        model: Optional model override.
        verbose: Print deterministic workflow steps before final report generation.

    Returns:
        Markdown report generated from deterministic tool outputs.

    Description:
        The LLM invokes business tools directly. Python loads the dataframe and
        exposes only callable business tools plus a small dataset summary.
    """
    data, summary = load_dataset(data_path)
    if verbose:
        print("Workflow: loaded dataset.")
    return run_tool_agent(data, summary, _build_llm(model), verbose=verbose)
