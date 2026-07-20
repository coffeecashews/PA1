# Battery Trading Analysis Agent

## Overview

This project analyzes interval-level battery trading data using simple business
analysis functions plus an LLM final-report writer. The system compares historical battery
dispatch against a perfect-foresight benchmark, quantifies the revenue gap,
identifies the main drivers of underperformance, and produces two concise
trader-style recommendations.

The design intentionally separates:

- deterministic numeric analysis in `tools.py`
- reasoning and report generation in the LLM

This improves traceability, makes outputs easier to validate, and generalizes to
other datasets with the same schema.

## Approach

The workflow is:

1. Load and validate the dataset
2. Compute total historical and perfect-foresight revenue
3. Compare dispatch behavior
4. Identify the intervals contributing most to the revenue gap
5. Analyze price capture
6. Analyze state-of-charge constraints when available
7. Summarize likely drivers of the gap
8. Generate a concise final report

## Why Tools + LLM

In this implementation:

- `tools.py` contains only business analysis functions
- `graph.py` loads the CSV, binds the business functions as LLM-callable tools, and runs the tool-calling loop
- the LLM invokes the tools, observes their outputs, and then writes the final trader-facing report
- the CLI prints each workflow step, for example `Workflow: LLM requested compute_revenue_summary...`
- driver and recommendation evidence must cite the supporting tool name
- drivers come from `summarize_gap_drivers`
- recommendations come from `generate_recommendations`

This ensures the model does not directly inspect raw interval rows in one large prompt
or invent unsupported calculations.

## File Structure

- `main.py` - command-line entry point
- `graph.py` - minimal CSV setup plus LLM tool-calling workflow
- `tools.py` - callable analysis tools
- `prompts.py` - system and reporting prompts
- `requirements.txt` - dependencies
- `sample_output.md` - example generated report

## Input Schema

Required input columns:

- `timestamp`
- `market_price_usd_mwh`
- `historical_power_mw`
- `perfect_power_mw`
- `historical_revenue_usd`
- `perfect_revenue_usd`
- `state_of_charge_pct`
- `perfect_state_of_charge_pct`

All eight columns are required. `graph.py` only performs minimal validation and maps
these columns to simpler internal names. Business calculations remain in `tools.py`.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py --data data/data.csv --output sample_output.md
```

Additional sample datasets:

- `data/data1.csv` - larger balanced sample with broad under-dispatch and low-SOC peak intervals.
- `data/data2.csv` - larger sample where charging during high-price intervals is a major driver.
- `data/data3.csv` - larger sample where high SOC but idle peak intervals are a major driver.
- `data/edge_negative_prices.csv` - includes negative prices, zero prices, low SOC, and wrong-direction dispatch at peaks.
- `data/edge_duplicate_flat.csv` - includes duplicate timestamps, zero-dispatch intervals, and a smaller performance gap.

Inspect deterministic tool outputs without an LLM call:

```bash
python main.py --data data/data.csv --evidence
```

During a normal report run, the LLM-driven workflow is visible in stdout:

```text
Workflow: loaded dataset.
Workflow: LLM requested compute_revenue_summary...
Workflow: LLM requested compare_dispatch...
...
Workflow: LLM generated final report.
```

## Output

The generated report includes:

- total historical revenue
- total perfect-foresight revenue
- total revenue gap
- one primary driver of the gap
- one secondary contributing factor
- exactly two actionable recommendations

Each recommendation includes:

- action
- rationale
- expected benefit
- tradeoff

## Design Choices

### Deterministic analysis

All revenue and dispatch calculations are done in Python tools rather than by the LLM.

### Structured evidence

The LLM receives structured tool outputs, which makes the final reasoning more
auditable.

### Generalization

The analysis logic is schema-driven and does not depend on one specific week of data
beyond the required columns.

## Limitations

- The quality of driver identification depends on the available columns.
- If `soc_mwh` is not provided, state-of-charge constraints can only be discussed indirectly.
- Perfect-foresight dispatch is treated as the benchmark provided in the dataset rather than re-optimized inside this project.

## Future Improvements

- add explicit battery constraint checks if power and energy limits are provided
- add visualization of missed high-price intervals
- add unit tests for additional schema aliases
