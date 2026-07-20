# Battery Trading Analysis Report

## Revenue Summary
- Historical revenue: -$49,910.26
- Perfect-foresight revenue: $177,961.56
- Revenue gap: $227,871.82

## Main Drivers of the Gap
- Primary driver: Wrong direction dispatch
  - Evidence/tool: Compare dispatch, with 247 intervals charged or idled while perfect dispatched, contributing a gap of $195,327.35.
- Secondary factor: High SOC idle during peak prices
  - Evidence/tool: Analyze SOC constraints, with 87 high-SOC peak intervals being idle, contributing a gap of $175,786.49.

## Recommendations
1. Add a wrong-direction dispatch exception check
   - Action: Flag intervals where the battery charges or idles while the benchmark discharges.
   - Rationale: This addresses the 247 intervals that charged or idled while perfect dispatched.
   - Expected benefit: Targets $195,327.35 of wrong-direction dispatch gap.
   - Tradeoff: May require operator review for intervals affected by external constraints.
   - Evidence/tool: Compare dispatch.

2. Discharge available SOC during peak-price idle intervals
   - Action: Trigger a dispatch review when SOC is high, prices are in the top decile, and historical dispatch is idle.
   - Rationale: This targets the 87 high-SOC peak intervals that were idle.
   - Expected benefit: Targets $175,786.49 of high-SOC idle peak gap.
   - Tradeoff: May increase cycling and reduce flexibility for later intervals.
   - Evidence/tool: Analyze SOC constraints.