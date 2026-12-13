# Methodology

These calculations are identical to the author's open-source ART coverage dashboard (Flask and Plotly) this skill was extracted from, and are verified against it by a test suite.

| Output | Calculation |
|---|---|
| Mean / median | Mean / median of country values in the slice (unweighted) |
| Mean change vs prior | Mean of (value this year minus value in the previous year in the file) over countries present in both |
| Prior year | The latest earlier year present in the file, not necessarily year minus one |
| At or above 90 / 95 | Count of countries with value >= threshold |
| Gap | target minus value, for countries below target |
| Rank | 1 + number of countries with a strictly higher value, within the same year (ties share a rank) |
| Brief 5-year change | Value now minus the latest value at least 5 years earlier in the file |
| Trend | Yearly unweighted mean across countries with data that year |

The 90% default target for ART coverage comes from the UNAIDS 95-95-95 goals: 95% of people living with HIV know their status, 95% of those are on treatment, so about 90% (0.95 x 0.95) of all people living with HIV should be on ART. Because this indicator's denominator is all people living with HIV, 90% is the matching benchmark, not 95%. Use `--target` to apply any other threshold, and treat the target as a convention, not a WHO-published per-country goal.

Limits: single indicator, country-level only, no population weighting, no subnational data, no forecasts.
