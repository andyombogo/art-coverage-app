# Methodology

These calculations are identical to the author's open-source ART coverage dashboard (Flask and Plotly) this skill was extracted from, and are verified against it by a test suite.

| Output | Calculation |
|---|---|
| Mean / median | Mean / median of country values in the slice (unweighted) |
| Mean change vs prior | Mean of (value this year minus value in the previous year in the file) over countries present in both |
| Prior year | The latest earlier year present in the file, not necessarily year minus one |
| At or above 90 / 95 | Count of countries with value >= threshold |
| Gap | target minus value, for countries below target |
| Trend | Yearly unweighted mean across countries with data that year |

The 95% default target follows the UNAIDS 95-95-95 treatment goal. The 90% threshold is the earlier 90-90-90 target. Coverage here is the estimated percentage of people living with HIV on ART, so it is comparable to the "second 95".

Limits: single indicator, country-level only, no population weighting, no subnational data, no forecasts.
