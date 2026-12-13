# Expected data format

A CSV export from the WHO Global Health Observatory for indicator `HIV_ARTCOVERAGE`, one row per country and year.

Required columns: `Location`, `ParentLocation`, `Period`, `FactValueNumeric`, `FactValueNumericLow`, `FactValueNumericHigh`.
Optional but used: `SpatialDimValueCode` (ISO-3 code, enables `country KEN`), `Location type`, `IndicatorCode` and `Indicator` (to select among indicators and label output), `Dim1` (sex, age or other breakdown).

## Cleaning rules

1. Rows whose `Location type` is not `Country` are dropped (blank counts as Country).
2. Point value = `FactValueNumeric`. If blank, the midpoint of low and high is used and the row is flagged `midpoint`.
3. If only one bound exists, that bound is used as the value.
4. Rows with no value at all, no year, or no country name are dropped. In the 2000-2023 WHO file about a quarter of rows have no estimate and are dropped.
5. Values are rounded to one decimal place.

6. If the file holds several indicators, `--indicator` is required. If `Dim1` has several values, the script picks a total row ("Both sexes", "Total", "All ages") or requires `--dim`.
7. An indicator is treated as a percentage when its name contains `%` or `percent`; only then are 90 and 95 threshold counts shown.

A UTF-8 BOM at the start of the file is handled.

## Common errors

- `missing columns`: the file is not a GHO CSV export, or was saved from a different indicator.
- `unknown region`: use one of the WHO region names listed in SKILL.md (case-insensitive).
- `country not found`: try the ISO-3 code or a partial name; the error lists close matches.
