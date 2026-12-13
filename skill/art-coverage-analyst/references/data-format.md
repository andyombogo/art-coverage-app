# Expected data format

A CSV export from the WHO Global Health Observatory for indicator `HIV_ARTCOVERAGE`, one row per country and year.

Required columns: `Location`, `ParentLocation`, `Period`, `FactValueNumeric`, `FactValueNumericLow`, `FactValueNumericHigh`.
Optional but used: `SpatialDimValueCode` (ISO-3 code, enables `country KEN`), `Location type`.

## Cleaning rules

1. Rows whose `Location type` is not `Country` are dropped (blank counts as Country).
2. Point value = `FactValueNumeric`. If blank, the midpoint of low and high is used and the row is flagged `midpoint`.
3. If only one bound exists, that bound is used as the value.
4. Rows with no value at all, no year, or no country name are dropped. In the 2000-2023 WHO file about a quarter of rows have no estimate and are dropped.
5. Values are rounded to one decimal place.

A UTF-8 BOM at the start of the file is handled.

## Common errors

- `missing columns`: the file is not a GHO CSV export, or was saved from a different indicator.
- `unknown region`: use one of the WHO region names listed in SKILL.md (case-insensitive).
- `country not found`: try the ISO-3 code or a partial name; the error lists close matches.
