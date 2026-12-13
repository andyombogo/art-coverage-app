---
name: art-coverage-analyst
description: Analyze WHO HIV antiretroviral therapy (ART) coverage data by country, region and year, with cited, reproducible numbers. Use when the user asks to "analyze ART coverage", "rank countries by HIV treatment coverage", "compare HIV treatment coverage across regions", "show ART coverage trend for a country", "which countries are below the 95% target", or "export an ART coverage slice as CSV". Works on a WHO Global Health Observatory CSV export (indicator HIV_ARTCOVERAGE).
---

# ART Coverage Analyst

Turns a WHO Global Health Observatory export of estimated ART coverage among people living with HIV (%) into accurate, cited answers. All numbers come from a bundled, offline, read-only script, so results are reproducible and never invented.

## What this skill does

1. **Summarize** a year and region: country count, mean, median, highest, lowest, countries at or above 90% and 95%, and mean change versus the prior year.
2. **Rank** the highest or lowest countries, with WHO uncertainty intervals.
3. **Profile one country** over time (by name or ISO-3 code).
4. **Trend** the regional or global mean across all years.
5. **Find movers**: biggest year-over-year gains and declines.
6. **Gap analysis**: which countries are below a target (default 95%) and by how many points.
7. **Export** a filtered slice to CSV.

## Before you start

1. Ask the user for the path to a WHO GHO CSV export of `HIV_ARTCOVERAGE`. If they have none, tell them to download the indicator "Estimated antiretroviral therapy coverage among people living with HIV (%)" as CSV from the WHO Global Health Observatory data repository. Do not fetch it yourself and do not guess a file.
2. Read `references/data-format.md` if the script reports missing columns.
3. Never fabricate values. If the script errors or a country is missing, say so.

## How to run

The script needs Python 3.9+ and nothing else (standard library only). It only reads the CSV you point it at, and writes a file only for `export`.

```
python scripts/art_coverage.py <file.csv> summary [--year 2023] [--region Africa]
python scripts/art_coverage.py <file.csv> rank [--year 2023] [--region Africa] [--top 10] [--bottom]
python scripts/art_coverage.py <file.csv> country Kenya [--since 2015]
python scripts/art_coverage.py <file.csv> trend [--region "South-East Asia"]
python scripts/art_coverage.py <file.csv> change [--year 2023] [--region Africa] [--top 5]
python scripts/art_coverage.py <file.csv> gap [--year 2023] [--target 95]
python scripts/art_coverage.py <file.csv> export --year 2023 --region Africa --out africa-2023.csv
```

Add `--json` to any analysis command when you need to chain results. Omit `--year` for the latest year in the file. Region names are the WHO regions: Africa, Americas, Eastern Mediterranean, Europe, South-East Asia, Western Pacific.

## Interpretation rules (important)

- **Midpoints**: when WHO publishes only a low and high bound, the script uses the midpoint and flags the row. Always mention this when a flagged row appears in your answer.
- **Unweighted means**: regional and global averages are the mean of country values, not population-weighted. Say "average across countries", never "share of people on treatment".
- **Changing country sets**: early years include fewer countries, so long-run means are not like-for-like. Prefer per-country series or the `change` command for trend claims.
- **Intervals**: WHO estimates are uncertain. Do not call a 2-point difference meaningful when the intervals overlap.
- **Scope**: this is modelled WHO estimate data, not clinical or surveillance data. Do not give medical advice.

## Output format

Answer with: (1) a one-sentence finding, (2) a compact table or list of the key numbers, (3) caveats from the rules above that apply, (4) the source line the script prints. Keep to what the script returned.

## More

- `references/data-format.md`: expected columns and how rows are cleaned.
- `references/methodology.md`: exact calculations, matching the open-source dashboard.
- `examples/`: a small synthetic test file and sample outputs.

## Data terms and disclaimer

This skill contains no WHO data and is not affiliated with, endorsed by or approved by the World Health Organization. You supply your own export and are responsible for following the terms of the WHO site it came from (data.who.int datasets are generally CC BY 4.0 with attribution, while the older GHO site has its own terms of use). Credit the data as its metadata says, and do not present results as WHO publications or use WHO's name or emblem as your own branding.
