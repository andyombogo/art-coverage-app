---
name: hiv-indicator-analyst
description: Analyze HIV country indicators from a WHO Global Health Observatory CSV export, with cited, reproducible numbers. Use when the user asks to "analyze HIV treatment coverage", "rank countries by ART coverage", "write a country briefing on HIV", "compare HIV indicators between countries", "which countries are below the 90% ART target", "show the HIV trend for a country or region", or "export an HIV indicator slice as CSV". Handles percentage and count indicators and sex or age breakdowns. Best verified on ART coverage (HIV_ARTCOVERAGE).
---

# HIV Indicator Analyst

Turns a WHO Global Health Observatory (GHO) country-level CSV export into accurate, cited answers about HIV indicators such as ART coverage. Numbers come from a bundled, offline, read-only script, so results are reproducible and never invented.

## What this skill does

1. **Brief** one country: value and WHO interval, rank in its region and the file, change vs prior year and vs 5 years earlier, gap to target, nearest regional peers.
2. **Summarize** a year and region: count, mean, median, highest, lowest, prior-year change (plus 90% and 95% counts for percentage indicators).
3. **Rank** the highest or lowest countries with WHO intervals.
4. **Compare** several countries side by side over time.
5. **Profile** one country's full series.
6. **Trend** the regional or global mean across years.
7. **Find movers**: biggest increases and decreases year over year.
8. **Gap analysis**: countries below a target and by how much (90% default for ART coverage).
9. **Export** a filtered slice to CSV.

## Before you start

1. Run `python scripts/art_coverage.py selfcheck` once. It must print "selfcheck passed". If it fails, tell the user their Python (3.9+) or install is broken and stop.
2. Ask for the path to a GHO CSV export. If they have none, say to download the indicator as CSV from the WHO Global Health Observatory or data.who.int. Do not fetch it yourself and do not guess a file.
3. If the file holds several indicators, run `indicators` and ask which one, or pass `--indicator CODE`. If it has sex or age breakdowns the script defaults to a total row ("Both sexes", "Total", "All ages"); otherwise it lists the options and you pass `--dim`.
4. Never fabricate values. If the script errors or a country is missing, say so.

## How to run

Python 3.9+ standard library only. Reads only the CSV you point it at; writes a file only for `export`.

```
python scripts/art_coverage.py selfcheck
python scripts/art_coverage.py <file.csv> indicators
python scripts/art_coverage.py <file.csv> brief Kenya [--year 2023] [--target 90]
python scripts/art_coverage.py <file.csv> summary [--year 2023] [--region Africa]
python scripts/art_coverage.py <file.csv> rank [--year 2023] [--region Africa] [--top 10] [--bottom]
python scripts/art_coverage.py <file.csv> compare Kenya Uganda Rwanda [--since 2015]
python scripts/art_coverage.py <file.csv> country Kenya [--since 2015]
python scripts/art_coverage.py <file.csv> trend [--region "South-East Asia"]
python scripts/art_coverage.py <file.csv> change [--year 2023] [--region Africa] [--top 5]
python scripts/art_coverage.py <file.csv> gap [--year 2023] [--target 90]
python scripts/art_coverage.py <file.csv> export --year 2023 --region Africa --out africa-2023.csv
```

Shared options on every analysis command: `--json`, `--indicator CODE_OR_NAME`, `--dim "Female"`. Omit `--year` for the latest year. Regions are WHO regions: Africa, Americas, Eastern Mediterranean, Europe, South-East Asia, Western Pacific.

## Interpretation rules (important)

- **Midpoints**: when only low and high bounds exist, the script uses the midpoint and flags the row. Always say so when a flagged row appears in your answer.
- **Unweighted means**: regional and global averages are the mean of country values, not population-weighted. Say "average across countries". For count indicators a mean of countries is rarely meaningful; prefer rank, country and compare.
- **Changing country sets**: early years have fewer countries, so long-run means are not like-for-like. Prefer per-country series or `change` for trend claims.
- **Intervals**: WHO estimates are uncertain. Do not call a difference meaningful when the intervals overlap.
- **Targets**: only ART coverage has a built-in target (90, see references/methodology.md). For anything else pass `--target`.
- **Scope**: modelled WHO estimates, not clinical or surveillance data. Do not give medical advice.
- **Verification level**: verified against real data for ART coverage. Other indicators use the same export layout and are covered by synthetic tests; sanity-check unfamiliar ones.

## Output format

Answer with: (1) a one-sentence finding, (2) a compact table or list of the key numbers, (3) the caveats above that apply, (4) the source line the script prints. Keep to what the script returned.

## More

- `references/data-format.md`: expected columns, cleaning rules, breakdown handling.
- `references/methodology.md`: exact calculations.
- `examples/`: synthetic test files and sample outputs. Real WHO data is not bundled.

## Data terms and disclaimer

This skill contains no WHO data and is not affiliated with, endorsed by or approved by the World Health Organization. You supply your own export and are responsible for following the terms of the WHO site it came from (data.who.int datasets are generally CC BY 4.0 with attribution; the older GHO site has its own terms of use). Credit the data as its metadata says, and do not present results as WHO publications or use WHO's name or emblem as your own branding.

## Help and feedback

If it works (or does not), the author wants to hear: open an "install report" issue at github.com/andyombogo/art-coverage-app.
