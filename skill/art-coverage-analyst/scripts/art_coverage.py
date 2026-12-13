#!/usr/bin/env python3
"""WHO ART coverage analyzer. Standard library only, offline, read-only.

Reads a WHO Global Health Observatory export of the indicator
"Estimated antiretroviral therapy coverage among people living with HIV (%)"
(CSV, one row per country-year) and prints a cited, reproducible analysis.

Usage:
    python art_coverage.py FILE.csv summary  [--year Y] [--region R]
    python art_coverage.py FILE.csv rank     [--year Y] [--region R] [--top N] [--bottom]
    python art_coverage.py FILE.csv country  NAME [--since Y]
    python art_coverage.py FILE.csv trend    [--region R]
    python art_coverage.py FILE.csv change   [--year Y] [--region R] [--top N]
    python art_coverage.py FILE.csv gap      [--year Y] [--region R] [--target 95]
    python art_coverage.py FILE.csv export   [--year Y] [--region R] --out FILE.csv
Add --json to any analysis command for machine-readable output.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

REQUIRED = ["Location", "ParentLocation", "Period", "FactValueNumeric",
            "FactValueNumericLow", "FactValueNumericHigh"]
CITATION = ("Source: WHO Global Health Observatory, indicator HIV_ARTCOVERAGE "
            "(estimated ART coverage among people living with HIV, %). "
            "Country values are an unweighted mean unless stated.")


def num(value):
    try:
        return float(value) if value not in (None, "") else None
    except ValueError:
        return None


def load(path):
    """Return clean country-year records. Mirrors the dashboard's loader."""
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = [c for c in REQUIRED if c not in (reader.fieldnames or [])]
        if missing:
            sys.exit(f"error: not a WHO GHO ART export, missing columns: {', '.join(missing)}")
        rows = []
        for raw in reader:
            if (raw.get("Location type") or "Country") != "Country":
                continue
            point, low, high = (num(raw["FactValueNumeric"]), num(raw["FactValueNumericLow"]),
                                num(raw["FactValueNumericHigh"]))
            bounds = [v for v in (low, high) if v is not None]
            estimated = point is None and bool(bounds)
            value = point if point is not None else (sum(bounds) / len(bounds) if bounds else None)
            year = num(raw["Period"])
            if value is None or year is None or not raw["Location"]:
                continue
            rows.append({
                "country": raw["Location"], "iso3": raw.get("SpatialDimValueCode", ""),
                "region": raw["ParentLocation"] or "Unspecified", "year": int(year),
                "value": round(value, 1),
                "low": round(low if low is not None else value, 1),
                "high": round(high if high is not None else value, 1),
                "midpoint": estimated,
            })
    if not rows:
        sys.exit("error: no usable country records found in file")
    return rows


def pick(rows, year=None, region=None):
    year = year or max(r["year"] for r in rows)
    if region and region.lower() != "all":
        names = {r["region"].lower(): r["region"] for r in rows}
        if region.lower() not in names:
            sys.exit(f"error: unknown region '{region}'. Options: {', '.join(sorted(names.values()))}")
        region = names[region.lower()]
    else:
        region = "All"
    subset = [r for r in rows if r["year"] == year and (region == "All" or r["region"] == region)]
    if not subset:
        sys.exit(f"error: no records for year {year}, region {region}")
    return year, region, subset


def prior_year(rows, year):
    earlier = sorted({r["year"] for r in rows if r["year"] < year})
    return earlier[-1] if earlier else None


def fmt_row(r):
    flag = " (midpoint of interval)" if r["midpoint"] else ""
    return f"{r['country']} ({r['region']}): {r['value']}% [{r['low']}-{r['high']}]{flag}"


def cmd_summary(rows, a):
    year, region, subset = pick(rows, a.year, a.region)
    values = [r["value"] for r in subset]
    ordered = sorted(subset, key=lambda r: r["value"], reverse=True)
    out = {"year": year, "region": region, "countries": len(subset),
           "mean": round(statistics.mean(values), 1), "median": round(statistics.median(values), 1),
           "min": ordered[-1], "max": ordered[0],
           "at_or_above_90": sum(v >= 90 for v in values),
           "at_or_above_95": sum(v >= 95 for v in values),
           "midpoint_estimates": sum(r["midpoint"] for r in subset)}
    py = prior_year(rows, year)
    if py:
        prev = {r["country"]: r["value"] for r in rows if r["year"] == py
                and (region == "All" or r["region"] == region)}
        deltas = [r["value"] - prev[r["country"]] for r in subset if r["country"] in prev]
        if deltas:
            out["mean_change_vs_prior"] = {"prior_year": py, "points": round(statistics.mean(deltas), 1),
                                           "comparable_countries": len(deltas)}
    if a.json:
        return out
    lines = [f"# ART coverage summary: {region}, {year}", "",
             f"- Countries: {out['countries']}", f"- Mean: {out['mean']}%  Median: {out['median']}%",
             f"- Highest: {fmt_row(out['max'])}", f"- Lowest: {fmt_row(out['min'])}",
             f"- Countries at or above 90%: {out['at_or_above_90']}; at or above 95%: {out['at_or_above_95']}",
             f"- Midpoint-estimated rows: {out['midpoint_estimates']}"]
    if "mean_change_vs_prior" in out:
        c = out["mean_change_vs_prior"]
        lines.append(f"- Mean change vs {c['prior_year']}: {c['points']:+.1f} pts "
                     f"({c['comparable_countries']} comparable countries)")
    return "\n".join(lines + ["", CITATION])


def cmd_rank(rows, a):
    year, region, subset = pick(rows, a.year, a.region)
    ordered = sorted(subset, key=lambda r: r["value"], reverse=not a.bottom)[:a.top]
    if a.json:
        return {"year": year, "region": region, "order": "bottom" if a.bottom else "top", "rows": ordered}
    lines = [f"# {'Lowest' if a.bottom else 'Highest'} {len(ordered)} ART coverage: {region}, {year}", ""]
    lines += [f"{i}. {fmt_row(r)}" for i, r in enumerate(ordered, 1)]
    return "\n".join(lines + ["", CITATION])


def cmd_country(rows, a):
    matches = [r for r in rows if r["country"].lower() == a.name.lower() or r["iso3"].lower() == a.name.lower()]
    if not matches:
        known = sorted({r["country"] for r in rows if a.name.lower() in r["country"].lower()})
        sys.exit(f"error: country '{a.name}' not found." + (f" Did you mean: {', '.join(known)}?" if known else ""))
    series = sorted((r for r in matches if r["year"] >= (a.since or 0)), key=lambda r: r["year"])
    if a.json:
        return series
    lines = [f"# {series[0]['country']} ART coverage over time", ""]
    lines += [f"- {r['year']}: {r['value']}% [{r['low']}-{r['high']}]{' *midpoint*' if r['midpoint'] else ''}"
              for r in series]
    return "\n".join(lines + ["", CITATION])


def cmd_trend(rows, a):
    _, region, _ = pick(rows, None, a.region)
    years = sorted({r["year"] for r in rows})
    series = []
    for y in years:
        vals = [r["value"] for r in rows if r["year"] == y and (region == "All" or r["region"] == region)]
        if vals:
            series.append({"year": y, "mean": round(statistics.mean(vals), 1), "countries": len(vals)})
    if a.json:
        return {"region": region, "series": series}
    lines = [f"# Mean ART coverage trend: {region}", "", "| Year | Mean % | Countries |", "|---|---|---|"]
    lines += [f"| {s['year']} | {s['mean']} | {s['countries']} |" for s in series]
    lines += ["", "Note: the country set changes across years, so early-year means are not like-for-like."]
    return "\n".join(lines + ["", CITATION])


def cmd_change(rows, a):
    year, region, subset = pick(rows, a.year, a.region)
    py = prior_year(rows, year)
    if not py:
        sys.exit("error: no earlier year available to compare")
    prev = {r["country"]: r["value"] for r in rows if r["year"] == py}
    changes = sorted(({"country": r["country"], "region": r["region"], "from": prev[r["country"]],
                       "to": r["value"], "change": round(r["value"] - prev[r["country"]], 1)}
                      for r in subset if r["country"] in prev), key=lambda c: c["change"], reverse=True)
    if a.json:
        return {"year": year, "prior_year": py, "region": region, "changes": changes}

    def show(title, items):
        return [title] + [f"- {c['country']}: {c['from']}% to {c['to']}% ({c['change']:+.1f} pts)" for c in items]

    lines = [f"# Year-over-year change {py} to {year}: {region}", ""]
    lines += show("Largest gains", changes[:a.top]) + [""] + show("Largest declines", changes[::-1][:a.top])
    return "\n".join(lines + ["", CITATION])


def cmd_gap(rows, a):
    year, region, subset = pick(rows, a.year, a.region)
    below = sorted((r for r in subset if r["value"] < a.target), key=lambda r: a.target - r["value"], reverse=True)
    out = [{**r, "gap_pts": round(a.target - r["value"], 1)} for r in below]
    if a.json:
        return {"year": year, "region": region, "target": a.target, "below_target": out}
    lines = [f"# Countries below the {a.target:g}% ART target: {region}, {year}", "",
             f"{len(out)} of {len(subset)} countries are below target.", ""]
    lines += [f"- {r['country']}: {r['value']}% (gap {r['gap_pts']} pts)" for r in out[:a.top]]
    return "\n".join(lines + ["", CITATION])


def cmd_export(rows, a):
    year, region, subset = pick(rows, a.year, a.region)
    out = Path(a.out)
    with open(out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Location", "Region", "Period", "Coverage", "CoverageLow", "CoverageHigh",
                         "UsesMidpointEstimate"])
        for r in sorted(subset, key=lambda r: r["value"], reverse=True):
            writer.writerow([r["country"], r["region"], r["year"], r["value"], r["low"], r["high"], r["midpoint"]])
    return f"Wrote {len(subset)} rows to {out}"


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv_file")
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, func, **opts):
        s = sub.add_parser(name)
        s.set_defaults(func=func)
        s.add_argument("--json", action="store_true")
        if opts.get("slice", True):
            s.add_argument("--year", type=int)
            s.add_argument("--region")
        return s

    add("summary", cmd_summary)
    s = add("rank", cmd_rank)
    s.add_argument("--top", type=int, default=10)
    s.add_argument("--bottom", action="store_true")
    s = add("country", cmd_country, slice=False)
    s.add_argument("name")
    s.add_argument("--since", type=int)
    s = add("trend", cmd_trend, slice=False)
    s.add_argument("--region")
    s = add("change", cmd_change)
    s.add_argument("--top", type=int, default=5)
    s = add("gap", cmd_gap)
    s.add_argument("--target", type=float, default=95.0)
    s.add_argument("--top", type=int, default=15)
    s = add("export", cmd_export)
    s.add_argument("--out", required=True)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if not Path(args.csv_file).is_file():
        sys.exit(f"error: file not found: {args.csv_file}")
    result = args.func(load(args.csv_file), args)
    print(json.dumps(result, indent=2) if isinstance(result, (dict, list)) else result)


if __name__ == "__main__":
    main()
