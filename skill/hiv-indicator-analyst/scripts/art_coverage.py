#!/usr/bin/env python3
"""HIV country-indicator analyzer for WHO GHO CSV exports. Stdlib only, offline, read-only.

Works on any Global Health Observatory country-level export with the standard columns
(one row per country-year). Best verified on HIV_ARTCOVERAGE (ART coverage, %).

Usage:
    python art_coverage.py selfcheck
    python art_coverage.py FILE.csv indicators
    python art_coverage.py FILE.csv summary  [--year Y] [--region R]
    python art_coverage.py FILE.csv rank     [--year Y] [--region R] [--top N] [--bottom]
    python art_coverage.py FILE.csv country  NAME [--since Y]
    python art_coverage.py FILE.csv brief    NAME [--year Y]
    python art_coverage.py FILE.csv compare  NAME NAME ... [--since Y]
    python art_coverage.py FILE.csv trend    [--region R]
    python art_coverage.py FILE.csv change   [--year Y] [--region R] [--top N]
    python art_coverage.py FILE.csv gap      [--year Y] [--region R] [--target T]
    python art_coverage.py FILE.csv export   [--year Y] [--region R] --out FILE.csv
Shared options: --json, --indicator CODE_OR_NAME, --dim "Both sexes"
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
TOTAL_LABELS = {"both sexes", "total", "all ages", "all", "overall"}
DEFAULT_TARGETS = {"HIV_ARTCOVERAGE": 90.0}
SKILL_DIR = Path(__file__).resolve().parent.parent


def num(value):
    try:
        return float(value) if value not in (None, "") else None
    except ValueError:
        return None


def fail(message):
    sys.exit(f"error: {message}")


def read_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = [c for c in REQUIRED if c not in (reader.fieldnames or [])]
        if missing:
            fail(f"not a WHO GHO country export, missing columns: {', '.join(missing)}")
        return [r for r in reader if (r.get("Location type") or "Country") == "Country"]


def indicator_catalog(raw):
    seen = {}
    for r in raw:
        code = r.get("IndicatorCode") or ""
        seen.setdefault(code, r.get("Indicator") or code or "unknown indicator")
    return seen


def choose_indicator(raw, wanted):
    catalog = indicator_catalog(raw)
    if wanted:
        hits = [c for c, n in catalog.items() if wanted.lower() == c.lower() or wanted.lower() in n.lower()]
        if len(hits) != 1:
            options = "; ".join(f"{c} = {n}" for c, n in catalog.items())
            fail(f"--indicator '{wanted}' matched {len(hits)} indicators. Options: {options}")
        code = hits[0]
    elif len(catalog) > 1:
        options = "; ".join(f"{c} = {n}" for c, n in catalog.items())
        fail(f"file holds {len(catalog)} indicators; pick one with --indicator. Options: {options}")
    else:
        code = next(iter(catalog))
    return code, catalog[code]


def choose_dim(raw, wanted):
    values = sorted({r.get("Dim1") or "" for r in raw} - {""})
    if len(values) <= 1 and not wanted:
        return None
    if wanted:
        hits = [v for v in values if v.lower() == wanted.lower()]
        if not hits:
            fail(f"--dim '{wanted}' not found. Options: {', '.join(values)}")
        return hits[0]
    totals = [v for v in values if v.lower() in TOTAL_LABELS]
    if totals:
        return totals[0]
    fail(f"file has breakdowns by Dim1; pick one with --dim. Options: {', '.join(values)}")


def load(path, indicator=None, dim=None):
    """Return (records, meta). Records are clean country-year values."""
    raw = read_rows(path)
    code, name = choose_indicator(raw, indicator)
    raw = [r for r in raw if (r.get("IndicatorCode") or "") == code]
    chosen_dim = choose_dim(raw, dim)
    if chosen_dim:
        raw = [r for r in raw if (r.get("Dim1") or "") == chosen_dim]
    rows = []
    for r in raw:
        point, low, high = (num(r["FactValueNumeric"]), num(r["FactValueNumericLow"]),
                            num(r["FactValueNumericHigh"]))
        bounds = [v for v in (low, high) if v is not None]
        value = point if point is not None else (sum(bounds) / len(bounds) if bounds else None)
        year = num(r["Period"])
        if value is None or year is None or not r["Location"]:
            continue
        rows.append({"country": r["Location"], "iso3": r.get("SpatialDimValueCode", ""),
                     "region": r["ParentLocation"] or "Unspecified", "year": int(year),
                     "value": round(value, 1),
                     "low": round(low if low is not None else value, 1),
                     "high": round(high if high is not None else value, 1),
                     "midpoint": point is None and bool(bounds)})
    if not rows:
        fail("no usable country records found for that selection")
    percent = "%" in name or "percent" in name.lower()
    meta = {"code": code, "name": name, "dim": chosen_dim, "percent": percent,
            "unit": "%" if percent else "", "target": DEFAULT_TARGETS.get(code)}
    return rows, meta


def cite(meta):
    dim = f", breakdown: {meta['dim']}" if meta["dim"] else ""
    return (f"Source: WHO Global Health Observatory export, indicator {meta['code'] or 'unknown'} "
            f"({meta['name']}{dim}). Country values are unweighted means unless stated. "
            "Credit the data as its WHO metadata requires.")


def pick(rows, year=None, region=None):
    year = year or max(r["year"] for r in rows)
    if region and region.lower() != "all":
        names = {r["region"].lower(): r["region"] for r in rows}
        if region.lower() not in names:
            fail(f"unknown region '{region}'. Options: {', '.join(sorted(names.values()))}")
        region = names[region.lower()]
    else:
        region = "All"
    subset = [r for r in rows if r["year"] == year and (region == "All" or r["region"] == region)]
    if not subset:
        fail(f"no records for year {year}, region {region}")
    return year, region, subset


def prior_year(rows, year):
    earlier = sorted({r["year"] for r in rows if r["year"] < year})
    return earlier[-1] if earlier else None


def fmt_row(r, m):
    flag = " (midpoint of interval)" if r["midpoint"] else ""
    return f"{r['country']} ({r['region']}): {r['value']}{m['unit']} [{r['low']}-{r['high']}]{flag}"


def find_country(rows, name):
    hits = [r for r in rows if r["country"].lower() == name.lower() or r["iso3"].lower() == name.lower()]
    if not hits:
        close = sorted({r["country"] for r in rows if name.lower() in r["country"].lower()})
        fail(f"country '{name}' not found." + (f" Did you mean: {', '.join(close)}?" if close else ""))
    return hits


def cmd_indicators(path, a):
    catalog = indicator_catalog(read_rows(path))
    if a.json:
        return catalog
    return "\n".join(["# Indicators in this file", ""] + [f"- {c}: {n}" for c, n in catalog.items()])


def cmd_summary(rows, m, a):
    year, region, subset = pick(rows, a.year, a.region)
    values = [r["value"] for r in subset]
    ordered = sorted(subset, key=lambda r: r["value"], reverse=True)
    out = {"indicator": m["name"], "year": year, "region": region, "countries": len(subset),
           "mean": round(statistics.mean(values), 1), "median": round(statistics.median(values), 1),
           "min": ordered[-1], "max": ordered[0], "midpoint_estimates": sum(r["midpoint"] for r in subset)}
    if m["percent"]:
        out["at_or_above_90"] = sum(v >= 90 for v in values)
        out["at_or_above_95"] = sum(v >= 95 for v in values)
    py = prior_year(rows, year)
    if py:
        prev = {r["country"]: r["value"] for r in rows if r["year"] == py}
        deltas = [r["value"] - prev[r["country"]] for r in subset if r["country"] in prev]
        if deltas:
            out["mean_change_vs_prior"] = {"prior_year": py, "points": round(statistics.mean(deltas), 1),
                                           "comparable_countries": len(deltas)}
    if a.json:
        return out
    u = m["unit"]
    lines = [f"# {m['name']}: {region}, {year}", "", f"- Countries: {out['countries']}",
             f"- Mean: {out['mean']}{u}  Median: {out['median']}{u}",
             f"- Highest: {fmt_row(out['max'], m)}", f"- Lowest: {fmt_row(out['min'], m)}"]
    if m["percent"]:
        lines.append(f"- Countries at or above 90%: {out['at_or_above_90']}; at or above 95%: {out['at_or_above_95']}")
    lines.append(f"- Midpoint-estimated rows: {out['midpoint_estimates']}")
    if "mean_change_vs_prior" in out:
        c = out["mean_change_vs_prior"]
        lines.append(f"- Mean change vs {c['prior_year']}: {c['points']:+.1f} "
                     f"({c['comparable_countries']} comparable countries)")
    return "\n".join(lines + ["", cite(m)])


def cmd_rank(rows, m, a):
    year, region, subset = pick(rows, a.year, a.region)
    ordered = sorted(subset, key=lambda r: r["value"], reverse=not a.bottom)[:a.top]
    if a.json:
        return {"year": year, "region": region, "order": "bottom" if a.bottom else "top", "rows": ordered}
    lines = [f"# {'Lowest' if a.bottom else 'Highest'} {len(ordered)}: {m['name']}, {region}, {year}", ""]
    lines += [f"{i}. {fmt_row(r, m)}" for i, r in enumerate(ordered, 1)]
    return "\n".join(lines + ["", cite(m)])


def cmd_country(rows, m, a):
    matches = find_country(rows, a.name)
    series = sorted((r for r in matches if r["year"] >= (a.since or 0)), key=lambda r: r["year"])
    if a.json:
        return series
    lines = [f"# {series[0]['country']}: {m['name']}", ""]
    lines += [f"- {r['year']}: {r['value']}{m['unit']} [{r['low']}-{r['high']}]"
              f"{' *midpoint*' if r['midpoint'] else ''}" for r in series]
    return "\n".join(lines + ["", cite(m)])


def standing(rows, country_row):
    same_year = [r for r in rows if r["year"] == country_row["year"]]
    region = [r for r in same_year if r["region"] == country_row["region"]]

    def rank_in(group):
        return 1 + sum(r["value"] > country_row["value"] for r in group)

    return {"global_rank": rank_in(same_year), "global_n": len(same_year),
            "region_rank": rank_in(region), "region_n": len(region),
            "region_mean": round(statistics.mean(r["value"] for r in region), 1),
            "global_mean": round(statistics.mean(r["value"] for r in same_year), 1)}


def cmd_brief(rows, m, a):
    series = sorted(find_country(rows, a.name), key=lambda r: r["year"])
    year = a.year or series[-1]["year"]
    current = [r for r in series if r["year"] == year]
    if not current:
        fail(f"no {a.name} data for {year}. Years available: {series[0]['year']}-{series[-1]['year']}")
    now = current[0]
    st = standing(rows, now)
    earlier = [r for r in series if r["year"] < year]
    five = [r for r in earlier if r["year"] <= year - 5]
    out = {"country": now["country"], "region": now["region"], "year": year, "indicator": m["name"],
           "value": now["value"], "interval": [now["low"], now["high"]], "midpoint": now["midpoint"],
           "standing": st, "vs_prior": None, "vs_five_years": None, "gap_to_target": None}
    if earlier:
        out["vs_prior"] = {"year": earlier[-1]["year"], "change": round(now["value"] - earlier[-1]["value"], 1)}
    if five:
        out["vs_five_years"] = {"year": five[-1]["year"], "change": round(now["value"] - five[-1]["value"], 1)}
    target = a.target if a.target is not None else m["target"]
    if target is not None:
        out["gap_to_target"] = {"target": target, "points": round(target - now["value"], 1)}
    peers = sorted((r for r in rows if r["year"] == year and r["region"] == now["region"]
                    and r["country"] != now["country"]), key=lambda r: abs(r["value"] - now["value"]))[:3]
    out["nearest_peers"] = [{"country": r["country"], "value": r["value"]} for r in peers]
    if a.json:
        return out
    u = m["unit"]
    lines = [f"# {now['country']} briefing: {m['name']} ({year})", "",
             f"- Value: {now['value']}{u} (WHO interval {now['low']}-{now['high']})"
             f"{' [midpoint estimate]' if now['midpoint'] else ''}",
             f"- Rank: {st['region_rank']} of {st['region_n']} in {now['region']}; "
             f"{st['global_rank']} of {st['global_n']} in this file",
             f"- Region mean {st['region_mean']}{u}; file mean {st['global_mean']}{u}"]
    for key, label in (("vs_prior", "Change vs"), ("vs_five_years", "Change vs")):
        if out[key]:
            lines.append(f"- {label} {out[key]['year']}: {out[key]['change']:+.1f}")
    if out["gap_to_target"]:
        g = out["gap_to_target"]
        verdict = "meets" if g["points"] <= 0 else f"is {g['points']} points below"
        lines.append(f"- {now['country']} {verdict} the {g['target']:g}{u} target")
    if peers:
        lines.append("- Nearest regional peers: "
                     + ", ".join(f"{p['country']} {p['value']}{u}" for p in out["nearest_peers"]))
    lines += ["", "Caveat: differences smaller than the WHO interval width are not meaningful.", "", cite(m)]
    return "\n".join(lines)


def cmd_compare(rows, m, a):
    table = {}
    for name in a.names:
        hits = find_country(rows, name)
        table[hits[0]["country"]] = {r["year"]: r["value"] for r in hits if r["year"] >= (a.since or 0)}
    years = sorted({y for s in table.values() for y in s})
    if a.json:
        return {"indicator": m["name"], "series": table}
    lines = [f"# {m['name']}: comparison", "", "| Year | " + " | ".join(table) + " |",
             "|---|" + "---|" * len(table)]
    for y in years:
        lines.append(f"| {y} | " + " | ".join(str(s.get(y, "-")) for s in table.values()) + " |")
    return "\n".join(lines + ["", cite(m)])


def cmd_trend(rows, m, a):
    _, region, _ = pick(rows, None, a.region)
    series = []
    for y in sorted({r["year"] for r in rows}):
        vals = [r["value"] for r in rows if r["year"] == y and (region == "All" or r["region"] == region)]
        if vals:
            series.append({"year": y, "mean": round(statistics.mean(vals), 1), "countries": len(vals)})
    if a.json:
        return {"region": region, "series": series}
    lines = [f"# Mean trend, {m['name']}: {region}", "", "| Year | Mean | Countries |", "|---|---|---|"]
    lines += [f"| {s['year']} | {s['mean']}{m['unit']} | {s['countries']} |" for s in series]
    lines += ["", "Note: the country set changes across years, so early-year means are not like-for-like."]
    return "\n".join(lines + ["", cite(m)])


def cmd_change(rows, m, a):
    year, region, subset = pick(rows, a.year, a.region)
    py = prior_year(rows, year)
    if not py:
        fail("no earlier year available to compare")
    prev = {r["country"]: r["value"] for r in rows if r["year"] == py}
    changes = sorted(({"country": r["country"], "region": r["region"], "from": prev[r["country"]],
                       "to": r["value"], "change": round(r["value"] - prev[r["country"]], 1)}
                      for r in subset if r["country"] in prev), key=lambda c: c["change"], reverse=True)
    if a.json:
        return {"year": year, "prior_year": py, "region": region, "changes": changes}

    def show(title, items):
        return [title] + [f"- {c['country']}: {c['from']}{m['unit']} to {c['to']}{m['unit']} ({c['change']:+.1f})"
                          for c in items]

    lines = [f"# Change {py} to {year}, {m['name']}: {region}", ""]
    lines += show("Largest increases", changes[:a.top]) + [""] + show("Largest decreases", changes[::-1][:a.top])
    return "\n".join(lines + ["", cite(m)])


def cmd_gap(rows, m, a):
    target = a.target if a.target is not None else m["target"]
    if target is None:
        fail("this indicator has no default target; pass --target")
    year, region, subset = pick(rows, a.year, a.region)
    below = sorted((r for r in subset if r["value"] < target), key=lambda r: target - r["value"], reverse=True)
    out = [{**r, "gap": round(target - r["value"], 1)} for r in below]
    if a.json:
        return {"year": year, "region": region, "target": target, "below_target": out}
    lines = [f"# Countries below {target:g}{m['unit']}: {m['name']}, {region}, {year}", "",
             f"{len(out)} of {len(subset)} countries are below target.", ""]
    lines += [f"- {r['country']}: {r['value']}{m['unit']} (gap {r['gap']})" for r in out[:a.top]]
    return "\n".join(lines + ["", cite(m)])


def cmd_export(rows, m, a):
    year, region, subset = pick(rows, a.year, a.region)
    with open(a.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Location", "Region", "Period", "Value", "Low", "High", "UsesMidpointEstimate"])
        for r in sorted(subset, key=lambda r: r["value"], reverse=True):
            writer.writerow([r["country"], r["region"], r["year"], r["value"], r["low"], r["high"], r["midpoint"]])
    return f"Wrote {len(subset)} rows to {a.out}"


def selfcheck():
    """Offline install check on the bundled synthetic sample. Exit 0 only if everything agrees."""
    sample = SKILL_DIR / "examples" / "synthetic-sample.csv"
    checks = [("python >= 3.9", sys.version_info >= (3, 9)), ("sample file present", sample.is_file())]
    if sample.is_file():
        rows, meta = load(sample)
        _, _, subset = pick(rows, 2023, None)
        mean = round(statistics.mean(r["value"] for r in subset), 1)
        gamma = [r for r in rows if r["country"] == "Gammaland" and r["year"] == 2022][0]
        checks += [("mean 2023 is 72.8", mean == 72.8),
                   ("midpoint rule applied", gamma["value"] == 55.0 and gamma["midpoint"]),
                   ("indicator detected", meta["code"] == "HIV_ARTCOVERAGE")]
    for label, ok in checks:
        print(f"[{'ok' if ok else 'FAIL'}] {label}")
    if all(ok for _, ok in checks):
        print(f"selfcheck passed (Python {sys.version.split()[0]}). The skill is installed correctly.")
        return 0
    print("selfcheck FAILED. Reinstall the skill folder and check Python 3.9+ is on PATH.")
    return 1


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv_file")
    sub = p.add_subparsers(dest="command", required=True)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--json", action="store_true")
    shared.add_argument("--indicator")
    shared.add_argument("--dim")

    def add(name, func, year_region=True):
        s = sub.add_parser(name, parents=[shared])
        s.set_defaults(func=func)
        if year_region:
            s.add_argument("--year", type=int)
            s.add_argument("--region")
        return s

    sub.add_parser("indicators", parents=[shared]).set_defaults(func=cmd_indicators)
    add("summary", cmd_summary)
    s = add("rank", cmd_rank)
    s.add_argument("--top", type=int, default=10)
    s.add_argument("--bottom", action="store_true")
    s = add("country", cmd_country, False)
    s.add_argument("name")
    s.add_argument("--since", type=int)
    s = add("brief", cmd_brief, False)
    s.add_argument("name")
    s.add_argument("--year", type=int)
    s.add_argument("--target", type=float)
    s = add("compare", cmd_compare, False)
    s.add_argument("names", nargs="+")
    s.add_argument("--since", type=int)
    s = add("trend", cmd_trend, False)
    s.add_argument("--region")
    s = add("change", cmd_change)
    s.add_argument("--top", type=int, default=5)
    s = add("gap", cmd_gap)
    s.add_argument("--target", type=float)
    s.add_argument("--top", type=int, default=15)
    s = add("export", cmd_export)
    s.add_argument("--out", required=True)
    return p


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["selfcheck"]:
        sys.exit(selfcheck())
    args = build_parser().parse_args(argv)
    if not Path(args.csv_file).is_file():
        fail(f"file not found: {args.csv_file}")
    if args.command == "indicators":
        result = cmd_indicators(args.csv_file, args)
    else:
        rows, meta = load(args.csv_file, args.indicator, args.dim)
        result = args.func(rows, meta, args)
    print(json.dumps(result, indent=2) if isinstance(result, (dict, list)) else result)


if __name__ == "__main__":
    main()
