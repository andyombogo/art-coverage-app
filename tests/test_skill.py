"""Verifies the standalone Agensi skill script agrees with the dashboard code."""
import importlib.util
import statistics
import sys
from pathlib import Path

import pytest

from dashboard.data import (
    build_snapshot,
    build_year_over_year_changes,
    load_art_coverage_data,
)

SKILL_DIR = Path(__file__).resolve().parents[1] / "skill" / "hiv-indicator-analyst"
DATA = Path(__file__).resolve().parents[1] / "data.csv"
SAMPLE = SKILL_DIR / "examples" / "synthetic-sample.csv"
MULTI = SKILL_DIR / "examples" / "synthetic-multi.csv"

sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("art_coverage", SKILL_DIR / "scripts" / "art_coverage.py")
art = importlib.util.module_from_spec(spec)
spec.loader.exec_module(art)


def test_loader_matches_dashboard_row_count():
    assert len(art.load(DATA)[0]) == len(load_art_coverage_data())


@pytest.mark.parametrize("region", ["All", "Africa", "Europe"])
def test_mean_matches_dashboard(region):
    rows, _ = art.load(DATA)
    _, _, subset = art.pick(rows, 2023, region)
    expected = build_snapshot(load_art_coverage_data(), year=2023, region=region)["coverage_value"].mean()
    assert round(statistics.mean(r["value"] for r in subset), 3) == round(expected, 3)


def test_year_change_matches_dashboard():
    rows, meta = art.load(DATA)
    changes = art.cmd_change(rows, meta, art.build_parser().parse_args([str(DATA), "change", "--json"]))
    expected = build_year_over_year_changes(load_art_coverage_data(), year=2023, region="All")
    assert len(changes["changes"]) == len(expected)
    assert changes["changes"][0]["change"] == expected.iloc[0]["change"]


def test_synthetic_midpoint_and_change(capsys):
    art.main([str(SAMPLE), "summary", "--json"])
    out = capsys.readouterr().out
    assert '"mean": 72.8' in out
    assert '"points": 7.8' in out


def test_midpoint_flagged():
    rows, _ = art.load(SAMPLE)
    gamma = [r for r in rows if r["country"] == "Gammaland" and r["year"] == 2022][0]
    assert gamma["midpoint"] and gamma["value"] == 55.0


def test_bad_inputs_exit_cleanly(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n")
    with pytest.raises(SystemExit):
        art.load(bad)
    with pytest.raises(SystemExit):
        art.main([str(SAMPLE), "summary", "--region", "Narnia"])
    with pytest.raises(SystemExit):
        art.main([str(SAMPLE), "country", "Nowhere"])


def test_export_roundtrip(tmp_path):
    out = tmp_path / "x.csv"
    art.main([str(SAMPLE), "export", "--year", "2023", "--out", str(out)])
    assert out.read_text().splitlines()[0].startswith("Location,Region,Period,Value")
    assert len(out.read_text().splitlines()) == 5


def run(capsys, *argv):
    art.main([str(a) for a in argv])
    return capsys.readouterr().out


def test_selfcheck_passes(capsys):
    with pytest.raises(SystemExit) as exit_info:
        art.main(["selfcheck"])
    assert exit_info.value.code == 0
    assert "selfcheck passed" in capsys.readouterr().out


def test_multi_indicator_requires_choice_and_lists_options(capsys):
    with pytest.raises(SystemExit) as exit_info:
        art.main([str(MULTI), "summary"])
    assert "SYN_COVERAGE" in str(exit_info.value) and "SYN_COUNT" in str(exit_info.value)
    assert "SYN_COUNT" in run(capsys, MULTI, "indicators")


def test_dim_defaults_to_total_and_can_be_overridden(capsys):
    both = run(capsys, MULTI, "country", "Alphaland", "--indicator", "SYN_COVERAGE", "--json")
    female = run(capsys, MULTI, "country", "Alphaland", "--indicator", "SYN_COVERAGE", "--dim", "female", "--json")
    assert '"value": 80.0' in both and '"value": 85.0' in female
    with pytest.raises(SystemExit):
        art.main([str(MULTI), "summary", "--indicator", "SYN_COVERAGE", "--dim", "Nonbinary"])


def test_count_indicator_has_no_percent_or_default_target(capsys):
    out = run(capsys, MULTI, "summary", "--indicator", "SYN_COUNT")
    assert "%" not in out.split("Source:")[0] and "at or above 90" not in out
    with pytest.raises(SystemExit):
        art.main([str(MULTI), "gap", "--indicator", "SYN_COUNT"])
    assert "below 500" in run(capsys, MULTI, "gap", "--indicator", "SYN_COUNT", "--target", 500)


def test_brief_and_compare(capsys):
    brief = run(capsys, SAMPLE, "brief", "Betaland", "--json")
    assert '"global_rank": 4' in brief and '"points": 35.0' in brief
    table = run(capsys, SAMPLE, "compare", "Alphaland", "DDD")
    assert "| 2023 | 80.0 | 96.0 |" in table


def test_real_data_brief_kenya(capsys):
    out = run(capsys, DATA, "brief", "Kenya")
    assert "Kenya briefing" in out and "94.0%" in out
