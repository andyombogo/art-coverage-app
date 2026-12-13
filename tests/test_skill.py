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

SKILL_DIR = Path(__file__).resolve().parents[1] / "skill" / "art-coverage-analyst"
DATA = Path(__file__).resolve().parents[1] / "data.csv"
SAMPLE = SKILL_DIR / "examples" / "synthetic-sample.csv"

sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("art_coverage", SKILL_DIR / "scripts" / "art_coverage.py")
art = importlib.util.module_from_spec(spec)
spec.loader.exec_module(art)


def test_loader_matches_dashboard_row_count():
    assert len(art.load(DATA)) == len(load_art_coverage_data())


@pytest.mark.parametrize("region", ["All", "Africa", "Europe"])
def test_mean_matches_dashboard(region):
    rows = art.load(DATA)
    _, _, subset = art.pick(rows, 2023, region)
    expected = build_snapshot(load_art_coverage_data(), year=2023, region=region)["coverage_value"].mean()
    assert round(statistics.mean(r["value"] for r in subset), 3) == round(expected, 3)


def test_year_change_matches_dashboard():
    rows = art.load(DATA)
    changes = art.cmd_change(rows, art.build_parser().parse_args([str(DATA), "change", "--json"]))
    expected = build_year_over_year_changes(load_art_coverage_data(), year=2023, region="All")
    assert len(changes["changes"]) == len(expected)
    assert changes["changes"][0]["change"] == expected.iloc[0]["change"]


def test_synthetic_midpoint_and_change(capsys):
    art.main([str(SAMPLE), "summary", "--json"])
    out = capsys.readouterr().out
    assert '"mean": 72.8' in out
    assert '"points": 7.8' in out


def test_midpoint_flagged():
    rows = art.load(SAMPLE)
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
    assert out.read_text().splitlines()[0].startswith("Location,Region,Period,Coverage")
    assert len(out.read_text().splitlines()) == 5
