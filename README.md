# WHO ART Coverage Dashboard

<p align="center">
  <a href="https://art-coverage-dashboard.onrender.com">
    <img src="docs/assets/github-hero-banner.svg" alt="WHO ART Coverage Dashboard banner">
  </a>
</p>

[![Live on Render](https://img.shields.io/badge/Live%20Demo-Render-0b6e69?style=for-the-badge)](https://art-coverage-dashboard.onrender.com)
[![CI](https://img.shields.io/github/actions/workflow/status/andyombogo/art-coverage-app/python-app.yml?branch=master&style=for-the-badge&label=CI)](https://github.com/andyombogo/art-coverage-app/actions/workflows/python-app.yml)
[![Get the AI skill on Agensi](https://img.shields.io/badge/AI%20Skill-Get%20it%20free%20on%20Agensi-6d28d9?style=for-the-badge)](https://www.agensi.io/skills/hiv-indicator-analyst)

Interactive Flask dashboard for exploring WHO antiretroviral therapy (ART) coverage estimates by country, region, and year.

## Preview

| Overview | Africa 2023 view |
| --- | --- |
| [![Dashboard hero preview](docs/assets/overview-preview.svg)](https://art-coverage-dashboard.onrender.com/#dashboard-overview) | [![Africa 2023 filter and KPI preview](docs/assets/filter-metrics-preview.svg)](https://art-coverage-dashboard.onrender.com/?year=2023&region=Africa#filters-and-kpis) |
| Live entry state with quick export actions and deployment-ready framing. | Focused KPI story for a real region/year slice with summary cards and regional context. |

[![Regional trends preview](docs/assets/regional-trends-preview.svg)](https://art-coverage-dashboard.onrender.com/#regional-trends)

Regional trend storytelling that makes the dashboard feel analytical, not just decorative.

## Live demo

- Dashboard: https://art-coverage-dashboard.onrender.com
- JSON summary example: https://art-coverage-dashboard.onrender.com/api/summary?year=2023&region=Africa
- CSV export example: https://art-coverage-dashboard.onrender.com/download/current-view.csv?year=2023&region=Africa

## Why this repo stands out

- Clean Flask + Plotly app designed for lightweight deployment.
- Real WHO country data with region and year filtering.
- Render-ready Blueprint configuration with CI-gated deploys.
- Downloadable filtered CSV views and a lightweight summary API.
- Cleaner repository structure after removing the old generated map artifacts and shapefiles.

## Best way to explore

1. Start with the live dashboard overview to understand the scope and current data freshness.
2. Switch to `2023` and `Africa` to see the strongest KPI story, which matches the highlighted screenshots above.
3. Use the CSV export and JSON summary links when you want a shareable slice of the current view.

## Dashboard features

- Year and region filters for focused exploration.
- Country-level coverage map using ISO-3 country codes from the WHO dataset.
- Regional trend tracking from 2000 to 2023.
- Year-over-year change view for countries with comparable records.
- Tables for highest- and lowest-coverage geographies.
- One-click export of the filtered country view as CSV.
- JSON summary endpoint for lightweight sharing or integration.
- Methodology panel that explains how missing point estimates are handled.

## Ask your AI agent about HIV data, free

Stop squinting at charts. **[HIV Indicator Analyst](https://www.agensi.io/skills/hiv-indicator-analyst)** is a free agent skill, live on Agensi, that lets Claude Code, Codex or Cursor answer straight from a WHO export:

> "Brief me on Kenya." "Which African countries are below the 90% ART target?" "Compare Kenya, Uganda and Rwanda since 2015."

- **Cited and reproducible:** numbers come from a bundled offline script, not from the model's memory
- **Careful by default:** flags midpoint estimates, warns that averages are unweighted, and won't overstate differences inside WHO intervals
- **Zero setup:** Python standard library only, no API keys, no network
- **Built from this dashboard:** same calculations, test-verified against it

**[Get it free on Agensi](https://www.agensi.io/skills/hiv-indicator-analyst)**, then run the 30-second check: `python scripts/art_coverage.py selfcheck`

Source: [`skill/hiv-indicator-analyst`](skill/hiv-indicator-analyst). Rebuild the zip with `python tools/build_skill_zip.py`. Worked or not? [Open an install report](https://github.com/andyombogo/art-coverage-app/issues/new?template=skill-install-report.md). Not affiliated with or endorsed by WHO.

## Local setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000/`.

## Deploy on Render

This repo includes `render.yaml` so it can be deployed as a Render Blueprint.

Manual Render settings:

- Build command: `pip install -r requirements.txt`
- Start command: `gunicorn app:app`
- Health check path: `/health`
- Python version: pinned via `.python-version`

Recommended path:

1. In Render, click `New +` -> `Blueprint`.
2. Select `andyombogo/art-coverage-app`.
3. Confirm the imported settings from `render.yaml`.
4. Deploy and wait for `/health` to pass.

Because CI is already in place, the Blueprint is configured to deploy only after checks pass. For a step-by-step checklist, see `docs/render-deploy.md`.

## Project structure

- `app.py`: Flask routes and Render-friendly app entrypoint
- `dashboard/data.py`: data loading and dashboard summaries
- `dashboard/visuals.py`: Plotly figure builders
- `templates/index.html`: dashboard layout
- `static/styles.css`: app styling
- `tests/test_app.py`: regression coverage for routes and data helpers
- `skill/hiv-indicator-analyst/`: agent skill package (SKILL.md, script, references, examples)
- `tools/build_skill_zip.py`: builds and validates the skill zip
- `tests/test_skill.py`: verifies the skill script against the dashboard

## Data note

Source: WHO Global Health Observatory, indicator HIV_ARTCOVERAGE. WHO data remains subject to the terms of the WHO site it came from, including attribution. This project is not affiliated with or endorsed by the World Health Organization. The agent skill package contains no WHO data; users supply their own export.


The checked-in source file spans 2000 through 2023 and contains 4,656 WHO rows. After filtering to country observations with usable coverage values, the dashboard works with 3,407 records across 146 countries. When WHO publishes only low and high intervals without a central estimate, the dashboard uses the midpoint for comparative views while still surfacing the original interval in tables and hover states.

## Portfolio tips

- Add `https://art-coverage-dashboard.onrender.com` to the GitHub repo website field.
- Capture screenshots from `#coverage-map`, `#regional-trends`, and `#top-performers`.
- Pin this repo on your GitHub profile once the live link is visible.
- Use `docs/portfolio-copy.md` for a ready-to-paste repo description and pin blurb.




