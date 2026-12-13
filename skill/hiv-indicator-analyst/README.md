# hiv-indicator-analyst

An agent skill that turns a WHO Global Health Observatory HIV indicator export into cited, reproducible answers. Ask your agent for a country briefing, a regional ranking, a country comparison, the biggest movers, or who is below the 90% ART coverage target.

- Works with Claude Code, Codex, Cursor and other agents that read SKILL.md
- Python 3.9+ standard library only. No installs, no network, no API keys
- Any GHO country indicator: percentages or counts, with sex and age breakdowns handled
- Verified against real ART coverage data and the author's open-source dashboard

## Install check (30 seconds)

```
python scripts/art_coverage.py selfcheck
```

It runs offline on a bundled synthetic file and prints `selfcheck passed`. Nothing is sent anywhere. Then try:

```
python scripts/art_coverage.py examples/synthetic-sample.csv brief Betaland
```

Worked or not, an install report helps: github.com/andyombogo/art-coverage-app/issues/new?template=skill-install-report.md

## Data terms and disclaimer

This package contains no WHO data. It is not affiliated with, endorsed by or approved by the World Health Organization. You supply your own export and must follow the terms of the WHO site it came from, including attribution. Do not use WHO's name or emblem as your own branding.
