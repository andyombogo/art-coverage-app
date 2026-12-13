# art-coverage-analyst

An agent skill that analyzes WHO HIV antiretroviral therapy (ART) coverage data. Ask your agent to rank countries, trace a country over time, find the biggest movers or list who is below the 95% target, and get cited numbers from a deterministic offline script instead of guesses.

- Works with Claude Code, Codex, Cursor and other agents that read SKILL.md
- Python 3.9+ standard library only. No installs, no network, no API keys
- Reads your WHO GHO CSV export; writes a file only when you run `export`
- Calculations match the author's open-source ART coverage dashboard and are test-verified against it

Try it without real data: `python scripts/art_coverage.py examples/synthetic-sample.csv summary`

The bundled sample is synthetic. Bring your own WHO export (see references/data-format.md). 
## Data terms and disclaimer

This package contains no WHO data. It is not affiliated with, endorsed by or approved by the World Health Organization. You supply your own export and must follow the terms of the WHO site it came from, including attribution. Do not use WHO's name or emblem as your own branding.
