# Changelog

## Unreleased
- Skill approved and live on Agensi; README and dashboard footer now link to the listing
- Add `skill/hiv-indicator-analyst`, an agent skill (SKILL.md plus offline script) extracted from the dashboard logic
- Widen the skill to any WHO GHO country indicator: multi-indicator files, sex/age breakdowns, count indicators, and new `brief`, `compare`, `indicators` and `selfcheck` commands
- Add dashboard footer link to the skill (override with `SKILL_URL`) and an install-report issue template
- Add `tools/build_skill_zip.py` to build a marketplace-ready zip with structure checks
- Add cross-check tests tying the skill script to the dashboard's calculations
- Add `docs/agensi-pitch.md` listing pack
- Remove the old CHANGELOG, which was an unrelated Natural Earth shapefile changelog
