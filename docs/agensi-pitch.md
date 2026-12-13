# Agensi listing pack: HIV Indicator Analyst (free listing)

Everything below is written to Agensi's published rules (Terms 6.2-6.4, creator checklist, security scan guide). Verify against the live dashboard form before submitting, since the submit form itself is login-gated and was not readable.

## Submission checklist

- [x] Zip has one top-level folder with SKILL.md at its root (`python tools/build_skill_zip.py` enforces this and text-only, no junk, no symlinks)
- [x] SKILL.md has valid YAML frontmatter: slug `name`, trigger-style `description` with 5 phrases
- [x] Body has specific instructions and a defined output format
- [x] Supporting files: references/ (2), examples/ (2), scripts/ (1), README.md
- [x] No secrets, no network calls, no env var reads, no obfuscation, no downloads (clean against all 8 scan checks by design)
- [x] At least three real capabilities, each backed by a file (7 subcommands in scripts/art_coverage.py)
- [x] Original work with a verified test suite (16 tests, incl. cross-checks against the dashboard)
- [ ] You: connect payout (Stripe, or Zoneless USDC if your country is unsupported)
- [ ] You: install the zip in Claude Code and one more agent and run each command once (the checklist asks for this)
- [ ] You: have one other person try it
- [ ] You: confirm WHO data terms (see Risks)

## Listing fields

**Name:** hiv-indicator-analyst  (no "WHO" in the name: WHO's terms require written approval to use its name or emblem. Check it is not taken or 80% similar to another creator's)

**Short pitch (one line):** Ask your agent for an HIV country briefing, ranking or comparison and get cited, reproducible numbers from a WHO export, not guesses.

**Description (no outside links, no refund terms, per Terms 6.3/6.3a):**

> Turns an HIV indicator export from WHO's Global Health Observatory into accurate answers inside your agent. Not affiliated with or endorsed by WHO; bring your own export.
>
> What it does:
> - Writes a country briefing: value and WHO interval, rank in region, change vs last year and 5 years ago, gap to the 90% ART coverage target, nearest regional peers
> - Summarizes any year and region: mean, median, highest, lowest, and how many countries reach 90% and 95%
> - Ranks the top or bottom countries and compares several countries over time
> - Shows regional and global trends and the biggest year-over-year movers
> - Lists countries below a target with the gap in points
> - Handles percentage and count indicators, multi-indicator files, and sex or age breakdowns
> - Exports any filtered slice to CSV
>
> Numbers come from a bundled offline script (Python standard library only, no API keys, no network), so every answer is reproducible. It flags midpoint estimates, warns that averages are unweighted, and will not overstate differences inside WHO intervals. A 30-second `selfcheck` command confirms the install. Built for public health analysts, NGO and donor program staff, students, journalists and health-data developers.

**Tags:** hiv, art, public-health, data-analysis, global-health, epidemiology, csv, reporting

**Category (closest fit on Agensi):** Data and analytics, or the nearest option shown on the form.

**Supported agents:** Claude Code, Codex, Cursor (SKILL.md based). Only claim ones you tested.

## Pricing

| Option | When | Why |
|---|---|---|
| Free (chosen) | Now | Zero sales history. Agensi says free skills build reputation and traffic, and a free listing needs no payout setup. The skill also earns "works well" and tool-run ranking signals. |
| $5 | After a handful of installs and one review | $5 is the card-payment threshold; under $5 is credit-only. A niche single-purpose skill sits at the bottom of Agensi's "$5-15 for solid single-purpose" band. |
| $9-15 | Only after adding more indicators (see Roadmap) | Needs a clearly bigger time saving to justify it. |

Be realistic: the audience is small and a capable agent can already run pandas on a CSV. What you sell is a verified method, edge-case rules and speed, not data. Expect a trickle, not Agensi's "$29 x 100 sales" example. The real return is likely portfolio credibility, reach, and a funnel to your dashboard.

## Positioning (why someone picks this over "just ask the agent")

1. **Verified**: calculation logic is tested against a live production dashboard.
2. **Safe defaults**: midpoint flags, unweighted-mean warnings, interval-aware wording. A generic agent will skip these.
3. **Zero setup**: stdlib Python, no pip, no keys, runs offline.
4. **Domain framing**: UNAIDS 95-95-95 targets (90% ART coverage benchmark), WHO region names, the shape of the GHO export.

## Roadmap

Done: multi-indicator and breakdown support, `brief`, `compare`, `selfcheck`, install-report issue template, dashboard footer link.

Honest limit: only ART coverage is verified on real WHO data. Next, download 2-3 other HIV country indicators (e.g. new infections, viral suppression, PMTCT coverage) from the GHO or data.who.int, run each command, and add a real-data test per indicator (kept out of the package). Then you can claim them in the listing.

Later: a `slides` command producing a one-slide country summary, chart output, and a paid "pro" tier only if you pull from data.who.int datasets whose metadata allows it.

## Funnel and install check

- Dashboard footer has "Use in your AI agent". It links to the skill folder on GitHub now. When the Agensi listing is live, set the `SKILL_URL` environment variable on Render to the listing URL (no code change).
- GitHub README links back to the dashboard and the skill; the listing text cannot carry outside links, so the README is where the Agensi link lives.
- Install check: users run `selfcheck` (offline, no telemetry; telemetry would trip Agensi's network scan and is unethical without consent). Report-back is voluntary through the "Skill install report" issue template. Ask your first 5 users directly.

## Launch plan (from Agensi's own marketing guidance)

1. 45-second screen recording: "Which African countries are below 90%?" answered end to end. Post on LinkedIn, X, and the public-health/data-science communities.
2. Short how-to post: "Analyzing WHO HIV data with Claude Code in 3 prompts".
3. Add an Agensi badge and a "Use as an agent skill" section to the GitHub README.
4. Post on the Agensi Skill Request Board if a matching request exists.
5. Ship small updates and announce them; updates with clean scans can auto-approve.

## Risks to resolve before charging money

1. **WHO data terms (checked, corrected).** CC BY-NC-SA 3.0 IGO applies to WHO *publications*, not datasets. data.who.int datasets are CC BY 4.0 by default (check each dataset's metadata; no commercial limit; credit as the metadata says; no de-anonymising; no WHO name or emblem without written approval). The older who.int/GHO terms are stricter: use "for public health purposes", and clause 5 bars selling or transferring the datasets or using them to promote a commercial business. Decisions: no WHO rows in the package (buyers bring their own export and own their compliance); "WHO" kept out of the product name, logo and marketing; plain factual wording only ("works with exports from WHO's Global Health Observatory"); explicit non-affiliation notice in SKILL.md and README.
2. **Agensi 30-day money-back guarantee (Terms 5.5)** applies if the skill "does not do what its page promises." Keep the description factual.
3. **Originality**: "Repackaged free skills get rejected." This skill is original code, not a repackage of a free skill.
4. **Not medical advice.** SKILL.md says so; keep it.
5. **Agensi terms are dated 3 Dec 2026** and the split can change on 30 days' notice.
