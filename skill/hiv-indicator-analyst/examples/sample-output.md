# Sample output (synthetic data, not real WHO values)

Command: `python scripts/art_coverage.py examples/synthetic-sample.csv brief Betaland`

```
# Betaland briefing: Estimated antiretroviral therapy coverage among people living with HIV (%) (2023)

- Value: 55.0% (WHO interval 45.0-65.0)
- Rank: 3 of 3 in Testland Region; 4 of 4 in this file
- Region mean 65.0%; file mean 72.8%
- Change vs 2022: +15.0
- Betaland is 35.0 points below the 90% target
- Nearest regional peers: Gammaland 60.0%, Alphaland 80.0%

Caveat: differences smaller than the WHO interval width are not meaningful.

Source: WHO Global Health Observatory export, indicator HIV_ARTCOVERAGE (Estimated antiretroviral therapy coverage among people living with HIV (%)). Country values are unweighted means unless stated. Credit the data as its WHO metadata requires.
```

Good agent answer: "Betaland is last in its region at 55.0% (WHO interval 45-65), up 15 points on 2022 but 35 points below the 90% target. Regional average is 65.0%, an unweighted mean across countries."
