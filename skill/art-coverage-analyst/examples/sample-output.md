# Sample output (synthetic data, not real WHO values)

Command: `python scripts/art_coverage.py examples/synthetic-sample.csv summary --year 2023`

```
# ART coverage summary: All, 2023

- Countries: 4
- Mean: 72.8%  Median: 70.0%
- Highest: Deltaland (Other Region): 96.0% [92.0-99.0]
- Lowest: Betaland (Testland Region): 55.0% [45.0-65.0]
- Countries at or above 90%: 1; at or above 95%: 1
- Midpoint-estimated rows: 0
- Mean change vs 2022: +7.8 pts (4 comparable countries)
```

Good agent answer: "Across the 4 countries in the file, mean ART coverage was 72.8% in 2023, up 7.8 points on 2022. Only Deltaland met the 95% target. Averages are unweighted across countries."
