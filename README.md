# Simpson's Paradox in Real-World Data

Term project for the B.Sc. (Honours) in Data Science and Artificial Intelligence, Indian Institute of Technology Guwahati.

**Author:** Arshiya Dutta (Roll Number: 23035010681)

**Interactive dashboard:** https://arshi03.github.io/simpsons-paradox-analysis/

## What this project shows

Simpson's paradox happens when a comparison that holds in pooled data reverses inside every subgroup. This repository analyses four cases:

| # | Case | Data | Pooled result | Within every subgroup | Confounder |
|---|------|------|---------------|------------------------|------------|
| 1 | UC Berkeley admissions, 1973 | Real (Bickel et al., 1975) | Men 44.5% vs women 30.4% | Women equal or better in 4 of 6 departments | Department applied to |
| 2 | COVID-19 fatality, Italy vs China, early 2020 | Real (von Kügelgen et al., 2021) | Italy 4.45% vs China 2.29% | Italy lower or equal in all 9 age groups | Age of confirmed cases |
| 3 | A/B test click-through rate | Synthetic | Design A 13.6% vs B 11.6% | B better on desktop and mobile | Device type (traffic mix) |
| 4 | Gender pay by occupation | Synthetic | Men $77.9k vs women $71.9k | Women paid more in all 4 occupations | Occupation |

## Repository contents

```
simpsons-paradox-analysis/
├── Appendix_A_Worked_Calculations.pdf   Appendix A of the report: every statistic worked out by hand
├── index.html                      Interactive dashboard (open in any browser)
├── simpsons_paradox_analysis.py    Analysis script: makes every CSV, figure and number
├── results_summary.txt             Full printed output of the script
├── requirements.txt                Python packages needed
├── data/
│   ├── berkeley_admissions_summary.csv      12 rows: department x gender
│   ├── berkeley_admissions_individual.csv   4,526 rows: one per applicant
│   ├── covid_cfr_italy_china.csv            18 rows: age group x country
│   ├── ab_test_ctr_summary.csv              4 rows: design x device
│   ├── ab_test_sessions.csv                 10,000 rows: one per session
│   ├── wage_gap_summary.csv                 8 rows: occupation x gender
│   └── wage_gap_employees.csv               1,200 rows: one per employee
└── figures/
    ├── figure1_workflow.png
    ├── figure2_berkeley_admissions.png
    ├── figure3_covid_cfr.png
    ├── figure4_ab_testing.png
    ├── figure5_wage_gap.png
    └── report_column/              Same figures, sized for the two-column report
```

## Appendix A: Worked Calculations

[Appendix_A_Worked_Calculations.pdf](Appendix_A_Worked_Calculations.pdf) shows how each statistic in the report is calculated from the data: the pooled rates as weighted averages, the chi-square test, the crude and Mantel-Haenszel odds ratios, the age-standardised fatality rate, Welch's t-test and the occupation-adjusted regression coefficient. Every value can be checked by hand from the tables in the report.

## Reproducing the results

```bash
pip install -r requirements.txt
python simpsons_paradox_analysis.py
```

The script rewrites everything in `data/`, `figures/` and `results_summary.txt`. The synthetic data uses a fixed random seed, so every run gives identical results.

## Methods

For each case the script:

1. Computes the pooled rate or mean for each group.
2. Splits the data by the confounding variable and recomputes the comparison in each subgroup.
3. Checks whether the sign of the difference flips.
4. Shows how the confounder is distributed across the two groups.
5. Tests the differences: chi-square tests on the 2x2 tables, the Mantel-Haenszel odds ratio adjusted for the confounder, Welch t-tests, and a linear regression with occupation controls for the pay case. COVID-19 rates are also directly age-standardised.

## Data sources

- Bickel, P. J., Hammel, E. A., & O'Connell, J. W. (1975). Sex bias in graduate admissions: Data from Berkeley. *Science*, 187(4175), 398–404. https://doi.org/10.1126/science.187.4175.398
- von Kügelgen, J., Gresele, L., & Schölkopf, B. (2021). Simpson's paradox in COVID-19 case fatality rates: A mediation analysis of age-related causal effects. *IEEE Transactions on Artificial Intelligence*, 2(1), 18–27. https://arxiv.org/abs/2005.07180 (Table III; original figures from the Chinese CDC and the Italian Istituto Superiore di Sanità)
- Cases 3 and 4 use synthetic data built for this project. They are labelled as synthetic everywhere they appear.
