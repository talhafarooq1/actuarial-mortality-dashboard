# Actuarial Mortality & Longevity Analysis Dashboard

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.0%2B-orange)](https://pandas.pydata.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-3.7%2B-green)](https://matplotlib.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **A professional 8-panel actuarial dashboard analyzing U.S. mortality using period life table functions.**  
> Built with Python, calibrated to SSA Period Life Table 2021 & CDC NVSR patterns.

---

## Project Overview

This project demonstrates core actuarial competencies in **mortality modeling**, **life table construction**, and **longevity risk visualization**. It generates a complete period life table for the U.S. population across four time points (2000, 2010, 2021, 2030 projected) and produces publication-quality analytical dashboards.

### Key Actuarial Concepts Demonstrated

| Concept | Application |
|---------|-------------|
| **Period Life Table** | Construction of `lₓ`, `dₓ`, `Lₓ`, `Tₓ`, `eₓ`, `qₓ`, `μₓ` |
| **Gompertz-Makeham Law** | Parametric modeling of adult mortality force |
| **Survival Analysis** | Kaplan-Meier-style survival curves, conditional probabilities |
| **Longevity Risk** | Modal age at death, survival to key ages (65, 85, 100) |
| **Mortality Trends** | COVID-19 impact quantification, gender gap analysis |
| **Force of Mortality** | Continuous-time modeling and log-linear fitting |

---

## Dashboard Preview

![Full Dashboard](outputs/actuarial_mortality_dashboard.png)

### Panel Breakdown

| Panel | Title | Actuarial Insight |
|:-----:|-------|-------------------|
| 1 | **Survival Curves** (`lₓ`) | Cohort survival from birth to age 110 by sex & year |
| 2 | **Mortality Rates** (`qₓ`) | Log-scale Gompertz exponential after age 30 |
| 3 | **Life Expectancy Trend** | `e₀` trajectory showing COVID-19 mortality shock |
| 4 | **Remaining Life Expectancy** (`eₓ`) | Expected future lifetime conditional on current age |
| 5 | **Death Distribution** (`dₓ`) | Modal age at death and density of deaths |
| 6 | **Mortality Heatmap** | `log₁₀(qₓ)` visualization by age and year |
| 7 | **Survival Probabilities** | `_tp₀` to key milestone ages |
| 8 | **Force of Mortality** (`μₓ`) | Gompertz parametric fit for ages 30–90 |

---

## Data

The dataset is **synthetic but actuarially realistic**, calibrated to match:
- **SSA Period Life Table 2021** (Social Security Administration)
- **CDC NVSR Vol. 72 No. 12** (National Vital Statistics Reports)

### Summary Statistics

| Year | Sex | `e₀` | `e₆₅` | `l₆₅` | `q₀` | Modal Death Age |
|:----:|:---:|-----:|------:|------:|-----:|:---------------:|
| 2000 | Male | 74.1 | 15.9 | 78,275 | 0.00690 | 81 |
| 2000 | Female | 79.3 | 19.4 | 85,759 | 0.00560 | 86 |
| 2010 | Male | 76.2 | 17.3 | 81,450 | 0.00560 | 83 |
| 2010 | Female | 81.1 | 20.7 | 87,562 | 0.00470 | 88 |
| 2021 | Male | 73.2 | 15.1 | 76,684 | 0.00570 | 80 |
| 2021 | Female | 79.1 | 19.2 | 85,492 | 0.00500 | 86 |
| 2030 | Male | 76.5 | 17.4 | 81,713 | 0.00480 | 83 |
| 2030 | Female | 81.2 | 20.7 | 87,635 | 0.00420 | 88 |

> **Key Insight:** The 2021 COVID-19 shock erased ~3 years of male life expectancy gains, dropping `e₀` from 76.2 (2010) to 73.2.

---

## Installation & Usage

### Prerequisites
- Python 3.9+
- pip

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/actuarial-mortality-dashboard.git
cd actuarial-mortality-dashboard
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the script
```bash
python mortality_dashboard.py
```

### 4. Outputs
All charts are saved to the `outputs/` folder:
- `actuarial_mortality_dashboard.png` — Full 8-panel dashboard
- `01_survival_curves.png` — Standalone survival analysis
- `02_life_expectancy_trend.png` — Trend & gender gap
- `03_mortality_rates_gompertz.png` — Gompertz law visualization
- `04_death_distribution_survival.png` — Death distribution & survival bars

---

## Methodology

### Life Table Construction
The life table is built from first principles using the **Gompertz-Makeham mortality law**:

`μ(x) = a + b · c^(x-25)` for x ≥ 25

Where:
- `a` = Makeham constant (background mortality)
- `b, c` = Gompertz parameters (exponential aging)
- Calibration loop adjusts the adult mortality scale to match target `e₀`

### Standard Actuarial Functions

| Symbol | Formula | Description |
|:------:|:--------|:------------|
| `qₓ` | `1 - exp(-μₓ)` | Probability of death within year x |
| `pₓ` | `1 - qₓ` | Probability of surviving year x |
| `lₓ` | `lₓ₋₁ · pₓ₋₁` | Survivors at exact age x |
| `dₓ` | `lₓ · qₓ` | Deaths between age x and x+1 |
| `Lₓ` | `0.5(lₓ + lₓ₊₁)` | Person-years lived age x to x+1 |
| `Tₓ` | `Σ Lₖ` for k≥x | Total person-years remaining |
| `eₓ` | `Tₓ / lₓ` | Life expectancy at age x |
| `μₓ` | `-ln(1 - qₓ)` | Force of mortality |

---

## Tools & Libraries

- **Python 3.11** — Core language
- **NumPy** — Numerical computation & mortality law calibration
- **Pandas** — Data manipulation & life table construction
- **Matplotlib** — Publication-quality visualization
- **Seaborn** — Statistical styling

---

## Applications in Actuarial Practice

This dashboard directly supports:
- **Life Insurance Pricing** — Mortality rate curves for term & whole life products
- **Annuity Valuation** — Survival probabilities and remaining life expectancy
- **Pension Liability** — Retirement age mortality assumptions
- **Longevity Risk Management** — Trend analysis and scenario testing
- **Regulatory Reporting** — Period life table documentation

---

## About the Author

**[Your Name]** — Aspiring Actuary  
- Exam Progress: [e.g., Exam P passed, Exam FM sitting August 2026]
- Interests: Mortality modeling, predictive analytics, risk management
- Connect: [LinkedIn URL]

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

## Acknowledgments

- Social Security Administration (SSA) Period Life Tables
- CDC National Center for Health Statistics (NCHS)
- Gompertz (1825) — *"On the Nature of the Function Expressive of the Law of Human Mortality"*
