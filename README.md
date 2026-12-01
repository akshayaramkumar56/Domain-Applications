# Uplift Modelling for Targeted Email Marketing

> Identifying which retail customers are **genuinely persuaded** by a promotional email — not just those who would have bought anyway.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-red)

---

## Overview

Retailers usually email their **whole** customer list to drive visits and sales. The problem: many customers who receive an offer and then buy **would have bought anyway** — so that marketing spend is wasted.

This project uses **uplift (causal) modelling** to answer a sharper question: *who responds **because** of the email?* Instead of predicting who buys, it estimates how much the email actually **changes** each customer's behaviour, so a retailer can target only the customers who are truly influenced.

The project is built entirely on **real, randomised** data (no synthetic data).

---

## Key Findings

- **The email works:** emailing lifted site visits by **+7.7 percentage points** versus not emailing.
- **No "Sleeping-Dogs":** every customer segment responded positively — no group was put off by contact.
- **The honest result:** targeting the "best" customers by predicted uplift was **no better than emailing everyone** — because the email helps almost everyone equally. So **blanket emailing is justified** for this campaign.
- **Fairness:** contact was broadly even across customer groups, with newer customers contacted slightly less often.

> Takeaway: here, uplift modelling's value was as a **decision-support and governance tool** — testing and justifying the strategy and checking fairness — rather than a pure cost-cutter.

---

## Tech Stack

- **Python** — pandas, scikit-learn, scikit-uplift, matplotlib
- **Model:** Two-Model (T-learner) uplift approach with **Random Forest** base learners
- **Dashboard:** Streamlit

---

## Dataset

[**Hillstrom "MineThatData" Email Marketing dataset**](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html) — 64,000 real, anonymised customers from an online retailer, randomly assigned to receive a men's email, a women's email, or no email, with their visits, conversions and spend recorded afterwards.

---

## How to Run

**1. Install the requirements:**
```bash
pip install pandas scikit-learn scikit-uplift matplotlib jupyter streamlit
```

**2. Run the analysis notebook:**
```bash
jupyter notebook uplift_project.ipynb
```

**3. Launch the interactive dashboard:**
```bash
streamlit run app.py
```
Pick a customer ID → the app shows their visit chance *if emailed* vs *if not emailed*, the resulting uplift, and a clear **EMAIL / SKIP** recommendation.

---

## Method (in brief)

1. **Treatment vs control:** the men's-email group (treatment) is compared against the no-email group (control) — a valid comparison because the groups were assigned at random.
2. **Outcome:** *visit* is used as the main outcome (purchases were too rare to model reliably).
3. **Two models:** one Random Forest learns visit probability for emailed customers, another for non-emailed customers.
4. **Uplift = (chance of visit if emailed) − (chance of visit if not emailed)** for each customer.
5. **Evaluation:** targeting policies are compared against random using an uplift/Qini curve, followed by a fairness audit across customer segments.

---

## Repository Contents

| File | Description |
|------|-------------|
| `uplift_project.ipynb` | Full analysis — data checks, modelling, evaluation, fairness audit |
| `app.py` | Streamlit dashboard for per-customer email/skip decisions |
| `README.md` | This file |

---

## Ethical Note

The approach relies on individual-level behavioural data, which raises **privacy** considerations (e.g. GDPR, profiling). The fairness audit uses **proxy** groups (area, tenure, product history) because the dataset contains no protected attributes such as income or ethnicity — so it can detect uneven contact but cannot rule out discrimination on those traits.

---
