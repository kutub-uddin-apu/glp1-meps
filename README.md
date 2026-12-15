# GLP-1 Use and Out-of-Pocket Cost Among U.S. Adults (MEPS 2023-2024)

**Research question.** As GLP-1 drugs spread quickly, do adults with different insurance, income and racial and ethnic backgrounds have equal access to them, and how much do users pay out of pocket?

**Key findings (2023-2024).** Adult use rose from 3.5% to 5.0%. Among adults with diabetes, use was 35.6% with private insurance vs. about 4% uninsured, 31.9% in high-income vs. about 20-22% in low-income families, and 32.3% for White vs. 21.0% for Black adults. Gaps remained after adjustment. Users paid about $312 a year out of pocket, and Medicare-only users paid the most (about $734).

See `Project4_Brief_GLP1_MEPS.pdf` for the full write-up.

Analysis code for a study of who fills GLP-1 receptor agonist prescriptions (semaglutide, tirzepatide, dulaglutide, liraglutide) and what they pay, by insurance, family income, and race and ethnicity.

## Data (public, not included)
Download the Stata (.dta) files from the Medical Expenditure Panel Survey (AHRQ) and place them in `data/raw/`:

| File | Content |
|---|---|
| HC-251 (`h251.dta`) | 2023 Full Year Consolidated |
| HC-248A (`h248a.dta`) | 2023 Prescribed Medicines |
| HC-256 (`h256.dta`) | 2024 Full Year Consolidated |
| HC-254A (`h254a.dta`) | 2024 Prescribed Medicines |
| HC-257 (`h257.dta`) | Panel 28 longitudinal file, 2023-2024 (for persistence) |
| HC-036 (`h36u24.dta`) | 1996-2024 pooled variance structure file |

## Run
```
pip install -r requirements.txt
python -I src/analysis.py
python -I src/extensions.py
```
Tables are written to `results/tables/` and figures to `results/figures/`.

## Methods in brief
- Adults 18+ with a positive person weight.
- GLP-1 use = at least one fill in the year with a GLP-1 generic name (RXDRGNAM or RXNAME).
- Weighted estimates use MEPS person weights. For 2023-2024 pooled estimates, weights are divided by 2.
- Standard errors use Taylor linearization with the MEPS HC-036 pooled variance structure (STRA9624, PSU9624), with subgroup (domain) estimation on the full sample design.
- Robustness checks exclude compounded-like products, limit to semaglutide and tirzepatide, and require 2+ fills (`tableR1`, `tableR2`).
- Adjusted odds ratios come from weighted logistic regression with PSU-clustered standard errors, run separately for ages 18-64 and 65+ because insurance categories differ by age.

## Extensions
- **BMI (2024):** GLP-1 use by body mass index, and among adults with obesity and no diabetes (likely weight-loss users), using the adult questionnaire weight.
- **Persistence:** among Panel 28 adults who filled a GLP-1 in 2023, the share who filled again in 2024, using the longitudinal weight. 82.4% persisted overall, 88.9% with diabetes and about 60% without.

## Limitations
- MEPS does not record why a drug was prescribed. Self-reported diabetes is used as a proxy to separate likely diabetes use from likely weight-loss use.
- Estimates flagged `flag_unreliable` have fewer than 100 people or a relative standard error above 30%.
- The persistence sample is small (275 users), so its subgroup estimates are uncertain.
- Prescribed Medicines files cover outpatient fills reported by households and pharmacies. Some compounded products may be missed or misnamed.

## Figures

![GLP-1 use by insurance](results/figures/figure1_use_by_insurance.png)

![GLP-1 use by family income](results/figures/figure2_use_by_income.png)

![GLP-1 use by BMI, 2024](results/figures/figure3_use_by_bmi_2024.png)
