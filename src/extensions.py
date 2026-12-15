"""Extensions: (A) GLP-1 use by BMI in 2024, (B) persistence from 2023 to 2024 (MEPS Panel 28).

Extra file needed in data/raw: h257.dta (HC-257, MEPS Panel 28 longitudinal file, 2023-2024).
Run from the project root after analysis.py:  python -I src/extensions.py
"""
import os
import re
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
TAB = os.path.join(ROOT, "results", "tables")
FIG = os.path.join(ROOT, "results", "figures")
GLP1 = re.compile(r"SEMAGLUT|TIRZEPAT|LIRAGLUT|DULAGLUT|EXENAT|LIXISEN|ALBIGLUT", re.I)

INS = {1: "Private (<65)", 2: "Public only (<65)", 3: "Uninsured (<65)", 4: "Medicare only (65+)",
       5: "Medicare + private (65+)", 6: "Medicare + other public (65+)"}
POV = {1: "Poor (<100% FPL)", 2: "Near poor (100-124%)", 3: "Low (125-199%)", 4: "Middle (200-399%)",
       5: "High (400%+)"}
RACE = {1: "Hispanic", 2: "Non-Hispanic White", 3: "Non-Hispanic Black", 4: "Non-Hispanic Asian",
        5: "Non-Hispanic other/multiple"}


def glp_people(pm_file, y):
    pm = pd.read_stata(os.path.join(RAW, pm_file), convert_categoricals=False,
                       columns=["DUPERSID", "RXNAME", "RXDRGNAM", f"RXSF{y}X"])
    g = pm[pm.RXDRGNAM.astype(str).str.contains(GLP1) | pm.RXNAME.astype(str).str.contains(GLP1)]
    return g.groupby("DUPERSID").agg(fills=("RXNAME", "size"), oop=(f"RXSF{y}X", "sum")).reset_index()


def svy_mean(y, w, stratum, psu, design):
    """Weighted domain mean, Taylor-linearized SE on the full sample design."""
    y = np.asarray(y, float); w = np.asarray(w, float)
    W = w.sum(); m = (w * y).sum() / W
    z = w * (y - m) / W
    t = pd.DataFrame({"z": z, "stratum": np.asarray(stratum), "psu": np.asarray(psu)}).groupby(
        ["stratum", "psu"]).z.sum().reset_index()
    t = design.merge(t, on=["stratum", "psu"], how="left").fillna({"z": 0.0})
    var = 0.0
    for _, grp in t.groupby("stratum"):
        n = len(grp)
        if n > 1:
            var += n / (n - 1) * ((grp.z - grp.z.mean()) ** 2).sum()
    return m, np.sqrt(var)


def rows_by(d, var, outcome, wcol, design, extra=None):
    out = []
    for lvl, s in d.dropna(subset=[var]).groupby(var, observed=True):
        if len(s) < 30:
            continue  # too few people to report
        m, se = svy_mean(s[outcome], s[wcol], s.stratum, s.psu, design)
        r = {"variable": var, "group": lvl, "n_unweighted": len(s), "n_yes_unweighted": int(s[outcome].sum()),
             "estimate_pct": round(100 * m, 1), "ci_low": round(100 * max(m - 1.96 * se, 0), 1),
             "ci_high": round(100 * min(m + 1.96 * se, 1), 1),
             "flag_unreliable": bool(len(s) < 100 or m == 0 or m == 1 or se / m > 0.3)}
        if extra:
            r.update(extra)
        out.append(r)
    return out


def part_a_bmi():
    """GLP-1 use in 2024 by BMI category (adult self-administered questionnaire weight)."""
    fyc = pd.read_stata(os.path.join(RAW, "h256.dta"), convert_categoricals=False, columns=[
        "DUPERSID", "AGE24X", "ADBMI42", "SAQWT24F", "DIABDX_M18", "INSURC24", "POVCAT24", "RACETHX",
        "VARSTR", "VARPSU"])
    design = fyc.assign(stratum=fyc.VARSTR.astype(int), psu=fyc.VARSTR.astype(int) * 1000 + fyc.VARPSU.astype(int))[
        ["stratum", "psu"]].drop_duplicates()
    d = fyc.merge(glp_people("h254a.dta", "24"), on="DUPERSID", how="left")
    d["glp1"] = d.fills.notna().astype(int)
    d = d[(d.AGE24X >= 18) & (d.SAQWT24F > 0) & (d.ADBMI42 > 0) & d.DIABDX_M18.isin([1, 2])].copy()
    d["stratum"] = d.VARSTR.astype(int); d["psu"] = d.stratum * 1000 + d.VARPSU.astype(int)
    d["bmi_cat"] = pd.cut(d.ADBMI42, [0, 25, 30, 35, 40, 200], right=False,
                          labels=["Under 25", "25-29.9 (overweight)", "30-34.9 (obesity I)",
                                  "35-39.9 (obesity II)", "40+ (obesity III)"])
    d["diabetes"] = d.DIABDX_M18.map({1: "Diabetes", 2: "No diabetes"})
    d["insurance"] = d.INSURC24.map(INS); d["income"] = d.POVCAT24.map(POV); d["race_eth"] = d.RACETHX.map(RACE)
    rows = []
    for status in ["Diabetes", "No diabetes"]:
        rows += rows_by(d[d.diabetes == status], "bmi_cat", "glp1", "SAQWT24F", design, {"diabetes_status": status})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(TAB, "table7_use_by_bmi_2024.csv"), index=False)

    # Likely weight-loss population: obesity (BMI 30+) and no diabetes
    ob = d[(d.ADBMI42 >= 30) & (d.diabetes == "No diabetes")]
    rows = []
    m, se = svy_mean(ob.glp1, ob.SAQWT24F, ob.stratum, ob.psu, design)
    rows.append({"variable": "all", "group": "All adults with obesity, no diabetes", "n_unweighted": len(ob),
                 "n_yes_unweighted": int(ob.glp1.sum()), "estimate_pct": round(100 * m, 1),
                 "ci_low": round(100 * max(m - 1.96 * se, 0), 1), "ci_high": round(100 * (m + 1.96 * se), 1),
                 "flag_unreliable": bool(se / m > 0.3)})
    for v in ["insurance", "income", "race_eth"]:
        rows += rows_by(ob, v, "glp1", "SAQWT24F", design)
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "table8_obesity_no_diabetes_2024.csv"), index=False)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    cats = list(d.bmi_cat.cat.categories); xs = np.arange(len(cats)); wbar = 0.38
    for i, (status, color) in enumerate([("Diabetes", "#3366aa"), ("No diabetes", "#cc7733")]):
        s = t[t.diabetes_status == status].set_index("group").reindex(cats)
        ax.bar(xs + (i - 0.5) * wbar, s.estimate_pct, wbar,
               yerr=[s.estimate_pct - s.ci_low, s.ci_high - s.estimate_pct], color=color, capsize=3, label=status)
    ax.set_xticks(xs); ax.set_xticklabels([c.replace(" (", "\n(") for c in cats], fontsize=8)
    ax.set_xlabel("Body mass index"); ax.set_ylabel("% of adults with any GLP-1 fill"); ax.legend()
    ax.set_title("GLP-1 use by BMI, MEPS 2024 (weighted, 95% CI)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "figure3_use_by_bmi_2024.png"), dpi=200); plt.close(fig)


def part_b_persistence():
    """Among Panel 28 adults who filled a GLP-1 in 2023, the share who filled again in 2024."""
    lg = pd.read_stata(os.path.join(RAW, "h257.dta"), convert_categoricals=False, columns=[
        "DUPERSID", "AGEY1X", "LONGWT", "VARSTR", "VARPSU", "INSURCY1", "POVCATY1", "RACETHX",
        "DIABDXY1_M18", "SEX"])
    lg["stratum"] = lg.VARSTR.astype(int); lg["psu"] = lg.stratum * 1000 + lg.VARPSU.astype(int)
    design = lg[["stratum", "psu"]].drop_duplicates()
    y1 = glp_people("h248a.dta", "23").rename(columns={"fills": "fills23", "oop": "oop23"})
    y2 = glp_people("h254a.dta", "24").rename(columns={"fills": "fills24", "oop": "oop24"})
    d = lg.merge(y1, on="DUPERSID", how="inner").merge(y2, on="DUPERSID", how="left")
    d = d[(d.AGEY1X >= 18) & (d.LONGWT > 0)].copy()
    d["persist"] = d.fills24.notna().astype(int)
    d["insurance"] = d.INSURCY1.map(INS); d["income"] = d.POVCATY1.map(POV); d["race_eth"] = d.RACETHX.map(RACE)
    d["diabetes"] = d.DIABDXY1_M18.map({1: "Diabetes", 2: "No diabetes"})
    d["fills23_group"] = pd.cut(d.fills23, [0, 3, 6, 1000], labels=["1-3 fills in 2023", "4-6 fills", "7+ fills"])
    d["income2"] = np.where(d.POVCATY1 >= 4, "200%+ FPL", "Below 200% FPL")
    d["ins2"] = d.INSURCY1.map({1: "Private (<65)", 2: "Public only (<65)", 3: "Uninsured (<65)",
                                4: "Medicare (65+)", 5: "Medicare (65+)", 6: "Medicare (65+)"})
    d["race2"] = d.RACETHX.map({2: "Non-Hispanic White", 1: "Hispanic, Black, Asian or other",
                                3: "Hispanic, Black, Asian or other", 4: "Hispanic, Black, Asian or other",
                                5: "Hispanic, Black, Asian or other"})
    rows = []
    m, se = svy_mean(d.persist, d.LONGWT, d.stratum, d.psu, design)
    rows.append({"variable": "all", "group": "All 2023 adult users", "n_unweighted": len(d),
                 "n_yes_unweighted": int(d.persist.sum()), "estimate_pct": round(100 * m, 1),
                 "ci_low": round(100 * (m - 1.96 * se), 1), "ci_high": round(100 * (m + 1.96 * se), 1),
                 "flag_unreliable": False})
    for v in ["ins2", "income2", "race2", "diabetes", "fills23_group"]:
        rows += rows_by(d, v, "persist", "LONGWT", design)
    t = pd.DataFrame(rows)
    t["variable"] = t.variable.replace({"ins2": "insurance (2023)", "income2": "income (2023)",
                                        "race2": "race/ethnicity", "fills23_group": "2023 fills"})
    t.to_csv(os.path.join(TAB, "table9_persistence_2023_to_2024.csv"), index=False)

    # adjusted model (small sample: few covariates)
    m2 = d.dropna(subset=["ins2", "income2", "race2", "diabetes"]).copy()
    X = pd.DataFrame({"Below 200% FPL": (m2.income2 == "Below 200% FPL").astype(float),
                      "Hispanic, Black, Asian or other": (m2.race2 != "Non-Hispanic White").astype(float),
                      "Medicare (65+)": (m2.ins2 == "Medicare (65+)").astype(float),
                      "Public only or uninsured (<65)": m2.ins2.isin(["Public only (<65)", "Uninsured (<65)"]).astype(float),
                      "No diabetes": (m2.diabetes == "No diabetes").astype(float)})
    X = sm.add_constant(X)
    w = m2.LONGWT / m2.LONGWT.mean()
    fit = sm.GLM(m2.persist.astype(float), X, family=sm.families.Binomial(), var_weights=w).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(m2.psu)[0]})
    ci = fit.conf_int()
    pd.DataFrame({"term": fit.params.index, "odds_ratio": np.exp(fit.params).round(2),
                  "ci_low": np.exp(ci[0]).round(2), "ci_high": np.exp(ci[1]).round(2),
                  "p_value": fit.pvalues.round(4), "n": len(m2)}).query("term != 'const'").to_csv(
        os.path.join(TAB, "table10_persistence_adjusted.csv"), index=False)


if __name__ == "__main__":
    part_a_bmi()
    part_b_persistence()
    print("done")
