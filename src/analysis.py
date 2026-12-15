"""GLP-1 receptor agonist use and out-of-pocket cost among U.S. adults, MEPS 2023-2024.

Data: MEPS Household Component Full Year Consolidated files (HC-251 for 2023, HC-256 for 2024)
and Prescribed Medicines files (HC-248A for 2023, HC-254A for 2024).
Run from the project root:  python -I src/analysis.py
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
os.makedirs(TAB, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

GLP1 = re.compile(r"SEMAGLUT|TIRZEPAT|LIRAGLUT|DULAGLUT|EXENAT|LIXISEN|ALBIGLUT", re.I)
OBESITY_BRANDS = re.compile(r"WEGOVY|ZEPBOUND|SAXENDA", re.I)
COMPOUNDED = re.compile(r"/|CARNITINE|CYANOCOBALAMIN|PYRIDOXINE|METHYL|MCG/ML|MG/ML|MG/0", re.I)

FILES = {2023: ("h251.dta", "h248a.dta", "23"), 2024: ("h256.dta", "h254a.dta", "24")}


def load_year(year):
    fyc_file, pm_file, y = FILES[year]
    fyc = pd.read_stata(os.path.join(RAW, fyc_file), convert_categoricals=False, columns=[
        "DUPERSID", f"AGE{y}X", "SEX", "RACETHX", f"INSURC{y}", f"POVCAT{y}", "DIABDX_M18",
        f"REGION{y}", f"PERWT{y}F", "VARSTR", "VARPSU"])
    fyc.columns = ["DUPERSID", "age", "sex", "race", "insurc", "povcat", "diab", "region",
                   "wt", "varstr", "varpsu"]
    pm = pd.read_stata(os.path.join(RAW, pm_file), convert_categoricals=False,
                       columns=["DUPERSID", "RXNAME", "RXDRGNAM", f"RXSF{y}X", f"RXXP{y}X"])
    pm.columns = ["DUPERSID", "rxname", "drug", "oop", "total"]
    is_glp = pm.drug.astype(str).str.contains(GLP1) | pm.rxname.astype(str).str.contains(GLP1)
    g = pm[is_glp].copy()
    g["obesity_brand"] = g.rxname.astype(str).str.contains(OBESITY_BRANDS)
    g["compounded_like"] = g.rxname.astype(str).str.contains(COMPOUNDED)
    fills = g.assign(year=year)
    per = g.groupby("DUPERSID").agg(glp_fills=("drug", "size"), glp_oop=("oop", "sum"),
                                    glp_total=("total", "sum"),
                                    any_obesity_brand=("obesity_brand", "max")).reset_index()
    d = fyc.merge(per, on="DUPERSID", how="left")
    d["glp1"] = d.glp_fills.notna().astype(int)
    for c in ["glp_fills", "glp_oop", "glp_total"]:
        d[c] = d[c].fillna(0)
    d["any_obesity_brand"] = d.any_obesity_brand.fillna(False).astype(bool)
    d["year"] = year
    # pooled design: MEPS HC-036 common variance structure (STRA9624, PSU9624)
    h36 = pd.read_stata(os.path.join(RAW, "h36u24.dta"), convert_categoricals=False,
                        columns=["DUPERSID", "STRA9624", "PSU9624", "INH251", "INH256"])
    inh = "INH251" if year == 2023 else "INH256"  # person is in that year's consolidated file
    h36 = h36[h36[inh] == 1][["DUPERSID", "STRA9624", "PSU9624"]]
    d = d.merge(h36, on="DUPERSID", how="left", validate="one_to_one")
    assert d.STRA9624.notna().all(), "every person should link to HC-036"
    d["stratum"] = d.STRA9624.astype(int)
    d["psu"] = d.stratum * 10 + d.PSU9624.astype(int)
    return d, fills


def recode(d):
    d = d[(d.age >= 18) & (d.wt > 0)].copy()
    d["age_group"] = pd.cut(d.age, [17, 39, 49, 64, 200], labels=["18-39", "40-49", "50-64", "65+"])
    ins = {1: "Private (<65)", 2: "Public only (<65)", 3: "Uninsured (<65)",
           4: "Medicare only (65+)", 5: "Medicare + private (65+)", 6: "Medicare + other public (65+)",
           7: "Other (65+)", 8: "Other (65+)"}
    d["insurance"] = d.insurc.map(ins)
    d.loc[d.insurance == "Other (65+)", "insurance"] = np.nan  # too few people to report
    pov = {1: "Poor (<100% FPL)", 2: "Near poor (100-124%)", 3: "Low (125-199%)",
           4: "Middle (200-399%)", 5: "High (400%+)"}
    d["income"] = d.povcat.map(pov)
    race = {1: "Hispanic", 2: "Non-Hispanic White", 3: "Non-Hispanic Black",
            4: "Non-Hispanic Asian", 5: "Non-Hispanic other/multiple"}
    d["race_eth"] = d.race.map(race)
    d["sex_l"] = d.sex.map({1: "Male", 2: "Female"})
    d["diabetes"] = d.diab.map({1: "Diabetes", 2: "No diabetes"})
    d["region_l"] = d.region.map({1: "Northeast", 2: "Midwest", 3: "South", 4: "West"})
    d["wt_pooled"] = d.wt / 2.0  # average annual estimate across 2023-2024
    return d


DESIGN_PSU = None  # every stratum/PSU in the full MEPS sample (all ages), set in main()


def svy_mean(y, w, stratum, psu):
    """Weighted domain mean with Taylor-linearized SE.

    PSU totals are placed on the full sample design (PSUs outside the domain count as zero),
    which is the correct way to estimate variance for subgroups in complex surveys.
    """
    y = np.asarray(y, float); w = np.asarray(w, float)
    W = w.sum(); m = (w * y).sum() / W
    z = w * (y - m) / W
    t = pd.DataFrame({"z": z, "stratum": np.asarray(stratum), "psu": np.asarray(psu)}).groupby(
        ["stratum", "psu"]).z.sum().reset_index()
    t = DESIGN_PSU.merge(t, on=["stratum", "psu"], how="left").fillna({"z": 0.0})
    var = 0.0
    for _, grp in t.groupby("stratum"):
        n = len(grp)
        if n > 1:
            var += n / (n - 1) * ((grp.z - grp.z.mean()) ** 2).sum()
    return m, np.sqrt(var)


def by_group(d, var, outcome, weight="wt_pooled", scale=100):
    rows = []
    for lvl, s in d.dropna(subset=[var]).groupby(var, observed=True):
        m, se = svy_mean(s[outcome], s[weight], s.stratum, s.psu)
        rows.append({"variable": var, "group": lvl, "n_unweighted": len(s),
                     "n_users_unweighted": int(s.glp1.sum()),
                     "estimate": round(m * scale, 2), "ci_low": round(max(m - 1.96 * se, 0) * scale, 2),
                     "ci_high": round((m + 1.96 * se) * scale, 2),
                     "flag_unreliable": bool(len(s) < 100 or (m > 0 and se / m > 0.3))})
    return rows


def main():
    global DESIGN_PSU
    parts = [load_year(y) for y in (2023, 2024)]
    allp = pd.concat([p[0] for p in parts], ignore_index=True)
    DESIGN_PSU = allp[["stratum", "psu"]].drop_duplicates().reset_index(drop=True)
    d = recode(pd.concat([p[0] for p in parts], ignore_index=True))
    fills = pd.concat([p[1] for p in parts], ignore_index=True)

    # Table 1: sample and fills
    t1 = []
    for yr, s in d.groupby("year"):
        f = fills[fills.year == yr]
        t1.append({"year": yr, "adults_in_sample": len(s), "adults_with_glp1_fill": int(s.glp1.sum()),
                   "glp1_fills": len(f), "fills_semaglutide": int((f.drug == "SEMAGLUTIDE").sum()),
                   "fills_tirzepatide": int((f.drug == "TIRZEPATIDE").sum()),
                   "fills_dulaglutide": int((f.drug == "DULAGLUTIDE").sum()),
                   "fills_liraglutide": int((f.drug == "LIRAGLUTIDE").sum()),
                   "fills_obesity_labeled_brand": int(f.obesity_brand.sum()),
                   "fills_compounded_like_name": int(f.compounded_like.sum())})
    pd.DataFrame(t1).to_csv(os.path.join(TAB, "table1_sample_and_fills.csv"), index=False)

    # Table 2: prevalence by year (annual weights)
    t2 = []
    for yr, s in d.groupby("year"):
        m, se = svy_mean(s.glp1, s.wt, s.stratum, s.psu)
        est_users = (s.wt * s.glp1).sum()
        md, sed = svy_mean(s[s.diabetes == "Diabetes"].glp1, s[s.diabetes == "Diabetes"].wt,
                           s[s.diabetes == "Diabetes"].stratum, s[s.diabetes == "Diabetes"].psu)
        nd = s[s.diabetes == "No diabetes"]
        mn, sen = svy_mean(nd.glp1, nd.wt, nd.stratum, nd.psu)
        t2.append({"year": yr, "pct_adults_any_glp1": round(100 * m, 2),
                   "ci_low": round(100 * (m - 1.96 * se), 2), "ci_high": round(100 * (m + 1.96 * se), 2),
                   "est_adult_users_millions": round(est_users / 1e6, 2),
                   "pct_among_diabetes": round(100 * md, 2),
                   "pct_among_no_diabetes": round(100 * mn, 2)})
    pd.DataFrame(t2).to_csv(os.path.join(TAB, "table2_prevalence_by_year.csv"), index=False)

    # Table 3: pooled prevalence by group, overall and by diabetes status
    rows = []
    for v in ["insurance", "income", "race_eth", "age_group", "sex_l", "region_l", "diabetes"]:
        rows += by_group(d, v, "glp1")
    t3 = pd.DataFrame(rows)
    t3.to_csv(os.path.join(TAB, "table3_use_by_group_pooled.csv"), index=False)

    rows = []
    for status in ["Diabetes", "No diabetes"]:
        s = d[d.diabetes == status]
        for v in ["insurance", "income", "race_eth"]:
            for r in by_group(s, v, "glp1"):
                r["diabetes_status"] = status
                rows.append(r)
    t4 = pd.DataFrame(rows)
    t4.to_csv(os.path.join(TAB, "table4_use_by_group_and_diabetes.csv"), index=False)

    # Table 5: adjusted odds of any GLP-1 fill, separate models for ages 18-64 and 65+
    # (insurance categories differ by age, so one model would be collinear)
    def model(sub, refs, label):
        cols = ["insurance", "income", "race_eth", "age_group", "sex_l", "region_l", "diabetes"]
        sub = sub.dropna(subset=cols).copy()
        X = pd.get_dummies(sub[cols].astype(str), drop_first=False)
        X = X.loc[:, X.sum() > 0].drop(columns=refs).astype(float)
        if label == "age_65_plus":
            X = X.drop(columns=[c for c in X.columns if c.startswith("age_group_")])
        X["year_2024"] = (sub.year == 2024).astype(float)
        X = sm.add_constant(X)
        w = sub.wt_pooled / sub.wt_pooled.mean()
        fit = sm.GLM(sub.glp1.astype(float), X, family=sm.families.Binomial(), var_weights=w).fit(
            cov_type="cluster", cov_kwds={"groups": pd.factorize(sub.psu)[0]})
        ci = fit.conf_int()
        out = pd.DataFrame({"model": label, "term": fit.params.index, "odds_ratio": np.exp(fit.params).round(2),
                            "ci_low": np.exp(ci[0]).round(2), "ci_high": np.exp(ci[1]).round(2),
                            "p_value": fit.pvalues.round(4), "n": len(sub)})
        return out[out.term != "const"]
    common = ["income_High (400%+)", "race_eth_Non-Hispanic White", "sex_l_Male", "region_l_South",
              "diabetes_No diabetes"]
    young = d[d.age < 65]
    old = d[d.age >= 65]
    t5 = pd.concat([
        model(young, common + ["insurance_Private (<65)", "age_group_50-64"], "age_18_64"),
        model(old, common + ["insurance_Medicare only (65+)"], "age_65_plus")])
    t5.to_csv(os.path.join(TAB, "table5_adjusted_odds_ratios.csv"), index=False)
    pd.DataFrame({"model": ["age_18_64"] * 7 + ["age_65_plus"] * 6,
                  "reference_group": ["Private insurance", "50-64", "High income (400%+ FPL)", "Non-Hispanic White",
                                      "Male", "South", "No diabetes", "Medicare only",
                                      "High income (400%+ FPL)", "Non-Hispanic White", "Male", "South", "No diabetes"]}
                 ).to_csv(os.path.join(TAB, "table5_reference_groups.csv"), index=False)

    # Table 6: out-of-pocket cost among users (pooled), annual GLP-1 OOP per user
    u = d[d.glp1 == 1].copy()
    u["oop_share"] = np.where(u.glp_total > 0, u.glp_oop / u.glp_total, np.nan)
    rows = []
    for v in ["insurance", "income", "race_eth", "diabetes"]:
        for lvl, s in u.dropna(subset=[v]).groupby(v, observed=True):
            if len(s) < 60:
                continue  # too few users for a stable cost estimate
            mo, so = svy_mean(s.glp_oop, s.wt_pooled, s.stratum, s.psu)
            mt, st = svy_mean(s.glp_total, s.wt_pooled, s.stratum, s.psu)
            rows.append({"variable": v, "group": lvl, "n_users_unweighted": len(s),
                         "mean_annual_oop_usd": round(mo), "oop_ci_low": round(max(mo - 1.96 * so, 0)),
                         "oop_ci_high": round(mo + 1.96 * so), "mean_annual_total_paid_usd": round(mt),
                         "oop_pct_of_total": round(100 * mo / mt, 1) if mt > 0 else np.nan})
    mo, so = svy_mean(u.glp_oop, u.wt_pooled, u.stratum, u.psu)
    mt, st = svy_mean(u.glp_total, u.wt_pooled, u.stratum, u.psu)
    rows.insert(0, {"variable": "all", "group": "All users", "n_users_unweighted": len(u),
                    "mean_annual_oop_usd": round(mo), "oop_ci_low": round(mo - 1.96 * so),
                    "oop_ci_high": round(mo + 1.96 * so), "mean_annual_total_paid_usd": round(mt),
                    "oop_pct_of_total": round(100 * mo / mt, 1)})
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "table6_out_of_pocket_users.csv"), index=False)

    # Table R: robustness of the main prevalence estimates to the GLP-1 definition
    def prevalence(flag):
        out = {}
        for yr, s in d.assign(f=flag).groupby("year"):
            m_, se_ = svy_mean(s.f, s.wt, s.stratum, s.psu)
            dd = s[s.diabetes == "Diabetes"]
            md_, _ = svy_mean(dd.f, dd.wt, dd.stratum, dd.psu)
            out[yr] = (round(100 * m_, 2), round(100 * md_, 2))
        return out
    defs = {"Main: any fill of a GLP-1": d.glp1,
            "Exclude compounded-like products": d.DUPERSID.isin(
                fills[~fills.compounded_like].DUPERSID).astype(int),
            "Semaglutide or tirzepatide only": d.DUPERSID.isin(
                fills[fills.drug.isin(["SEMAGLUTIDE", "TIRZEPATIDE"])].DUPERSID).astype(int),
            "2+ fills in the year": (d.glp_fills >= 2).astype(int)}
    rr = []
    for name, flag in defs.items():
        # the fills table is by year, so restrict person flags to fills in the same year
        if name in ("Exclude compounded-like products", "Semaglutide or tirzepatide only"):
            keep = fills[~fills.compounded_like] if "compounded" in name else fills[fills.drug.isin(["SEMAGLUTIDE", "TIRZEPATIDE"])]
            keys = set(zip(keep.DUPERSID, keep.year))
            flag = pd.Series([int((a, b) in keys) for a, b in zip(d.DUPERSID, d.year)], index=d.index)
        pr = prevalence(flag)
        rr.append({"definition": name, "pct_adults_2023": pr[2023][0], "pct_adults_2024": pr[2024][0],
                   "pct_diabetes_2023": pr[2023][1], "pct_diabetes_2024": pr[2024][1]})
    pd.DataFrame(rr).to_csv(os.path.join(TAB, "tableR1_robustness_definitions.csv"), index=False)

    # robustness of adjusted model: 2+ fills as outcome, ages 18-64
    young2 = d[d.age < 65].copy(); young2["glp1"] = (young2.glp_fills >= 2).astype(int)
    rob_fit = model(young2, common + ["insurance_Private (<65)", "age_group_50-64"], "age_18_64_two_plus_fills")
    rob_fit.to_csv(os.path.join(TAB, "tableR2_adjusted_two_plus_fills.csv"), index=False)

    # Figures
    order_ins = ["Private (<65)", "Public only (<65)", "Uninsured (<65)", "Medicare only (65+)",
                 "Medicare + private (65+)", "Medicare + other public (65+)"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=False)
    for ax, status, color in zip(axes, ["Diabetes", "No diabetes"], ["#3366aa", "#cc7733"]):
        s = t4[(t4.diabetes_status == status) & (t4.variable == "insurance")].set_index("group").reindex(order_ins).dropna(subset=["estimate"])
        ax.barh(s.index, s.estimate, xerr=[s.estimate - s.ci_low, s.ci_high - s.estimate], color=color, capsize=3)
        ax.invert_yaxis(); ax.set_xlabel("% of adults with any GLP-1 fill")
        ax.set_title(f"Adults with {status.lower()}" if status == "Diabetes" else "Adults without diabetes")
        ax.set_xlim(left=0)
    fig.suptitle("GLP-1 use by insurance, MEPS 2023-2024 (weighted, 95% CI)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "figure1_use_by_insurance.png"), dpi=200); plt.close(fig)

    order_inc = ["Poor (<100% FPL)", "Near poor (100-124%)", "Low (125-199%)", "Middle (200-399%)", "High (400%+)"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    xs = np.arange(len(order_inc)); wbar = 0.38
    for i, (status, color) in enumerate([("Diabetes", "#3366aa"), ("No diabetes", "#cc7733")]):
        s = t4[(t4.diabetes_status == status) & (t4.variable == "income")].set_index("group").reindex(order_inc)
        ax.bar(xs + (i - 0.5) * wbar, s.estimate, wbar, yerr=[s.estimate - s.ci_low, s.ci_high - s.estimate],
               color=color, capsize=3, label=status)
    ax.set_xticks(xs); ax.set_xticklabels([o.replace(" (", "\n(") for o in order_inc], fontsize=8)
    ax.set_ylabel("% of adults with any GLP-1 fill"); ax.legend()
    ax.set_title("GLP-1 use by family income, MEPS 2023-2024 (weighted, 95% CI)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "figure2_use_by_income.png"), dpi=200); plt.close(fig)
    print("done")


if __name__ == "__main__":
    main()
