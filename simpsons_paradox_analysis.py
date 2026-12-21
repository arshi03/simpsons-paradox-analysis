"""
Simpson's Paradox in Real-World Data: Analysis of Four Case Studies
====================================================================
Term Project - B.Sc. (Honours) Data Science and Artificial Intelligence
Indian Institute of Technology Guwahati

Running this one file reproduces every number, table, CSV and figure
used in the report:

    python simpsons_paradox_analysis.py

Outputs:
    data/     -> CSV datasets (summary and row-level)
    figures/  -> PNG figures used in the report (Fig. 1 to Fig. 5)
    results_summary.txt -> all printed results, saved to a text file

Case studies:
    1. UC Berkeley graduate admissions, 1973   (real data, Bickel et al. 1975)
    2. COVID-19 case fatality, Italy vs China  (real data, von Kugelgen et al. 2021)
    3. A/B test click-through rates            (synthetic, constructed)
    4. Gender pay comparison by occupation     (synthetic, constructed)
"""

import os
import io
import contextlib

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # draw figures to files without needing a screen
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.stats import chi2_contingency, ttest_ind

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
FIG_DIR = os.path.join(HERE, "figures")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.axisbelow": True,
})

# Two colours used for every figure: group 1 (blue) vs group 2 (orange)
C1, C2 = "#2F6DB5", "#E07B39"


# ----------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------
def mantel_haenszel_or(strata):
    """
    Mantel-Haenszel common odds ratio across strata.
    Each stratum is (a, b, c, d) for a 2x2 table:
                 success  failure
        group 1     a        b
        group 2     c        d
    OR > 1 means group 1 does better after adjusting for the strata.
    """
    num = sum(a * d / (a + b + c + d) for a, b, c, d in strata)
    den = sum(b * c / (a + b + c + d) for a, b, c, d in strata)
    return num / den


def crude_or(a, b, c, d):
    """Odds ratio for a single (pooled) 2x2 table."""
    return (a * d) / (b * c)


def two_panel_figure(agg_labels, agg_values, strata_labels, s1, s2,
                     name1, name2, ylabel, title, fname, fmt="{:.1f}%",
                     xlabel=""):
    """Left panel: pooled comparison. Right panel: stratified comparison."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 2.4]})

    bars = ax1.bar(agg_labels, agg_values, color=[C1, C2], width=0.55,
                   edgecolor="white")
    for b, v in zip(bars, agg_values):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height(),
                 fmt.format(v), ha="center", va="bottom",
                 fontsize=12, fontweight="bold")
    ax1.set_title("(a) Aggregated (pooled) data", fontsize=12,
                  fontweight="bold")
    ax1.set_ylabel(ylabel)
    ax1.set_ylim(0, max(agg_values) * 1.2)

    x = np.arange(len(strata_labels))
    w = 0.38
    ax2.bar(x - w / 2, s1, w, label=name1, color=C1, edgecolor="white")
    ax2.bar(x + w / 2, s2, w, label=name2, color=C2, edgecolor="white")
    ax2.set_xticks(x)
    ax2.set_xticklabels(strata_labels)
    ax2.set_title("(b) Stratified by the confounding variable",
                  fontsize=12, fontweight="bold")
    ax2.set_ylabel(ylabel)
    ax2.set_xlabel(xlabel)
    ax2.legend(frameon=False)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout()
    path = os.path.join(FIG_DIR, fname)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved figure: figures/{fname}")

    # Narrow, stacked version sized for one column of the two-column report
    col_dir = os.path.join(FIG_DIR, "report_column")
    os.makedirs(col_dir, exist_ok=True)
    with plt.rc_context({"font.size": 9}):
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(4.3, 5.6), gridspec_kw={"height_ratios": [1, 1.25]})
        bars = ax1.bar(agg_labels, agg_values, color=[C1, C2], width=0.5,
                       edgecolor="white")
        for b, v in zip(bars, agg_values):
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height(),
                     fmt.format(v), ha="center", va="bottom",
                     fontsize=9, fontweight="bold")
        ax1.set_title("(a) Aggregated (pooled) data", fontsize=9.5,
                      fontweight="bold")
        ax1.set_ylabel(ylabel, fontsize=8.5)
        ax1.set_ylim(0, max(agg_values) * 1.22)
        ax2.bar(x - w / 2, s1, w, label=name1, color=C1, edgecolor="white")
        ax2.bar(x + w / 2, s2, w, label=name2, color=C2, edgecolor="white")
        ax2.set_xticks(x)
        ax2.set_xticklabels(strata_labels, fontsize=8,
                            rotation=30 if len(strata_labels) > 6 or
                            max(len(t) for t in strata_labels) > 8 else 0)
        ax2.set_title("(b) Stratified by the confounding variable",
                      fontsize=9.5, fontweight="bold")
        ax2.set_ylabel(ylabel, fontsize=8.5)
        ax2.set_xlabel(xlabel, fontsize=8.5)
        ax2.legend(frameon=False, fontsize=8.5)
        fig.tight_layout()
        fig.savefig(os.path.join(col_dir, fname), dpi=300, bbox_inches="tight")
        plt.close(fig)


# ----------------------------------------------------------------------
# CASE 1: UC Berkeley graduate admissions, Fall 1973
# Source: Bickel, Hammel & O'Connell (1975), Science 187(4175).
# The six largest departments (anonymised A-F in the original paper).
# ----------------------------------------------------------------------
def case_berkeley():
    print("\n" + "=" * 70)
    print("CASE 1: UC BERKELEY GRADUATE ADMISSIONS (1973) - real data")
    print("=" * 70)

    rows = [  # Department, Gender, Admitted, Rejected
        ("A", "Male", 512, 313), ("A", "Female", 89, 19),
        ("B", "Male", 353, 207), ("B", "Female", 17, 8),
        ("C", "Male", 120, 205), ("C", "Female", 202, 391),
        ("D", "Male", 138, 279), ("D", "Female", 131, 244),
        ("E", "Male", 53, 138),  ("E", "Female", 94, 299),
        ("F", "Male", 22, 351),  ("F", "Female", 24, 317),
    ]
    df = pd.DataFrame(rows, columns=["Department", "Gender",
                                     "Admitted", "Rejected"])
    df["Applicants"] = df["Admitted"] + df["Rejected"]
    df["Admission_Rate_Percent"] = (100 * df["Admitted"] /
                                    df["Applicants"]).round(1)
    df.to_csv(os.path.join(DATA_DIR, "berkeley_admissions_summary.csv"),
              index=False)

    # Row-level file: one row per applicant (4,526 rows)
    recs = []
    for r in df.itertuples():
        recs += [(r.Department, r.Gender, 1)] * r.Admitted
        recs += [(r.Department, r.Gender, 0)] * r.Rejected
    pd.DataFrame(recs, columns=["Department", "Gender", "Admitted"]).to_csv(
        os.path.join(DATA_DIR, "berkeley_admissions_individual.csv"),
        index=False)

    agg = df.groupby("Gender")[["Admitted", "Applicants"]].sum()
    agg["Rate"] = 100 * agg["Admitted"] / agg["Applicants"]
    m, f = agg.loc["Male"], agg.loc["Female"]
    print(f"Aggregate - Male:   {m.Admitted:.0f}/{m.Applicants:.0f} = {m.Rate:.1f}%")
    print(f"Aggregate - Female: {f.Admitted:.0f}/{f.Applicants:.0f} = {f.Rate:.1f}%")
    print(f"Aggregate gap: {m.Rate - f.Rate:.1f} percentage points in favour of men")

    piv = df.pivot(index="Department", columns="Gender",
                   values="Admission_Rate_Percent")[["Male", "Female"]]
    piv["Female_minus_Male"] = (piv["Female"] - piv["Male"]).round(1)
    share = df.pivot(index="Department", columns="Gender", values="Applicants")
    share = (100 * share / share.sum()).round(1)
    piv["Share_of_all_women_applying_%"] = share["Female"]
    piv["Share_of_all_men_applying_%"] = share["Male"]
    dept_rate = df.groupby("Department")[["Admitted", "Applicants"]].sum()
    piv["Overall_dept_admit_rate_%"] = (100 * dept_rate["Admitted"] /
                                        dept_rate["Applicants"]).round(1)
    print("\nBy department:")
    print(piv.to_string())
    print(f"Departments where women's rate >= men's: "
          f"{(piv['Female_minus_Male'] >= 0).sum()} of 6")

    table = [[m.Admitted, m.Applicants - m.Admitted],
             [f.Admitted, f.Applicants - f.Admitted]]
    chi2, p, _, _ = chi2_contingency(table)
    print(f"\nChi-square test on pooled table: chi2 = {chi2:.1f}, p = {p:.2e}")

    strata = []
    for d in "ABCDEF":
        fm = df[(df.Department == d) & (df.Gender == "Female")].iloc[0]
        ml = df[(df.Department == d) & (df.Gender == "Male")].iloc[0]
        strata.append((fm.Admitted, fm.Rejected, ml.Admitted, ml.Rejected))
    print(f"Crude odds ratio (women vs men):            "
          f"{crude_or(f.Admitted, f.Applicants - f.Admitted, m.Admitted, m.Applicants - m.Admitted):.2f}")
    print(f"Mantel-Haenszel odds ratio (women vs men):  "
          f"{mantel_haenszel_or(strata):.2f}  (adjusted for department)")

    two_panel_figure(
        ["Men", "Women"], [m.Rate, f.Rate],
        [f"Dept {d}" for d in "ABCDEF"],
        piv["Male"].values, piv["Female"].values, "Men", "Women",
        "Admission rate (%)",
        "UC Berkeley graduate admissions, 1973 (six largest departments)",
        "figure2_berkeley_admissions.png")


# ----------------------------------------------------------------------
# CASE 2: COVID-19 case fatality rates, Italy vs China
# Source: von Kugelgen, Gresele & Scholkopf (2021), IEEE Trans. AI 2(1),
# Table III / Table VII, compiled from:
#   China CDC report of 44,672 confirmed cases (Wu & McGoogan, JAMA 2020)
#   Istituto Superiore di Sanita (ISS) bulletin, Italy, 9 March 2020
# ----------------------------------------------------------------------
def case_covid():
    print("\n" + "=" * 70)
    print("CASE 2: COVID-19 CASE FATALITY RATES, ITALY vs CHINA - real data")
    print("=" * 70)

    ages = ["0-9", "10-19", "20-29", "30-39", "40-49",
            "50-59", "60-69", "70-79", "80+"]
    italy_cases = [43, 85, 296, 470, 891, 1453, 1471, 1785, 1532]
    italy_deaths = [0, 0, 0, 0, 1, 3, 37, 114, 202]
    china_cases = [416, 549, 3619, 7600, 8571, 10008, 8583, 3918, 1408]
    china_deaths = [0, 1, 7, 18, 38, 130, 309, 312, 208]

    df = pd.DataFrame({
        "Age_Group": ages * 2,
        "Country": ["Italy"] * 9 + ["China"] * 9,
        "Confirmed_Cases": italy_cases + china_cases,
        "Deaths": italy_deaths + china_deaths,
    })
    df["CFR_Percent"] = (100 * df["Deaths"] / df["Confirmed_Cases"]).round(2)
    df["Source_Date"] = ["Italy ISS bulletin, 9 Mar 2020"] * 9 + \
                        ["China CDC report, 17 Feb 2020"] * 9
    df.to_csv(os.path.join(DATA_DIR, "covid_cfr_italy_china.csv"), index=False)

    agg = df.groupby("Country")[["Deaths", "Confirmed_Cases"]].sum()
    agg["CFR"] = 100 * agg["Deaths"] / agg["Confirmed_Cases"]
    it, cn = agg.loc["Italy"], agg.loc["China"]
    print(f"Aggregate - Italy: {it.Deaths:.0f}/{it.Confirmed_Cases:.0f} = {it.CFR:.2f}%")
    print(f"Aggregate - China: {cn.Deaths:.0f}/{cn.Confirmed_Cases:.0f} = {cn.CFR:.2f}%")

    piv = df.pivot(index="Age_Group", columns="Country",
                   values="CFR_Percent").loc[ages][["Italy", "China"]]
    piv["Italy_minus_China"] = (piv["Italy"] - piv["China"]).round(2)
    cases = df.pivot(index="Age_Group", columns="Country",
                     values="Confirmed_Cases").loc[ages]
    share = (100 * cases / cases.sum()).round(1)
    piv["Italy_case_share_%"] = share["Italy"]
    piv["China_case_share_%"] = share["China"]
    print("\nBy age group:")
    print(piv.to_string())
    print(f"Age groups where Italy's CFR <= China's: "
          f"{(piv['Italy_minus_China'] <= 0).sum()} of 9")
    old_it = share.loc[["60-69", "70-79", "80+"], "Italy"].sum()
    old_cn = share.loc[["60-69", "70-79", "80+"], "China"].sum()
    print(f"Share of cases aged 60+: Italy {old_it:.1f}%, China {old_cn:.1f}%")

    # Direct age standardisation: Italy's age-specific CFRs applied to
    # China's case age-mix ("what would Italy's CFR be with China's cases?")
    w = cases["China"] / cases["China"].sum()
    it_rates = df[df.Country == "Italy"].set_index("Age_Group").loc[ages]
    it_std = (w * it_rates["Deaths"] / it_rates["Confirmed_Cases"]).sum() * 100
    print(f"Italy CFR standardised to China's case age-mix: {it_std:.2f}% "
          f"(vs China's {cn.CFR:.2f}%)")

    table = [[it.Deaths, it.Confirmed_Cases - it.Deaths],
             [cn.Deaths, cn.Confirmed_Cases - cn.Deaths]]
    chi2, p, _, _ = chi2_contingency(table)
    print(f"Chi-square test on pooled table: chi2 = {chi2:.1f}, p = {p:.2e}")

    two_panel_figure(
        ["Italy", "China"], [it.CFR, cn.CFR], ages,
        piv["Italy"].values, piv["China"].values, "Italy", "China",
        "Case fatality rate (%)",
        "COVID-19 case fatality rate: Italy (9 Mar 2020) vs China (Feb 2020)",
        "figure3_covid_cfr.png", fmt="{:.1f}%", xlabel="Age group (years)")


# ----------------------------------------------------------------------
# CASE 3: A/B test click-through rate (synthetic, constructed)
# A traffic-allocation fault sends most desktop users to Design A and
# most mobile users to Design B. Desktop users click more in general.
# ----------------------------------------------------------------------
def case_ab_test():
    print("\n" + "=" * 70)
    print("CASE 3: A/B TEST CLICK-THROUGH RATES - synthetic data")
    print("=" * 70)

    rows = [  # Design, Device, Users, Clicks
        ("A", "Desktop", 4000, 600), ("A", "Mobile", 1000, 80),
        ("B", "Desktop", 1000, 180), ("B", "Mobile", 4000, 400),
    ]
    df = pd.DataFrame(rows, columns=["Design", "Device", "Users", "Clicks"])
    df["CTR_Percent"] = (100 * df["Clicks"] / df["Users"]).round(1)
    df.to_csv(os.path.join(DATA_DIR, "ab_test_ctr_summary.csv"), index=False)

    # Row-level file: one row per user session (10,000 rows), shuffled
    recs = []
    for r in df.itertuples():
        recs += [(r.Design, r.Device, 1)] * r.Clicks
        recs += [(r.Design, r.Device, 0)] * (r.Users - r.Clicks)
    sessions = pd.DataFrame(recs, columns=["Design", "Device", "Clicked"])
    sessions = sessions.sample(frac=1, random_state=42).reset_index(drop=True)
    sessions.insert(0, "Session_ID", np.arange(1, len(sessions) + 1))
    sessions.to_csv(os.path.join(DATA_DIR, "ab_test_sessions.csv"), index=False)

    agg = df.groupby("Design")[["Clicks", "Users"]].sum()
    agg["CTR"] = 100 * agg["Clicks"] / agg["Users"]
    a, b = agg.loc["A"], agg.loc["B"]
    print(f"Aggregate - Design A: {a.Clicks:.0f}/{a.Users:.0f} = {a.CTR:.1f}%")
    print(f"Aggregate - Design B: {b.Clicks:.0f}/{b.Users:.0f} = {b.CTR:.1f}%")

    piv = df.pivot(index="Device", columns="Design", values="CTR_Percent")
    piv["B_minus_A"] = (piv["B"] - piv["A"]).round(1)
    print("\nBy device:")
    print(piv.to_string())
    mix = df.pivot(index="Design", columns="Device", values="Users")
    print("\nTraffic mix (users):")
    print(mix.to_string())

    table = [[a.Clicks, a.Users - a.Clicks], [b.Clicks, b.Users - b.Clicks]]
    chi2, p, _, _ = chi2_contingency(table)
    print(f"\nChi-square test on pooled table: chi2 = {chi2:.1f}, p = {p:.4f}")
    for dev in ["Desktop", "Mobile"]:
        ra = df[(df.Design == "A") & (df.Device == dev)].iloc[0]
        rb = df[(df.Design == "B") & (df.Device == dev)].iloc[0]
        c2, pp, _, _ = chi2_contingency([[rb.Clicks, rb.Users - rb.Clicks],
                                         [ra.Clicks, ra.Users - ra.Clicks]])
        print(f"  {dev}: B vs A chi2 = {c2:.2f}, p = {pp:.4f}")
    strata = []
    for dev in ["Desktop", "Mobile"]:
        ra = df[(df.Design == "A") & (df.Device == dev)].iloc[0]
        rb = df[(df.Design == "B") & (df.Device == dev)].iloc[0]
        strata.append((rb.Clicks, rb.Users - rb.Clicks,
                       ra.Clicks, ra.Users - ra.Clicks))
    print(f"Crude odds ratio (B vs A):           "
          f"{crude_or(b.Clicks, b.Users - b.Clicks, a.Clicks, a.Users - a.Clicks):.2f}")
    print(f"Mantel-Haenszel odds ratio (B vs A): {mantel_haenszel_or(strata):.2f}"
          f"  (adjusted for device)")

    two_panel_figure(
        ["Design A", "Design B"], [a.CTR, b.CTR], ["Desktop", "Mobile"],
        piv["A"].values, piv["B"].values, "Design A", "Design B",
        "Click-through rate (%)",
        "A/B test click-through rate (synthetic data, 10,000 sessions)",
        "figure4_ab_testing.png", xlabel="Device type")


# ----------------------------------------------------------------------
# CASE 4: Gender pay comparison by occupation (synthetic, constructed)
# Salaries are drawn from normal distributions and then shifted so each
# group mean is exactly the designed value (makes results reproducible).
# ----------------------------------------------------------------------
def case_wage_gap():
    print("\n" + "=" * 70)
    print("CASE 4: GENDER PAY BY OCCUPATION - synthetic data")
    print("=" * 70)

    design = [  # Occupation, Gender, Headcount, Mean salary (USD), SD
        ("Engineering", "Male", 300, 95000, 8000),
        ("Engineering", "Female", 200, 97000, 8000),
        ("Sales", "Male", 150, 70000, 6000),
        ("Sales", "Female", 150, 71500, 6000),
        ("Operations", "Male", 100, 55000, 5000),
        ("Operations", "Female", 150, 56000, 5000),
        ("Administration", "Male", 50, 45000, 4000),
        ("Administration", "Female", 100, 46000, 4000),
    ]
    rng = np.random.default_rng(42)
    recs = []
    for occ, g, n, mu, sd in design:
        z = rng.normal(0, 1, n)
        z = (z - z.mean()) / z.std()          # exact mean 0, sd 1
        salaries = np.round(mu + sd * z).astype(int)
        salaries += mu - int(round(salaries.mean()))  # fix rounding drift
        recs += [(occ, g, s) for s in salaries]
    df = pd.DataFrame(recs, columns=["Occupation", "Gender", "Salary_USD"])
    df.insert(0, "Employee_ID", np.arange(1, len(df) + 1))
    df.to_csv(os.path.join(DATA_DIR, "wage_gap_employees.csv"), index=False)

    summ = (df.groupby(["Occupation", "Gender"])["Salary_USD"]
              .agg(Employees="count", Avg_Salary_USD="mean")
              .round(0).reset_index())
    summ.to_csv(os.path.join(DATA_DIR, "wage_gap_summary.csv"), index=False)

    agg = df.groupby("Gender")["Salary_USD"].mean()
    gap = agg["Male"] - agg["Female"]
    print(f"Employees: {len(df)} ({(df.Gender=='Male').sum()} men, "
          f"{(df.Gender=='Female').sum()} women)")
    print(f"Aggregate - Men:   ${agg['Male']:,.0f}")
    print(f"Aggregate - Women: ${agg['Female']:,.0f}")
    print(f"Aggregate gap: ${gap:,.0f} ({100*gap/agg['Male']:.1f}% of men's average)")

    order = ["Engineering", "Sales", "Operations", "Administration"]
    piv = df.groupby(["Occupation", "Gender"])["Salary_USD"].mean() \
            .unstack().loc[order][["Male", "Female"]].round(0)
    piv["Female_minus_Male"] = piv["Female"] - piv["Male"]
    heads = df.groupby(["Occupation", "Gender"]).size().unstack().loc[order]
    piv["Women_%_of_occupation"] = (100 * heads["Female"] /
                                    heads.sum(axis=1)).round(1)
    print("\nBy occupation:")
    print(piv.to_string())

    t, p = ttest_ind(df[df.Gender == "Male"].Salary_USD,
                     df[df.Gender == "Female"].Salary_USD, equal_var=False)
    print(f"\nWelch t-test, pooled (men vs women): t = {t:.2f}, p = {p:.2e}")
    for occ in order:
        sub = df[df.Occupation == occ]
        t, p = ttest_ind(sub[sub.Gender == "Female"].Salary_USD,
                         sub[sub.Gender == "Male"].Salary_USD, equal_var=False)
        print(f"  {occ:15s} women vs men: t = {t:.2f}, p = {p:.4f}")

    # Linear regression: salary ~ female + occupation dummies (plain numpy)
    X = pd.get_dummies(df["Occupation"], drop_first=True).astype(float)
    X.insert(0, "Female", (df["Gender"] == "Female").astype(float))
    X.insert(0, "Intercept", 1.0)
    beta, *_ = np.linalg.lstsq(X.values, df["Salary_USD"].values, rcond=None)
    resid = df["Salary_USD"].values - X.values @ beta
    sigma2 = resid @ resid / (len(df) - X.shape[1])
    se = np.sqrt(np.diag(sigma2 * np.linalg.inv(X.values.T @ X.values)))
    print(f"Regression, Female coefficient without occupation: "
          f"${agg['Female'] - agg['Male']:,.0f}")
    print(f"Regression, Female coefficient controlling for occupation: "
          f"${beta[1]:,.0f} (SE ${se[1]:,.0f})")

    two_panel_figure(
        ["Men", "Women"], [agg["Male"] / 1000, agg["Female"] / 1000], order,
        piv["Male"].values / 1000, piv["Female"].values / 1000, "Men", "Women",
        "Average salary (USD thousands)",
        "Average salary by gender (synthetic company, 1,200 employees)",
        "figure5_wage_gap.png", fmt="${:.1f}k", xlabel="Occupation")


# ----------------------------------------------------------------------
# Workflow diagram for Section 3.1 of the report
# ----------------------------------------------------------------------
def workflow_figure():
    steps = [
        ("1. Data\ncollection", "Real: Berkeley,\nCOVID-19\nSynthetic: A/B, pay"),
        ("2. Aggregate\nanalysis", "Pool all groups;\ncompare overall\nrates / means"),
        ("3. Stratified\nanalysis", "Split by the\nconfounder; compare\nwithin each stratum"),
        ("4. Detect\nreversal", "Does the sign of\nthe difference\nflip?"),
        ("5. Explain &\ntest", "Group mix of the\nconfounder; chi-square,\nt-test, MH odds ratio"),
    ]
    fig, ax = plt.subplots(figsize=(13, 2.6))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 2.5)
    ax.axis("off")
    for i, (head, body) in enumerate(steps):
        x = 0.2 + i * 2.6
        box = FancyBboxPatch((x, 0.1), 2.1, 2.3,
                             boxstyle="round,pad=0.02,rounding_size=0.15",
                             fc="#EAF1FA", ec=C1, lw=1.6)
        ax.add_patch(box)
        ax.text(x + 1.05, 1.85, head, ha="center", va="center",
                fontsize=11, fontweight="bold", color="#1B3F6B")
        ax.text(x + 1.05, 0.8, body, ha="center", va="center", fontsize=9.5)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + 2.55, 1.25), xytext=(x + 2.15, 1.25),
                        arrowprops=dict(arrowstyle="-|>", color=C2, lw=2))
    ax.set_title("Analysis workflow applied to each case study",
                 fontsize=13, fontweight="bold")
    fig.savefig(os.path.join(FIG_DIR, "figure1_workflow.png"),
                dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Vertical version for one column of the report
    fig, ax = plt.subplots(figsize=(4.3, 5.6))
    ax.set_xlim(0, 4.3)
    ax.set_ylim(0, 5.6)
    ax.axis("off")
    for i, (head, body) in enumerate(steps):
        y = 4.55 - i * 1.1
        ax.add_patch(FancyBboxPatch((0.1, y), 4.1, 0.85,
                     boxstyle="round,pad=0.02,rounding_size=0.1",
                     fc="#EAF1FA", ec=C1, lw=1.3))
        ax.text(0.25, y + 0.6, head.replace("\n", " "), ha="left",
                va="center", fontsize=9, fontweight="bold", color="#1B3F6B")
        ax.text(0.25, y + 0.25, body.replace("\n", " ")
                .replace("COVID-19 Synthetic", "COVID-19. Synthetic")
                .replace("chi-square, t-test, MH odds ratio", "statistical tests"),
                ha="left",
                va="center", fontsize=7.5)
        if i < len(steps) - 1:
            ax.annotate("", xy=(2.15, y - 0.24), xytext=(2.15, y - 0.01),
                        arrowprops=dict(arrowstyle="-|>", color=C2, lw=1.6))
    col_dir = os.path.join(FIG_DIR, "report_column")
    os.makedirs(col_dir, exist_ok=True)
    fig.savefig(os.path.join(col_dir, "figure1_workflow.png"),
                dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  saved figure: figures/figure1_workflow.png")


def main():
    buf = io.StringIO()

    class Tee(io.TextIOBase):
        def write(self, s):
            buf.write(s)
            return os.sys.__stdout__.write(s)

    with contextlib.redirect_stdout(Tee()):
        print("SIMPSON'S PARADOX - FULL ANALYSIS")
        case_berkeley()
        case_covid()
        case_ab_test()
        case_wage_gap()
        print("\n" + "=" * 70)
        workflow_figure()
        print("Done. CSVs are in data/, figures are in figures/.")

    with open(os.path.join(HERE, "results_summary.txt"), "w") as fh:
        fh.write(buf.getvalue())


if __name__ == "__main__":
    main()
