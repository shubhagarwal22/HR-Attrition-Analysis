"""
==============================================================
 HR Employee Attrition Analysis
 IBM HR Analytics Dataset (1,470 records)
 Author  : Shubh Agarwal
 Tools   : Python, Pandas, NumPy, Matplotlib, Seaborn
 Goal    : Identify key attrition drivers and high-risk
           employee segments to guide HR retention strategy
==============================================================
"""

# ── 0. Imports ────────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
import os

warnings.filterwarnings("ignore")

# ── 1. Config ─────────────────────────────────────────────────────────────────
DATA_PATH   = "WA_Fn-UseC_-HR-Employee-Attrition.csv"
OUTPUT_DIR  = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Brand palette (consistent across every chart)
CLR_YES   = "#E05C5C"   # attrition = Yes  → red
CLR_NO    = "#4A90D9"   # attrition = No   → blue
CLR_BG    = "#F8F9FA"   # figure background
CLR_GRID  = "#E0E0E0"   # gridlines
ACCENT    = "#2C3E6B"   # titles / highlights
FONT      = "DejaVu Sans"

plt.rcParams.update({
    "font.family"       : FONT,
    "figure.facecolor"  : CLR_BG,
    "axes.facecolor"    : "white",
    "axes.spines.top"   : False,
    "axes.spines.right" : False,
    "axes.grid"         : True,
    "grid.color"        : CLR_GRID,
    "grid.linewidth"    : 0.6,
    "axes.titleweight"  : "bold",
    "axes.titlesize"    : 13,
    "axes.labelsize"    : 11,
})

def save(fig, name):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=CLR_BG)
    plt.close(fig)
    print(f"  ✓  saved → {path}")


# ──────────────────────────────────────────────────────────────────────────────
# SECTION 1 — DATA LOADING & CLEANING
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("  SECTION 1 — DATA LOADING & CLEANING")
print("="*65)

df = pd.read_csv(DATA_PATH)
print(f"\nRaw shape : {df.shape[0]:,} rows × {df.shape[1]} columns")

# Drop zero-variance / irrelevant columns
drop_cols = ["EmployeeCount", "Over18", "StandardHours", "EmployeeNumber"]
df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

# Encode Attrition as binary for numeric analysis
df["AttritionBinary"] = (df["Attrition"] == "Yes").astype(int)

# Check missing values
missing = df.isnull().sum()
print(f"\nMissing values : {missing.sum()} total")
print(f"Duplicate rows : {df.duplicated().sum()}")
print(f"Attrition rate : {df['AttritionBinary'].mean():.1%}  "
      f"({df['AttritionBinary'].sum():,} left / "
      f"{len(df) - df['AttritionBinary'].sum():,} stayed)\n")

# Satisfaction label maps (1–4 scale)
SAT_MAP   = {1: "Low", 2: "Medium", 3: "High", 4: "Very High"}
WLB_MAP   = {1: "Bad", 2: "Good", 3: "Better", 4: "Best"}
TRAVEL_ORDER = ["Non-Travel", "Travel_Rarely", "Travel_Frequently"]

print("Columns retained :")
print(df.dtypes.to_string())


# ──────────────────────────────────────────────────────────────────────────────
# SECTION 2 — OVERVIEW DASHBOARD (Fig 1)
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("  SECTION 2 — OVERVIEW DASHBOARD")
print("="*65)

fig = plt.figure(figsize=(20, 14), facecolor=CLR_BG)
fig.suptitle("IBM HR Employee Attrition — Executive Overview Dashboard",
             fontsize=18, fontweight="bold", color=ACCENT, y=0.98)
gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.55, wspace=0.4)

palette = {"Yes": CLR_YES, "No": CLR_NO}

# ── 2a. KPI cards ─────────────────────────────────────────────────────────────
kpis = [
    ("Total Employees", f"{len(df):,}", ACCENT),
    ("Left Company",    f"{df['AttritionBinary'].sum():,}", CLR_YES),
    ("Attrition Rate",  f"{df['AttritionBinary'].mean():.1%}", CLR_YES),
    ("Avg Age",         f"{df['Age'].mean():.1f} yrs", ACCENT),
    ("Avg Monthly Income", f"${df['MonthlyIncome'].mean():,.0f}", ACCENT),
    ("Avg Tenure",      f"{df['YearsAtCompany'].mean():.1f} yrs", ACCENT),
    ("Overtime Workers",f"{(df['OverTime']=='Yes').sum():,}", "#E08C3E"),
    ("Avg Job Satisfaction", f"{df['JobSatisfaction'].mean():.2f}/4", ACCENT),
]

for i, (label, val, color) in enumerate(kpis):
    ax = fig.add_subplot(gs[0, i % 4]) if i < 4 else fig.add_subplot(gs[1, i % 4])
    if i == 4:
        pass
    ax.set_facecolor("white")
    ax.text(0.5, 0.62, val,   ha="center", va="center", fontsize=22,
            fontweight="bold", color=color, transform=ax.transAxes)
    ax.text(0.5, 0.28, label, ha="center", va="center", fontsize=9,
            color="#666", transform=ax.transAxes)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(color)
        spine.set_linewidth(2)
    ax.set_xticks([]); ax.set_yticks([])
    ax.grid(False)

# ── 2b. Attrition donut ───────────────────────────────────────────────────────
ax_donut = fig.add_subplot(gs[2, 0])
counts = df["Attrition"].value_counts()
wedges, texts, autotexts = ax_donut.pie(
    counts, labels=None, autopct="%1.1f%%", startangle=90,
    colors=[CLR_YES, CLR_NO], pctdistance=0.78,
    wedgeprops=dict(width=0.5, edgecolor="white", linewidth=2))
for at in autotexts:
    at.set(fontsize=11, fontweight="bold", color="white")
ax_donut.set_title("Attrition Split", pad=12)
ax_donut.legend(wedges, ["Left", "Stayed"], loc="lower center",
                ncol=2, frameon=False, fontsize=9)

# ── 2c. Attrition by Department ───────────────────────────────────────────────
ax_dept = fig.add_subplot(gs[2, 1])
dept_attr = df.groupby("Department")["AttritionBinary"].mean().sort_values(ascending=True) * 100
bars = ax_dept.barh(dept_attr.index, dept_attr.values,
                    color=[CLR_YES if v > 15 else CLR_NO for v in dept_attr.values],
                    edgecolor="white", height=0.55)
for bar, val in zip(bars, dept_attr.values):
    ax_dept.text(val + 0.5, bar.get_y() + bar.get_height()/2,
                 f"{val:.1f}%", va="center", fontsize=9, fontweight="bold")
ax_dept.set_title("Attrition Rate by Department")
ax_dept.set_xlabel("Attrition %")
ax_dept.set_xlim(0, dept_attr.max() * 1.3)

# ── 2d. Age distribution ──────────────────────────────────────────────────────
ax_age = fig.add_subplot(gs[2, 2])
for val, grp in df.groupby("Attrition"):
    ax_age.hist(grp["Age"], bins=20, alpha=0.65, label=val,
                color=palette[val], edgecolor="white")
ax_age.set_title("Age Distribution by Attrition")
ax_age.set_xlabel("Age"); ax_age.set_ylabel("Count")
ax_age.legend(frameon=False, fontsize=9)

# ── 2e. Monthly income distribution ──────────────────────────────────────────
ax_inc = fig.add_subplot(gs[2, 3])
for val, grp in df.groupby("Attrition"):
    ax_inc.hist(grp["MonthlyIncome"], bins=25, alpha=0.65, label=val,
                color=palette[val], edgecolor="white")
ax_inc.set_title("Monthly Income by Attrition")
ax_inc.set_xlabel("Monthly Income ($)"); ax_inc.set_ylabel("Count")
ax_inc.legend(frameon=False, fontsize=9)

save(fig, "01_overview_dashboard.png")


# ──────────────────────────────────────────────────────────────────────────────
# SECTION 3 — KEY DRIVER ANALYSIS (Fig 2)
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("  SECTION 3 — KEY DRIVER ANALYSIS")
print("="*65)

fig, axes = plt.subplots(2, 3, figsize=(20, 12), facecolor=CLR_BG)
fig.suptitle("Key Attrition Drivers — Categorical & Satisfaction Analysis",
             fontsize=16, fontweight="bold", color=ACCENT, y=1.01)

def attrition_rate_bar(ax, col, order=None, title="", xlabel="", rotate=0):
    """Plot attrition rate (%) per category as a bar chart."""
    rates = df.groupby(col)["AttritionBinary"].mean() * 100
    if order:
        rates = rates.reindex(order)
    bars = ax.bar(rates.index.astype(str), rates.values,
                  color=[CLR_YES if v >= rates.mean() else CLR_NO for v in rates.values],
                  edgecolor="white", width=0.6)
    ax.axhline(rates.mean(), color=ACCENT, linestyle="--", linewidth=1.2,
               label=f"Avg {rates.mean():.1f}%")
    for bar, val in zip(bars, rates.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel("Attrition Rate (%)")
    ax.legend(frameon=False, fontsize=9)
    if rotate:
        ax.set_xticklabels(ax.get_xticklabels(), rotation=rotate, ha="right")
    ax.set_ylim(0, rates.max() * 1.3)

# 3a. Job Satisfaction
df["JobSatLabel"] = df["JobSatisfaction"].map(SAT_MAP)
attrition_rate_bar(axes[0,0], "JobSatLabel",
                   order=["Low","Medium","High","Very High"],
                   title="Attrition by Job Satisfaction",
                   xlabel="Satisfaction Level")

# 3b. Overtime
attrition_rate_bar(axes[0,1], "OverTime",
                   title="Attrition by Overtime",
                   xlabel="Works Overtime")

# 3c. Business Travel
attrition_rate_bar(axes[0,2], "BusinessTravel",
                   order=TRAVEL_ORDER,
                   title="Attrition by Business Travel",
                   xlabel="Travel Frequency", rotate=15)

# 3d. Work-Life Balance
df["WLBLabel"] = df["WorkLifeBalance"].map(WLB_MAP)
attrition_rate_bar(axes[1,0], "WLBLabel",
                   order=["Bad","Good","Better","Best"],
                   title="Attrition by Work-Life Balance",
                   xlabel="WLB Rating")

# 3e. Years Since Last Promotion (binned)
bins = [0, 1, 3, 6, 10, 40]
labels = ["0-1 yr", "1-3 yrs", "3-6 yrs", "6-10 yrs", "10+ yrs"]
df["PromoBin"] = pd.cut(df["YearsSinceLastPromotion"], bins=bins, labels=labels)
attrition_rate_bar(axes[1,1], "PromoBin",
                   order=labels,
                   title="Attrition by Years Since Promotion",
                   xlabel="Promotion Gap")

# 3f. Job Role
role_rates = df.groupby("JobRole")["AttritionBinary"].mean().sort_values(ascending=True) * 100
bars = axes[1,2].barh(role_rates.index, role_rates.values,
                      color=[CLR_YES if v >= role_rates.mean() else CLR_NO
                             for v in role_rates.values],
                      edgecolor="white", height=0.6)
axes[1,2].axvline(role_rates.mean(), color=ACCENT, linestyle="--", linewidth=1.2)
for bar, val in zip(bars, role_rates.values):
    axes[1,2].text(val + 0.3, bar.get_y() + bar.get_height()/2,
                   f"{val:.1f}%", va="center", fontsize=9, fontweight="bold")
axes[1,2].set_title("Attrition by Job Role")
axes[1,2].set_xlabel("Attrition Rate (%)")

plt.tight_layout()
save(fig, "02_key_drivers.png")


# ──────────────────────────────────────────────────────────────────────────────
# SECTION 4 — NUMERIC FEATURE DEEP DIVE (Fig 3)
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("  SECTION 4 — NUMERIC FEATURE DEEP DIVE")
print("="*65)

numeric_cols = ["Age", "MonthlyIncome", "YearsAtCompany",
                "TotalWorkingYears", "DistanceFromHome", "NumCompaniesWorked"]

fig, axes = plt.subplots(2, 3, figsize=(20, 11), facecolor=CLR_BG)
fig.suptitle("Numeric Feature Distribution — Attrition vs Retained",
             fontsize=16, fontweight="bold", color=ACCENT)

for ax, col in zip(axes.flatten(), numeric_cols):
    for val, grp in df.groupby("Attrition"):
        ax.hist(grp[col], bins=25, alpha=0.65, label=val,
                color=palette[val], edgecolor="white", density=True)
    # Median lines
    for val, grp in df.groupby("Attrition"):
        ax.axvline(grp[col].median(), color=palette[val],
                   linestyle="--", linewidth=1.5)
    ax.set_title(col.replace("_", " "))
    ax.set_xlabel(col); ax.set_ylabel("Density")
    ax.legend(frameon=False, fontsize=9, title="Attrition")

plt.tight_layout()
save(fig, "03_numeric_distributions.png")


# ──────────────────────────────────────────────────────────────────────────────
# SECTION 5 — CORRELATION HEATMAP (Fig 4)
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("  SECTION 5 — CORRELATION HEATMAP")
print("="*65)

corr_cols = [
    "AttritionBinary", "Age", "MonthlyIncome", "JobSatisfaction",
    "WorkLifeBalance", "YearsAtCompany", "YearsSinceLastPromotion",
    "DistanceFromHome", "TotalWorkingYears", "NumCompaniesWorked",
    "EnvironmentSatisfaction", "JobInvolvement"
]
corr_matrix = df[corr_cols].corr()

fig, ax = plt.subplots(figsize=(14, 10), facecolor=CLR_BG)
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
cmap = sns.diverging_palette(230, 20, as_cmap=True)
sns.heatmap(corr_matrix, mask=mask, cmap=cmap, vmax=0.5, vmin=-0.5,
            center=0, annot=True, fmt=".2f", square=True,
            linewidths=0.5, ax=ax, cbar_kws={"shrink": 0.7},
            annot_kws={"size": 9})
ax.set_title("Correlation Heatmap — Attrition & Key Numeric Features",
             fontsize=14, fontweight="bold", color=ACCENT, pad=15)
plt.tight_layout()
save(fig, "04_correlation_heatmap.png")


# ──────────────────────────────────────────────────────────────────────────────
# SECTION 6 — HIGH-RISK SEGMENT ANALYSIS (Fig 5)
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("  SECTION 6 — HIGH-RISK SEGMENT IDENTIFICATION")
print("="*65)

fig, axes = plt.subplots(1, 3, figsize=(20, 7), facecolor=CLR_BG)
fig.suptitle("High-Risk Employee Segments — Combined Factor Analysis",
             fontsize=16, fontweight="bold", color=ACCENT)

# 6a. Low job satisfaction + overtime  →  attrition rate
seg1 = df.groupby(["JobSatLabel", "OverTime"])["AttritionBinary"].mean().unstack() * 100
seg1 = seg1.reindex(["Low", "Medium", "High", "Very High"])
seg1.plot(kind="bar", ax=axes[0], color=[CLR_NO, CLR_YES], edgecolor="white",
          width=0.7)
axes[0].set_title("Job Satisfaction × Overtime\nAttrition Rate (%)")
axes[0].set_xlabel("Job Satisfaction Level")
axes[0].set_ylabel("Attrition Rate (%)")
axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=0)
axes[0].legend(title="Overtime", frameon=False)

# 6b. Income bucket × overtime
df["IncomeBucket"] = pd.cut(df["MonthlyIncome"],
                             bins=[0, 3000, 6000, 10000, 20001],
                             labels=["<$3K","$3-6K","$6-10K",">$10K"])
seg2 = df.groupby(["IncomeBucket", "OverTime"])["AttritionBinary"].mean().unstack() * 100
seg2.plot(kind="bar", ax=axes[1], color=[CLR_NO, CLR_YES], edgecolor="white", width=0.7)
axes[1].set_title("Monthly Income Bracket × Overtime\nAttrition Rate (%)")
axes[1].set_xlabel("Income Range")
axes[1].set_ylabel("Attrition Rate (%)")
axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=0)
axes[1].legend(title="Overtime", frameon=False)

# 6c. Promo gap × job satisfaction
seg3 = df.groupby(["PromoBin", "JobSatLabel"])["AttritionBinary"].mean().unstack() * 100
seg3 = seg3.reindex(labels)
seg3[["Low", "Medium"]].plot(kind="bar", ax=axes[2],
                              color=[CLR_YES, "#E08C3E"], edgecolor="white", width=0.7)
axes[2].set_title("Promotion Gap × Low Satisfaction\nAttrition Rate (%)")
axes[2].set_xlabel("Years Since Last Promotion")
axes[2].set_ylabel("Attrition Rate (%)")
axes[2].set_xticklabels(axes[2].get_xticklabels(), rotation=15, ha="right")
axes[2].legend(title="Job Satisfaction", frameon=False)

plt.tight_layout()
save(fig, "05_high_risk_segments.png")


# ──────────────────────────────────────────────────────────────────────────────
# SECTION 7 — STAKEHOLDER INSIGHTS REPORT
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("  SECTION 7 — INSIGHTS SUMMARY")
print("="*65)

# Compute key stats for insights
ot_attr     = df[df["OverTime"]=="Yes"]["AttritionBinary"].mean()
non_ot_attr = df[df["OverTime"]=="No"]["AttritionBinary"].mean()
low_sat_attr = df[df["JobSatisfaction"]==1]["AttritionBinary"].mean()
high_sat_attr= df[df["JobSatisfaction"]==4]["AttritionBinary"].mean()
long_promo   = df[df["YearsSinceLastPromotion"]>=3]["AttritionBinary"].mean()
short_promo  = df[df["YearsSinceLastPromotion"]<=1]["AttritionBinary"].mean()
low_sal_attr = df[df["MonthlyIncome"]<3000]["AttritionBinary"].mean()
high_sal_attr= df[df["MonthlyIncome"]>10000]["AttritionBinary"].mean()

# Compound risk segment
high_risk = df[
    (df["JobSatisfaction"] <= 2) &
    (df["OverTime"] == "Yes") &
    (df["YearsSinceLastPromotion"] >= 3)
]
low_risk = df[
    (df["JobSatisfaction"] >= 3) &
    (df["OverTime"] == "No") &
    (df["YearsSinceLastPromotion"] <= 2)
]

print(f"""
┌──────────────────────────────────────────────────────────────┐
│              STAKEHOLDER INSIGHTS REPORT                     │
│          HR Employee Attrition Analysis — Summary            │
└──────────────────────────────────────────────────────────────┘

DATASET
  • Records     : {len(df):,} employees
  • Columns     : {len(df.columns)} features
  • Attrition   : {df['AttritionBinary'].mean():.1%} ({df['AttritionBinary'].sum():,} employees left)

──────────────────────────────────────────────────────────────
FINDING 1 — Overtime Is the Single Strongest Attrition Signal
  • Overtime workers attrition rate : {ot_attr:.1%}
  • Non-overtime workers            : {non_ot_attr:.1%}
  → Employees working overtime are {ot_attr/non_ot_attr:.1f}x MORE likely to leave

FINDING 2 — Low Job Satisfaction Triples Attrition Risk
  • Low satisfaction (1/4) attrition : {low_sat_attr:.1%}
  • High satisfaction (4/4) attrition: {high_sat_attr:.1%}
  → Low-satisfaction employees leave at {low_sat_attr/max(high_sat_attr,0.01):.1f}x the rate of satisfied ones

FINDING 3 — Stalled Careers Push Employees Out
  • 3+ years without promotion  : {long_promo:.1%} attrition
  • Promoted within last year   : {short_promo:.1%} attrition
  → Promotion gap ≥3 yrs raises attrition by {(long_promo-short_promo)*100:.1f} percentage points

FINDING 4 — Low Income Is a Compounding Risk Factor
  • Monthly income < $3,000    : {low_sal_attr:.1%} attrition
  • Monthly income > $10,000   : {high_sal_attr:.1%} attrition
  → Low earners are {low_sal_attr/max(high_sal_attr,0.01):.1f}x more likely to leave

──────────────────────────────────────────────────────────────
COMPOUND HIGH-RISK SEGMENT
  Criteria: Low satisfaction (1–2) + Overtime + Promo gap ≥3 yrs
  • Size        : {len(high_risk):,} employees ({len(high_risk)/len(df):.1%} of workforce)
  • Attrition   : {high_risk['AttritionBinary'].mean():.1%}

  LOW-RISK SEGMENT
  Criteria: High satisfaction (3–4) + No overtime + Promo gap ≤2 yrs
  • Size        : {len(low_risk):,} employees ({len(low_risk)/len(df):.1%} of workforce)
  • Attrition   : {low_risk['AttritionBinary'].mean():.1%}

  → High-risk segment leaves at {high_risk['AttritionBinary'].mean()/max(low_risk['AttritionBinary'].mean(),0.01):.1f}x the rate of the low-risk segment

──────────────────────────────────────────────────────────────
BUSINESS RECOMMENDATIONS
  1. Flag and review overtime policy for bottom 20% earners
  2. Implement promotion review cycles every 18–24 months
  3. Add pulse surveys to track job satisfaction quarterly
  4. Priority retention budget toward high-risk segment
     ({len(high_risk):,} employees — immediate intervention candidates)

──────────────────────────────────────────────────────────────
OUTPUTS SAVED
  outputs/01_overview_dashboard.png
  outputs/02_key_drivers.png
  outputs/03_numeric_distributions.png
  outputs/04_correlation_heatmap.png
  outputs/05_high_risk_segments.png
""")

print("  ✓  Analysis complete. All charts saved to /outputs/")
