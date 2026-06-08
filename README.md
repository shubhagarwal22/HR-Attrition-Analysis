# 📊 HR Employee Attrition Analysis
**IBM HR Analytics Dataset — 1,470 Employee Records**

> Identifying the key drivers of employee attrition and high-risk segments to help HR teams reduce churn through data-backed retention strategies.

---

## 🎯 Business Problem

Employee attrition costs organizations an estimated **50–200% of an employee's annual salary** per replacement (recruitment, onboarding, lost productivity). This project analyzes a real-world HR dataset to answer:

1. **Who is leaving, and why?**
2. **Which employee segments carry the highest attrition risk?**
3. **What actionable interventions can HR take?**

---

## 🛠 Tools & Technologies

| Category | Tools |
|---|---|
| Language | Python 3.x |
| Data Wrangling | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Environment | PyCharm / VS Code / Jupyter |
| Dataset | IBM HR Analytics (Kaggle) — 1,470 rows, 35 features |

---

## 📁 Project Structure

```
hr_attrition_project/
│
├── WA_Fn-UseC_-HR-Employee-Attrition.csv   ← Dataset
├── hr_attrition_analysis.py                ← Main analysis script
├── README.md                               ← This file
│
└── outputs/
    ├── 01_overview_dashboard.png           ← Executive KPI overview
    ├── 02_key_drivers.png                  ← Categorical driver analysis
    ├── 03_numeric_distributions.png        ← Numeric feature distributions
    ├── 04_correlation_heatmap.png          ← Feature correlation matrix
    └── 05_high_risk_segments.png           ← Compound risk segment analysis
```

---

## 🔍 Analysis Workflow

### Step 1 — Data Loading & Cleaning
- Loaded 1,470-row dataset with 35 features
- Dropped zero-variance columns (`EmployeeCount`, `Over18`, `StandardHours`)
- Verified: **0 missing values**, **0 duplicate rows**
- Encoded `Attrition` as binary (Yes=1, No=0) for numeric analysis
- Overall attrition rate: **24.1%** (354 employees left)

### Step 2 — Exploratory Data Analysis (EDA)
Analyzed attrition across:
- **Demographics**: Age, Gender, Marital Status, Education
- **Work factors**: Overtime, Business Travel, Job Role, Department
- **Satisfaction metrics**: Job Satisfaction, Work-Life Balance, Environment Satisfaction
- **Career factors**: Years at company, Years since last promotion, Income level

### Step 3 — Segment Identification
Identified compound risk segments by combining multiple attrition signals to quantify the highest-risk employee groups.

---

## 📈 Key Findings

### Finding 1 — Overtime Is the Strongest Single Signal
| Group | Attrition Rate |
|---|---|
| Works Overtime | 32.0% |
| No Overtime | 21.2% |

→ **Overtime workers are 1.5× more likely to leave**

---

### Finding 2 — Low Job Satisfaction Nearly Doubles Risk
| Satisfaction Level | Attrition Rate |
|---|---|
| Low (1/4) | 29.7% |
| High (4/4) | 17.6% |

→ **Low-satisfaction employees leave at 1.7× the rate of satisfied ones**

---

### Finding 3 — Stalled Careers Drive Exits
| Promotion Gap | Attrition Rate |
|---|---|
| Promoted within 1 year | 13.6% |
| No promotion in 3+ years | 26.1% |

→ **Promotion gap ≥3 years adds 12.5 percentage points to attrition risk**

---

### Finding 4 — Compound High-Risk Segment
Employees matching **all three criteria**: Low satisfaction (1–2) + Working overtime + No promotion in 3+ years

| Segment | Size | Attrition Rate |
|---|---|---|
| High-Risk (all 3 factors) | 155 employees (10.5%) | **43.9%** |
| Low-Risk (opposite profile) | 97 employees (6.6%) | 12.4% |

→ **High-risk segment attrition is 3.5× higher than low-risk segment**

---

## 💡 Business Recommendations

| Priority | Recommendation | Target Group |
|---|---|---|
| 🔴 High | Review overtime policy & compensate fairly | Bottom 20% earners on OT |
| 🔴 High | Implement promotion review cycles every 18–24 months | Employees with 3+ yr gap |
| 🟡 Medium | Deploy quarterly pulse surveys on job satisfaction | All departments |
| 🟡 Medium | Allocate retention budget toward 155 high-risk employees | Identified segment |
| 🟢 Low | Benchmark compensation bands vs. market for low earners | Monthly income < $3K |

---

## 📊 Visualizations

| Chart | What It Shows |
|---|---|
| `01_overview_dashboard.png` | KPI cards, attrition split, dept rates, income/age distributions |
| `02_key_drivers.png` | Attrition rate by satisfaction, overtime, travel, WLB, promo gap, job role |
| `03_numeric_distributions.png` | Side-by-side histograms for 6 numeric features |
| `04_correlation_heatmap.png` | Correlation of all key features with attrition |
| `05_high_risk_segments.png` | Compound segment analysis across 3 risk factor combinations |

---

## ▶️ How to Run

```bash
# 1. Clone or download this folder
# 2. Install dependencies
pip install pandas numpy matplotlib seaborn

# 3. Run the analysis
python hr_attrition_analysis.py

# All charts will be saved to the /outputs folder
```

---

## 📚 Dataset

**IBM HR Analytics Employee Attrition & Performance**
- Source: [Kaggle](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)
- Records: 1,470 employees
- Features: 35 columns (demographics, satisfaction, compensation, career history)
- Target: `Attrition` (Yes / No)

---

## 👤 Author

**Shubh Agarwal**
Data Analyst | B.Tech CS (Data Science), AKTU 2024
[LinkedIn](https://www.linkedin.com/in/shubh-agarwal-834761221)

---

*This project was built as part of a data analytics portfolio to demonstrate end-to-end EDA skills: data cleaning, exploratory analysis, visualization, and business insight generation.*
