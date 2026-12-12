# Salifort Motors: Employee Turnover Prediction & HR Retention Strategy

## Executive Summary
High employee turnover is costly in terms of recruiting, onboarding, and lost institutional knowledge. Acting as a data analytics professional for **Salifort Motors**, this project analyzes historical HR data (14,999 records) to identify the primary drivers of employee attrition and build a machine learning model that flags at-risk employees before they leave.

* **Champion Model:** Tuned **Random Forest Classifier** evaluated on a 25% stratified holdout test set (2,998 employees).
* **Test Performance:** **98.6% Accuracy** | **99.1% Precision** | **92.6% Recall** | **95.7% F1-Score** | **98.1% ROC-AUC**.
* **Business Impact:** Out of 498 employees who left in the test set, the model correctly flagged **461** (True Positives) while generating only **4** False Positives.

---

## Business Problem & Methodology (PACE Framework)
1. **Plan:** Defined HR stakeholders, business objectives, and ethical guardrails around sensitive employee data.
2. **Analyze (EDA):** Standardized column names (`snake_case`), verified zero missing values, and removed **3,008 duplicate rows** (leaving **11,991 unique records**: 83.4% stayed, 16.6% left). Retained 824 tenure outliers (>5.5 years) as tree-based models are robust to outliers.
3. **Construct:** Encoded categorical variables (ordinal encoding for `salary`, one-hot encoding for `department`) and trained **Decision Tree**, **Random Forest**, and **XGBoost** classifiers using 4-fold `GridSearchCV` optimized for `ROC-AUC`.
4. **Execute:** Translated feature importance and error analysis into concrete workload, compensation, and career-path recommendations.

---

## Key Insights from EDA
Employee attrition at Salifort Motors is strongly non-linear and clusters into three distinct patterns:

* **Severe Overwork & Burnout:** 100% of employees assigned to **7 projects** left the company. Employees handling 6 projects and working **>240 hours/month** show extreme turnover and near-zero job satisfaction.
* **The 4–5 Year Cliff:** Turnover spikes sharply between **3 and 5 years of tenure**, particularly among high-performing employees with long hours and limited career progression. Very few employees leave after 6+ years.
* **Underutilization / Disengagement:** Employees with only **2 projects** and **130–160 monthly hours** also leave at elevated rates, pointing to disengagement or involuntary termination.
* **Salary vs. Department:** Lower-salary employees leave at noticeably higher rates than high-salary staff, while department and work accidents have minimal predictive impact.

![Monthly Hours vs Satisfaction Level](images/hours_vs_satisfaction.png)
![Confusion Matrix and Feature Importance](images/model_evaluation.png)

---

## Model Evaluation (Holdout Test Set)
Because missing a burnt-out employee (False Negative) is more costly to HR than checking in on a satisfied one (False Positive), **Recall**, **F1-Score**, and **ROC-AUC** were prioritized alongside Precision.

| Metric | Champion Model (Random Forest) |
| :--- | :---: |
| **Accuracy** | **98.63%** |
| **Precision** | **99.14%** |
| **Recall** | **92.57%** |
| **F1-Score** | **95.74%** |
| **ROC-AUC** | **98.07%** |

* **Top 5 Predictive Drivers:** `satisfaction_level`, `number_project`, `tenure`, `average_monthly_hours`, and `last_evaluation`.

---

## Strategic Recommendations ("Now What")
1. **Cap Workload & Monitor Overtime:** Limit employees to **4–5 simultaneous projects** and trigger supportive manager check-ins whenever an employee consistently exceeds **200 hours/month**.
2. **Retain 4-Year High Performers:** Introduce structured career reviews, promotion pathways, or retention bonuses for high-performing staff approaching the **3–4 year tenure mark**.
3. **Reassess Performance Evaluations:** Audit review criteria to ensure high evaluation scores reward efficiency and impact rather than sheer overtime hours.
4. **Upgrade Data Collection:** Partner with HR to distinguish **voluntary resignations** from **involuntary terminations**, and explore adding features like manager tenure or exact compensation in the next iteration.

---

## Ethical Considerations
Employee predictions must be used **strictly for supportive retention initiatives** (workload balancing, career development, and proactive check-ins)—never to penalize, demote, or terminate employees flagged as "at-risk." Because satisfaction scores are typically collected annually, future iterations should also test model performance without `satisfaction_level` to avoid over-reliance on lagging survey data.

---

## Tech Stack & Repository Structure
- **Tools:** Python (`pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `xgboost`, `pickle`), Jupyter Notebook.

```text
├── README.md                              # Executive summary & project overview
├── salifort_motors_analysis.ipynb         # Full EDA, modeling, and evaluation notebook
└── images/
    ├── hours_vs_satisfaction.png          # Key EDA scatterplot
    └── model_evaluation.png               # Confusion matrix & top 10 feature importances
```
