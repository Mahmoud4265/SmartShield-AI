# 🛡️ SmartShield AI: Industrial Predictive Maintenance System

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Pipeline-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Accelerated-green.svg)](https://xgboost.readthedocs.io/)
[![Dataset](https://img.shields.io/badge/Dataset-AI4I%202020-lightgrey.svg)](https://archive.ics.uci.edu/ml/datasets/AI4I+2020+Predictive+Maintenance+Dataset)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end Machine Learning system designed to predict industrial equipment failure before occurrence. By analyzing telemetry data from mill sensors, **SmartShield AI** enables proactive maintenance, drastically reducing unexpected factory downtime and severe financial losses.

---

## 📌 Executive Summary & Business Impact

Unplanned equipment failure in manufacturing leads to massive financial losses due to idle labor, delayed delivery schedules, and costly machine replacements. 

* **The Challenge:** Machine failures are rare occurrences ($\approx 3.4\%$ of operations), creating an extreme class imbalance problem where standard accuracy metrics become misleading.
* **The Solution:** An end-to-end machine learning pipeline optimized specifically for **Recall** on class `1` (Machine Failures). Catching $88.2\%$ of impending failures saves an estimated **$10,000+** per severe failure while incurring minimal costs (~$200) for false alarms.

---

## 🛠️ Key Technical Features

- **Leakage-Free Preprocessing:** Leveraged Scikit-Learn `Pipeline` and `ColumnTransformer` to prevent data leakage during scaling and encoding.
- **Physics-Informed Feature Engineering:** Created domain-specific mechanical indicators:
  - **Power Factor:** $Power = Torque \times Rotational\_Speed \times \frac{2\pi}{60}$
  - **Thermal Dissipation Delta:** $Temp\_Diff = Process\_Temp - Air\_Temp$
- **Imbalance Handling:** Utilized algorithm-level cost-sensitive learning (`scale_pos_weight` in XGBoost and `class_weight='balanced'` in Random Forest) rather than synthetic resampling to preserve native data distribution.

---

## 🔬 Exploratory Data Analysis & Pipeline Architecture

```text
       ┌────────────────────────┐
       │   Sensor Telemetry     │ (Type, Air/Process Temp, RPM, Torque, Wear)
       └───────────┬────────────┘
                   │
                   ▼
       ┌────────────────────────┐
       │   Feature Engineering  │ (Power, Thermal Delta)
       └───────────┬────────────┘
                   │
                   ▼
       ┌────────────────────────┐
       │   ColumnTransformer    │ (StandardScaler, OneHotEncoder)
       └───────────┬────────────┘
                   │
                   ▼
 ┌───────────────────────────────────┐
 │   Model Evaluation Arena          │
 │  (Decision Tree / RF / XGBoost)   │
 └───────────────────────────────────┘
```
## 🏆 Model Performance & Comparison Arena
Evaluation was performed on an independent test split using threshold-agnostic and recall-focused metrics:
| Model | Precision (Failures) | Recall (Failures) | F1-Score | ROC-AUC Score | Primary Metric Rank |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Decision Tree** | 0.800 | 0.765 | 0.782 | 0.879 | Baseline |
| **Random Forest (Balanced)** | 0.940 | 0.691 | 0.797 | 0.969 | High Precision Leader |
| 🥇 **XGBoost (Weighted)** | 0.451 | 0.882 | 0.597 | 0.951 | **Winning Recall Model** |

Key Trade-off Decision: XGBoost was selected as the operational champion due to its high Recall (88.2%). In industrial maintenance, missing an actual failure (False Negative) carries a significantly higher cost penalty than triggering a routine maintenance check (False Positive).

## 🚀 How to Run locally
1. Clone Repository
```Bash
git clone [https://github.com/Mahmoud4265/SmartShield-AI.git](https://github.com/Mahmoud4265/SmartShield-AI.git)
cd SmartShield-AI/SmartShield_AI
```
2. Set Up Environment & Dependencies
```Bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```
## 👤 Author
Mahmoud Abdelrahman - Data Science & ML Enthusiast

Repository: SmartShield-AI