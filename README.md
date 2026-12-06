# Optimizing Emergency Department Bed Allocation and Patient Flow Using Machine Learning

[![Conference](https://img.shields.io/badge/Target%20Venue-ICMHI%202027-blue.svg)](#)
[![Author](https://img.shields.io/badge/Author-I--Shun%20Chiu-green.svg)](#)
[![Affiliation](https://img.shields.io/badge/Affiliation-MKC%20AI%20%26%20Healthcare%20Applications-orange.svg)](#)

## 📌 Project Overview | 研究簡介
Emergency department (ED) overcrowding and prolonged inpatient boarding times are critical operational bottlenecks in modern healthcare systems. This repository provides the complete machine learning pipeline, discrete-event simulation (DES), sensitivity analysis, and visualization suite for our study bridging **Health Services Administration** and **Medical Informatics**.

本研究針對急診室壅塞與住院床位調度問題，建構一套基於機器學習與離散事件模擬（Discrete-Event Simulation, DES）的雙目標預測與調度架構。結合五級臨床檢傷分級（TTAS 邏輯）、生理生命徵象與即時急診營運指標，預測病患住院需求與急診滯留時間（Boarding Time），並驗證提前床位預排機制對整體急診等候時間與尖峰壅塞的改善效益。

- **Author:** I-Shun Chiu (邱奕舜)
- **Affiliation:** Department of Artificial Intelligence and Healthcare Applications, MacKay Junior College of Medicine, Nursing, and Management (馬偕醫護管理專科學校 人工智慧暨醫療應用科)
- **Contact:** wwwtyi1234@gmail.com

---

## 📊 Experimental Results (Chronological Hold-out Test Set, $n = 1,800$) | 實驗結果

| Model Architecture | Accuracy | Precision | Recall | F1-Score | AUC-ROC | Boarding Time MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic / Ridge Regression | 0.869 | 0.817 | 0.658 | 0.729 | 0.915 | 0.97 hrs |
| Random Forest Ensemble | 0.878 | 0.860 | 0.649 | 0.740 | 0.931 | 0.85 hrs |
| Neural Network (MLP) | 0.874 | 0.803 | 0.703 | 0.750 | 0.929 | 0.89 hrs |
| **XGBoost (Proposed)** | **0.874** | **0.829** | **0.666** | **0.739** | **0.934** | **0.85 hrs** |

### 1. Model Discrimination & F1 Comparison (`Figure 1`)
![Model Performance Comparison](figure1_performance.png)

### 2. ROC Curves & Feature Gain Importance (`Figure 2`)
![ROC Curves and Feature Importance](figure2_roc_importance.png)

---

## 🏥 Discrete-Event Simulation & Surge Sensitivity Analysis | 離散事件模擬與敏感度分析

Embedding the XGBoost admission predictor into a 45-bed ED / 350-bed inpatient ward discrete-event simulation ($	au = 0.60$) reduced overall mean ED waiting and boarding times by **15.2%** (from 3.94 hrs to 3.34 hrs), with peak afternoon congestion (14:00–22:00) attenuated by up to **18.4%**.

| Occupancy Regime | Alert Threshold ($\tau$) | Wait Time Reduction | False-Positive Bed Hold | Bed Turnover Gain |
| :--- | :---: | :---: | :---: | :---: |
| Normal Capacity (75%) | $\tau = 0.50$ (Sensitive) | -14.1% | 8.9% | +9.4% |
| Normal Capacity (75%) | $\tau = 0.60$ (Balanced) | -13.5% | 4.2% | +10.8% |
| High Congestion (90%) | $\tau = 0.60$ (Balanced) | -15.2% | 4.8% | +12.6% |
| **Severe Surge (105%)** | **$\tau = 0.60$ (Balanced)** | **-16.8%** | **5.3%** | **+14.1%** |
| Severe Surge (105%) | $\tau = 0.75$ (Conservative) | -11.4% | 1.9% | +9.8% |

### 3. Diurnal 24-Hour ED Waiting Time Trajectory (`Figure 3`)
![Diurnal Simulation Trajectory](figure3_simulation_trajectory.png)

---

## 🚀 Quick Start | 快速執行

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Complete ML Modeling, DES Simulation & Figure Generation Pipeline
```bash
python ed_bed_allocation_ml.py
```

---

## 📁 Repository Structure | 檔案結構
```text
ED-Bed-Allocation-ML/
├── README.md                        # Bilingual project documentation, tables & figures
├── ed_bed_allocation_ml.py          # Complete ML training, DES simulation & figure script
├── requirements.txt                 # Python package dependencies
├── figure1_performance.png          # Model AUC-ROC & F1-Score benchmark comparison
├── figure2_roc_importance.png       # Multi-model ROC curves & XGBoost feature importance
└── figure3_simulation_trajectory.png # 24-hour diurnal ED waiting time simulation trajectory
```

## 📜 Ethics & Data Governance
The benchmark dataset ($N = 12,000$) is parameterized according to the publicly accessible, de-identified **MIMIC-IV-ED** schema on PhysioNet and five-level Taiwan Triage and Acuity Scale (TTAS) distributions. No identifiable patient records were accessed.
