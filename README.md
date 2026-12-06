# Optimizing Emergency Department Bed Allocation and Patient Flow Using Machine Learning

[![Conference](https://img.shields.io/badge/Target%20Venue-ICMHI%202027-blue.svg)](#)
[![Author](https://img.shields.io/badge/Author-I--Shun%20Chiu-green.svg)](#)
[![Affiliation](https://img.shields.io/badge/Affiliation-MKC%20AI%20%26%20Healthcare%20Applications-orange.svg)](#)

## 📌 Project Overview | 研究簡介
Emergency department (ED) overcrowding and prolonged inpatient boarding times are critical bottlenecks in hospital operations. This repository provides the complete machine learning pipeline and evaluation scripts for our study bridging **Health Services Administration** and **Medical Informatics**.

本研究針對急診室壅塞與住院床位調度問題，建構一套基於機器學習的預測架構，結合臨床檢傷分級（TTAS 五級檢傷邏輯）與即時急診營運指標，預測病患住院需求與急診滯留時間（Boarding Time），以協助醫院管理者提前進行床位預排與資源優化。

- **Author:** I-Shun Chiu (邱奕舜)
- **Affiliation:** Department of Artificial Intelligence and Healthcare Applications, MacKay Junior College of Medicine, Nursing, and Management (馬偕醫護管理專科學校 人工智慧暨醫療應用科)
- **Contact:** wwwtyi1234@gmail.com

---

## 📊 Experimental Results (Hold-out Test Set, $n = 1,800$) | 實驗結果

| Model | Accuracy | Precision | Recall | F1-Score | AUC-ROC | Boarding Time MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.869 | 0.817 | 0.658 | 0.729 | 0.915 | 0.97 hrs |
| Random Forest | 0.878 | 0.860 | 0.649 | 0.740 | 0.931 | 0.85 hrs |
| Neural Network (MLP) | 0.874 | 0.803 | 0.703 | 0.750 | 0.929 | 0.89 hrs |
| **XGBoost (Proposed)** | **0.874** | **0.829** | **0.666** | **0.739** | **0.934** | **0.85 hrs** |

![Model Performance Comparison](figure1_performance.png)

---

## 🚀 Quick Start | 快速執行

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Modeling & Evaluation Pipeline
```bash
python ed_bed_allocation_ml.py
```

---

## 📁 Repository Structure | 檔案結構
```text
ED-Bed-Allocation-ML/
├── README.md                    # Project documentation & benchmark summary
├── ed_bed_allocation_ml.py      # End-to-end cohort simulation, ML training & evaluation script
├── requirements.txt             # Python package dependencies
└── figure1_performance.png      # Generated model comparison chart (AUC-ROC & F1-Score)
```

## 📜 Ethics & Data Governance
The benchmark dataset ($N = 12,000$) is parameterized according to the publicly accessible, de-identified **MIMIC-IV-ED** schema on PhysioNet and Taiwan Triage and Acuity Scale (TTAS) distributions. No identifiable patient records were accessed.
