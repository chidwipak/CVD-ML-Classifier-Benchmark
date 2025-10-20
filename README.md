# 🫀 CVD-ML-Classifier-Benchmark: Cardiovascular Disease Prediction using Machine Learning

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-017EBA?style=for-the-badge)
![LightGBM](https://img.shields.io/badge/LightGBM-4.0+-9ACD32?style=for-the-badge)
![CatBoost](https://img.shields.io/badge/CatBoost-1.2+-FFCC00?style=for-the-badge)

**A comprehensive comparison of 25 machine learning models for cardiovascular disease prediction**

[📊 Results](#-results) • [🚀 Quick Start](#-quick-start) • [📈 Visualizations](#-visualizations) • [🔬 Methodology](#-methodology)

</div>

---

## 📢 Important Note

> **Disclaimer**: This project was originally developed in **October 2025** as part of my **Introduction to Data Analytics (IDA)** academic coursework. The work was done on a remote college server (SSH-based system) provided by my institution. As these were academic/research-oriented projects, I stored them on the remote server without pushing to GitHub at that time.
>
> Now, as I am actively applying for internships and professional opportunities, I am pushing all my significant projects to GitHub to showcase my work and skills. This explains the delay between project completion and the GitHub push date.
>
> — **Chidwipak Kuppani**

---

## 👤 Author

**Chidwipak Kuppani**
- 🎓 Academic Project: Introduction to Data Analytics (IDA)
- 📅 Project Completed: October 2025
- 🔗 GitHub: [@ChidwipakKuppani](https://github.com/ChidwipakKuppani)

---

## 📋 Overview

This project presents a **systematic comparison study** of machine learning classifiers for predicting cardiovascular disease (CVD). I evaluate **13 baseline models** against **12 boosting algorithm variants** to identify the most effective approaches for CVD risk assessment.

### 🎯 Key Highlights

- **70,000 patient records** from the Kaggle Cardiovascular Disease dataset
- **25 unique model configurations** tested
- **Best accuracy: 73.45%** (CatBoost Plain)
- **Best ROC-AUC: 0.800** (CatBoost Plain)
- Comprehensive preprocessing pipeline with feature engineering

---

## 📊 Results

### 🏆 Top Performing Models

| Rank | Model | Test Accuracy | Test F1 | ROC-AUC |
|:----:|:------|:-------------:|:-------:|:-------:|
| 🥇 | **CatBoost (Plain)** | **73.45%** | **0.720** | **0.800** |
| 🥈 | LightGBM (dart) | 73.34% | 0.718 | 0.799 |
| 🥉 | LightGBM (gbdt) | 73.24% | 0.718 | 0.797 |
| 4 | Random Forest | 73.27% | 0.715 | 0.797 |
| 5 | Gradient Boosting | 73.21% | 0.716 | 0.798 |

### 📈 Baseline Models Performance

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|:------|:--------:|:---------:|:------:|:--------:|:-------:|
| Gradient Boosting | 73.21% | 75.23% | 68.38% | 0.716 | 0.798 |
| Random Forest | 73.27% | 75.57% | 67.93% | 0.715 | 0.797 |
| MLP (3-layer) | 73.13% | 76.35% | 66.21% | 0.709 | 0.798 |
| LDA | 73.01% | 76.31% | 65.91% | 0.707 | 0.796 |
| Logistic Regression | 73.03% | 75.76% | 66.89% | 0.710 | 0.796 |
| SVM (RBF) | 73.03% | 77.01% | 64.85% | 0.704 | 0.782 |
| Decision Tree | 71.99% | 73.62% | 67.62% | 0.705 | 0.777 |
| Naive Bayes | 71.60% | 76.64% | 61.29% | 0.681 | 0.783 |
| Ridge Classifier | 72.92% | 76.24% | 65.75% | 0.706 | 0.795 |
| SGD Classifier | 70.09% | 72.52% | 63.67% | 0.678 | 0.759 |
| Passive Aggressive | 71.90% | 75.12% | 64.62% | 0.695 | 0.784 |
| KNN (k=11) | 68.74% | 68.74% | 67.51% | 0.681 | 0.740 |
| QDA | 58.55% | 77.29% | 22.98% | 0.354 | 0.603 |

### ⚡ Boosting Models Performance

| Model | Train Time | Accuracy | F1-Score | ROC-AUC |
|:------|:----------:|:--------:|:--------:|:-------:|
| **CatBoost (Plain)** | 0.83s | **73.45%** | **0.720** | **0.800** |
| LightGBM (dart) | 0.94s | 73.34% | 0.718 | 0.799 |
| LightGBM (gbdt) | 0.92s | 73.24% | 0.718 | 0.797 |
| Gradient Boosting (sklearn) | 41.04s | 73.21% | 0.716 | 0.798 |
| HistGradientBoosting | 0.52s | 73.09% | 0.714 | 0.799 |
| Stochastic GB | 34.19s | 73.09% | 0.715 | 0.798 |
| XGBoost (gbtree) | 0.70s | 73.05% | 0.715 | 0.798 |
| XGBoost (dart) | 5.71s | 73.05% | 0.715 | 0.798 |
| CatBoost (Ordered) | 1.86s | 73.05% | 0.716 | 0.798 |
| LightGBM (goss) | 0.55s | 72.71% | 0.712 | 0.791 |
| AdaBoost | 9.81s | 72.48% | 0.705 | 0.794 |
| XGBoost (gblinear) | 0.38s | 52.10% | 0.070 | 0.516 |

---

## 📈 Visualizations

### Model Comparison - Test Accuracy
![Accuracy Comparison](plots/comparison_test_accuracy.png)

### Model Comparison - ROC-AUC Scores
![ROC-AUC Comparison](plots/comparison_test_roc-auc.png)

### Boosting Models - Performance Comparison
![Boosting Comparison](plots/boosting_comparison_test_accuracy.png)

### ROC Curves - All Models
![ROC Curves](plots/roc_curves_all_models.png)

### Boosting ROC Curves
![Boosting ROC](plots/boosting_roc_curves.png)

### Training Time Comparison
![Training Time](plots/boosting_training_time.png)

### Confusion Matrices
![Confusion Matrices](plots/confusion_matrices_all.png)

---

## 🚀 Quick Start

### Prerequisites

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

### Installation

```bash
# Clone the repository
git clone https://github.com/ChidwipakKuppani/CVD-ML-Classifier-Benchmark.git
cd CVD-ML-Classifier-Benchmark

# Install dependencies
pip install -r requirements.txt
```

### Usage

#### Train Baseline Models
```bash
python train_all_baseline_models.py
```

#### Train Boosting Models
```bash
python train_boosting_models.py
```

#### Generate Visualizations
```bash
python generate_advanced_plots.py
python generate_boosting_plots.py
```

---

## 📁 Project Structure

```
CVD-ML-Classifier-Benchmark/
├── 📄 README.md
├── 📄 PROJECT_DOCUMENTATION.md    # Detailed end-to-end implementation guide
├── 📄 requirements.txt
├── 📊 cardio_train.csv              # Original dataset
├── 📊 all_models_results.csv        # Baseline results
├── 📊 boosting_results.csv          # Boosting results
│
├── 🔧 train_all_baseline_models.py  # Train 13 baseline models
├── 🔧 train_boosting_models.py      # Train 12 boosting variants
├── 📈 generate_advanced_plots.py    # Generate baseline plots
├── 📈 generate_boosting_plots.py    # Generate boosting plots
│
├── 📁 preprocessing/
│   ├── cardio_cleaned.csv           # Cleaned dataset
│   └── final_dataset.csv            # Final preprocessed dataset
│
├── 📁 data_splits/
│   ├── X_train.csv, y_train.csv     # Training set (60%)
│   ├── X_val.csv, y_val.csv         # Validation set (20%)
│   └── X_test.csv, y_test.csv       # Test set (20%)
│
├── 📁 checkpoints/
│   ├── models/                      # Saved baseline models (.joblib)
│   └── boosting/                    # Saved boosting models (.joblib)
│
└── 📁 plots/                        # Generated visualizations
```

---

## 🔬 Methodology

### Dataset
- **Source**: [Kaggle Cardiovascular Disease Dataset](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset)
- **Samples**: 70,000 patient records
- **Features**: 11 clinical features (age, height, weight, blood pressure, cholesterol, glucose, smoking, alcohol, physical activity)
- **Target**: Binary classification (cardiovascular disease presence)

### Preprocessing Pipeline
1. **Data Cleaning**: Removed unrealistic values (e.g., negative blood pressure)
2. **Feature Engineering**: BMI calculation, blood pressure categories, age grouping
3. **Scaling**: StandardScaler for distance-based models
4. **Train/Val/Test Split**: 60%/20%/20% with stratification

### Models Evaluated

#### Baseline Models (13)
| Category | Models |
|:---------|:-------|
| **Linear** | Logistic Regression, Ridge Classifier, SGD, Passive Aggressive |
| **Tree-based** | Decision Tree, Random Forest |
| **Distance-based** | KNN (k=11), SVM (RBF) |
| **Probabilistic** | Naive Bayes, LDA, QDA |
| **Neural Network** | MLP (3-layer) |
| **Ensemble** | Gradient Boosting |

#### Boosting Variants (12)
| Library | Variants |
|:--------|:---------|
| **sklearn** | AdaBoost, GradientBoosting, HistGradientBoosting, Stochastic GB |
| **XGBoost** | gbtree, dart, gblinear |
| **LightGBM** | gbdt, dart, goss |
| **CatBoost** | Plain, Ordered |

### Evaluation Metrics
- **Accuracy**: Overall correct predictions
- **Precision**: True positive rate among positive predictions
- **Recall**: True positive rate among actual positives
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under the ROC curve

---

## 🔑 Key Findings

### 1. Boosting Dominates
Gradient boosting methods consistently outperform traditional classifiers, with **CatBoost (Plain)** achieving the best overall performance.

### 2. Speed vs. Accuracy Trade-off
| Model | Train Time | Accuracy |
|:------|:----------:|:--------:|
| HistGradientBoosting | 0.52s | 73.09% |
| CatBoost (Plain) | 0.83s | 73.45% |
| Gradient Boosting | 41.04s | 73.21% |

**HistGradientBoosting** offers the best speed-accuracy balance for real-time applications.

### 3. Linear Boosting Fails
**XGBoost (gblinear)** performed poorly (52.10%), indicating the data has significant non-linear relationships.

### 4. Model Recommendations
| Use Case | Recommended Model |
|:---------|:------------------|
| **Best Accuracy** | CatBoost (Plain) |
| **Fast Training** | HistGradientBoosting |
| **Interpretability** | Logistic Regression, LDA |
| **Production** | LightGBM (gbdt) |

---

## 📦 Requirements

```txt
pandas>=1.5.0
numpy>=1.23.0
scikit-learn>=1.3.0
xgboost>=2.0.0
lightgbm>=4.0.0
catboost>=1.2.0
matplotlib>=3.7.0
seaborn>=0.12.0
joblib>=1.3.0
```

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- Dataset: [Cardiovascular Disease Dataset](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset) on Kaggle
- Inspired by clinical research on CVD risk prediction
- Part of my academic curriculum at my institution

---

<div align="center">

**⭐ Star this repo if you find it useful!**

Made with ❤️ by **Chidwipak Kuppani** | IDA Academic Project | October 2025

</div>
