# 📚 CVD-ML-Classifier-Benchmark: Complete Project Documentation

> **Author**: Chidwipak Kuppani  
> **Course**: Introduction to Data Analytics (IDA) - Academic Project  
> **Date**: October 2025  
> **Institution**: College Remote Server Environment

---

## 📢 Why This Project is Being Pushed Now

This project was developed in **October 2025** on a **remote college server** (SSH-based system) provided by my institution for academic and research work. At that time, I did not push it to GitHub since:

1. All work was done directly on the institutional server
2. The project was primarily for academic evaluation
3. I had no immediate need for external hosting

Now, as I am actively applying for **internships and professional opportunities**, I am pushing all my significant projects to GitHub to showcase my technical skills and practical experience.

---

## 🎯 1. Project Idea & Motivation

### 1.1 Problem Statement
Cardiovascular diseases (CVDs) are the **leading cause of death globally**, responsible for approximately **17.9 million deaths annually** (WHO). Early detection and risk assessment are crucial for prevention and treatment.

### 1.2 Objective
This project aims to:
- Compare **25 different machine learning models** for CVD prediction
- Identify the **best-performing algorithms** for clinical decision support
- Analyze **trade-offs between accuracy and computational efficiency**
- Provide a comprehensive benchmarking study for healthcare ML applications

### 1.3 Why This Matters
- **Healthcare AI** is a rapidly growing field
- **Model selection** is critical for real-world deployment
- **Boosting algorithms** have shown promise but lack comprehensive comparisons
- **This study** provides actionable insights for practitioners

---

## 🔄 2. Phase-wise Implementation Details

### Phase 1: Project Setup & Data Acquisition (Week 1)
**Duration**: 3 days

#### Tasks Completed:
1. **Environment Setup**
   - Created Python virtual environment
   - Installed core dependencies (pandas, numpy, sklearn)
   - Configured Jupyter notebook for exploration

2. **Data Acquisition**
   - Downloaded Cardiovascular Disease dataset from Kaggle
   - Dataset contains **70,000 patient records** with 12 features
   - Original source: [Kaggle CVD Dataset](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset)

3. **Initial Data Exploration**
   - Examined data types and distributions
   - Identified missing values and outliers
   - Documented feature descriptions

#### Files Created:
- `requirements.txt` - Dependency specifications
- `cardio_train.csv` - Original dataset

---

### Phase 2: Data Preprocessing (Week 1-2)
**Duration**: 4 days

#### Tasks Completed:

1. **Data Cleaning**
   ```python
   # Removed unrealistic values
   - Blood pressure < 0 or > 400 mmHg removed
   - Height < 100cm or > 250cm removed
   - Weight < 30kg or > 300kg removed
   - Age converted from days to years
   ```

2. **Feature Engineering**
   ```python
   # New features created
   - BMI = weight / (height/100)^2
   - BP_Category = systolic/diastolic classification
   - Age_Group = binned age categories
   - Lifestyle_Risk = composite smoking/alcohol score
   ```

3. **Data Transformation**
   - StandardScaler applied for distance-based models
   - Feature values normalized to [0,1] range where needed
   - Categorical encoding verified

4. **Train/Validation/Test Split**
   ```python
   # Stratified splitting to maintain class balance
   - Training: 60% (42,000 samples)
   - Validation: 20% (14,000 samples)  
   - Test: 20% (14,000 samples)
   ```

#### Files Created:
- `preprocessing/cardio_cleaned.csv` - Cleaned dataset
- `preprocessing/final_dataset.csv` - Feature-engineered dataset
- `data_splits/X_train.csv`, `y_train.csv`
- `data_splits/X_val.csv`, `y_val.csv`
- `data_splits/X_test.csv`, `y_test.csv`

---

### Phase 3: Baseline Model Training (Week 2-3)
**Duration**: 5 days

#### Tasks Completed:

1. **Model Selection (13 Baseline Models)**

   | Category | Models | Rationale |
   |:---------|:-------|:----------|
   | **Linear** | Logistic Regression, Ridge, SGD, Passive Aggressive | Interpretable baselines |
   | **Distance-based** | KNN, SVM (RBF) | Non-linear boundaries |
   | **Probabilistic** | Naive Bayes, LDA, QDA | Probability estimates |
   | **Tree-based** | Decision Tree, Random Forest | Feature importance |
   | **Neural Network** | MLP (3-layer) | Deep learning baseline |
   | **Ensemble** | Gradient Boosting | Boosting baseline |

2. **Training Pipeline Implementation**
   ```python
   # Key features of train_all_baseline_models.py:
   - Batched prediction for memory efficiency
   - Progress tracking with checkpoints
   - Cross-validation (5-fold) for robustness
   - Model serialization with joblib
   - Comprehensive metric logging
   ```

3. **Evaluation Metrics**
   - Accuracy, Precision, Recall, F1-Score
   - ROC-AUC with probability calibration
   - Confusion matrices for error analysis
   - Training time measurements

#### Files Created:
- `train_all_baseline_models.py` - Training script
- `all_models_results.csv` - Results summary
- `checkpoints/models/*.joblib` - Saved models
- `checkpoints/baseline_progress.json` - Progress tracker

---

### Phase 4: Boosting Algorithm Comparison (Week 3-4)
**Duration**: 5 days

#### Tasks Completed:

1. **Boosting Variants Selection (12 Models)**

   | Library | Variants | Description |
   |:--------|:---------|:------------|
   | **sklearn** | AdaBoost | Adaptive boosting with weak learners |
   | | GradientBoosting | Traditional gradient descent boosting |
   | | HistGradientBoosting | Histogram-based (LightGBM-inspired) |
   | | Stochastic GB | Subsampling for regularization |
   | **XGBoost** | gbtree | Standard tree-based XGBoost |
   | | dart | Dropout regularization for trees |
   | | gblinear | Linear booster (comparison) |
   | **LightGBM** | gbdt | Leaf-wise tree growth |
   | | dart | Dropout for LightGBM |
   | | goss | Gradient-based one-side sampling |
   | **CatBoost** | Plain | Standard CatBoost |
   | | Ordered | Ordered boosting for small data |

2. **Training Implementation**
   ```python
   # Key features of train_boosting_models.py:
   - Consistent hyperparameters across libraries
   - n_estimators=100 for fair comparison
   - learning_rate=0.1 (standard)
   - Random state=42 for reproducibility
   ```

3. **Key Findings**
   - **CatBoost (Plain)** achieved best accuracy: 73.45%
   - **HistGradientBoosting** fastest while competitive: 0.52s
   - **XGBoost (gblinear)** failed: 52.10% (data is non-linear)
   - **Training time** varies 80x between fastest and slowest

#### Files Created:
- `train_boosting_models.py` - Boosting training script
- `boosting_results.csv` - Results summary
- `checkpoints/boosting/*.joblib` - Saved boosting models

---

### Phase 5: Visualization Generation (Week 4)
**Duration**: 3 days

#### Tasks Completed:

1. **Baseline Model Plots**
   ```python
   # generate_advanced_plots.py creates:
   - ROC curves for all 12 baseline models
   - Bar charts: Accuracy, F1, Precision, Recall, ROC-AUC
   - Confusion matrices (3x4 grid)
   ```

2. **Boosting Model Plots**
   ```python
   # generate_boosting_plots.py creates:
   - ROC curves for 12 boosting variants
   - Performance comparison bar charts
   - Training time comparison
   ```

3. **Visual Design Choices**
   - Seaborn `viridis` and `mako` color palettes
   - High DPI (300) for publication quality
   - Consistent font weights and sizes
   - Dark grid style for readability

#### Files Created:
- `generate_advanced_plots.py` - Baseline visualization
- `generate_boosting_plots.py` - Boosting visualization
- `plots/*.png` - All generated visualizations

---

### Phase 6: Analysis & Documentation (Week 4)
**Duration**: 2 days

#### Tasks Completed:

1. **Results Analysis**
   - Compared all 25 models systematically
   - Identified speed vs. accuracy trade-offs
   - Analyzed failure cases (QDA, XGBoost gblinear)
   - Generated actionable recommendations

2. **Documentation**
   - Comprehensive README.md
   - This PROJECT_DOCUMENTATION.md
   - Code comments and docstrings

---

## 💻 3. Tech Stack & Justification

### 3.1 Core Technologies

| Technology | Version | Purpose | Why Chosen |
|:-----------|:--------|:--------|:-----------|
| **Python** | 3.8+ | Primary language | Industry standard for ML |
| **pandas** | ≥1.5.0 | Data manipulation | Fast, intuitive DataFrames |
| **numpy** | ≥1.23.0 | Numerical computing | Foundation for ML operations |
| **scikit-learn** | ≥1.3.0 | ML algorithms | Comprehensive, well-documented |

### 3.2 Boosting Libraries

| Library | Version | Key Advantage |
|:--------|:--------|:--------------|
| **XGBoost** | ≥2.0.0 | Speed, regularization options |
| **LightGBM** | ≥4.0.0 | Histogram-based, memory efficient |
| **CatBoost** | ≥1.2.0 | Handles categorical features natively |

### 3.3 Visualization

| Library | Version | Purpose |
|:--------|:--------|:--------|
| **matplotlib** | ≥3.7.0 | Base plotting library |
| **seaborn** | ≥0.12.0 | Statistical visualizations |

### 3.4 Model Persistence

| Library | Purpose |
|:--------|:--------|
| **joblib** | Efficient model serialization |

---

## 📊 4. Data Preprocessing Pipeline

### 4.1 Original Dataset Features

| Feature | Type | Description |
|:--------|:-----|:------------|
| `age` | Numeric | Age in days (converted to years) |
| `gender` | Binary | 1=Female, 2=Male |
| `height` | Numeric | Height in cm |
| `weight` | Numeric | Weight in kg |
| `ap_hi` | Numeric | Systolic blood pressure |
| `ap_lo` | Numeric | Diastolic blood pressure |
| `cholesterol` | Ordinal | 1=Normal, 2=Above Normal, 3=Well Above |
| `gluc` | Ordinal | 1=Normal, 2=Above Normal, 3=Well Above |
| `smoke` | Binary | 0=No, 1=Yes |
| `alco` | Binary | 0=No, 1=Yes |
| `active` | Binary | 0=No, 1=Yes |
| `cardio` | Binary | **TARGET**: 0=No CVD, 1=CVD |

### 4.2 Data Cleaning Steps

```python
# Step 1: Remove physiologically impossible values
df = df[(df['ap_hi'] > 0) & (df['ap_hi'] < 400)]
df = df[(df['ap_lo'] > 0) & (df['ap_lo'] < 300)]
df = df[df['ap_hi'] > df['ap_lo']]  # Systolic must exceed diastolic

# Step 2: Age conversion
df['age'] = df['age'] / 365.25  # Days to years

# Step 3: Remove height/weight outliers
df = df[(df['height'] >= 100) & (df['height'] <= 250)]
df = df[(df['weight'] >= 30) & (df['weight'] <= 300)]
```

### 4.3 Feature Engineering

```python
# BMI Calculation
df['bmi'] = df['weight'] / (df['height']/100)**2

# Blood Pressure Categories
conditions = [
    (df['ap_hi'] < 120) & (df['ap_lo'] < 80),      # Normal
    (df['ap_hi'] < 130) & (df['ap_lo'] < 80),      # Elevated
    (df['ap_hi'] < 140) | (df['ap_lo'] < 90),      # High Stage 1
]
df['bp_category'] = np.select(conditions, [0, 1, 2], default=3)

# Age Groups
df['age_group'] = pd.cut(df['age'], bins=[0, 40, 50, 60, 100], labels=[0, 1, 2, 3])
```

---

## 🏆 5. Results & Key Findings

### 5.1 Overall Performance Summary

| Metric | Best Model | Score |
|:-------|:-----------|:------|
| **Accuracy** | CatBoost (Plain) | 73.45% |
| **F1-Score** | CatBoost (Plain) | 0.720 |
| **ROC-AUC** | CatBoost (Plain) | 0.800 |
| **Training Speed** | XGBoost (gblinear)* | 0.38s |

*Note: XGBoost (gblinear) is not recommended due to poor accuracy*

### 5.2 Key Insights

1. **Boosting algorithms dominate** the top performance rankings
2. **CatBoost (Plain)** offers the best balance of accuracy and speed
3. **HistGradientBoosting** is ideal for real-time applications (0.52s, 73.09%)
4. **Linear models** (Logistic Regression, LDA) provide good interpretability with competitive accuracy (~73%)
5. **QDA failed** significantly (58.55%) - assumptions violated by data distribution
6. **XGBoost (gblinear) failed** (52.10%) - confirms non-linear data relationships

### 5.3 Practical Recommendations

| Use Case | Recommended Model | Reason |
|:---------|:------------------|:-------|
| **Maximum Accuracy** | CatBoost (Plain) | Highest overall performance |
| **Real-time Scoring** | HistGradientBoosting | Fastest with competitive accuracy |
| **Interpretability** | Logistic Regression | Coefficients are explainable |
| **Production Deployment** | LightGBM (gbdt) | Good balance, well-supported |
| **Low Resource Systems** | Random Forest | No external dependencies |

---

## 📖 6. References & Resources

### 6.1 Dataset
- **Cardiovascular Disease Dataset**: [Kaggle Link](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset)
- **Original Source**: Collected from medical examinations in Russia

### 6.2 Research Papers
1. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. KDD.
2. Ke, G., et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*. NeurIPS.
3. Prokhorenkova, L., et al. (2018). *CatBoost: Unbiased Boosting with Categorical Features*. NeurIPS.
4. Freund, Y., & Schapire, R. E. (1997). *A Decision-Theoretic Generalization of On-Line Learning*. JCSS.

### 6.3 Documentation
- [scikit-learn Documentation](https://scikit-learn.org/stable/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [LightGBM Documentation](https://lightgbm.readthedocs.io/)
- [CatBoost Documentation](https://catboost.ai/docs/)

### 6.4 Course Materials
- Introduction to Data Analytics (IDA) course materials
- Lecture notes on ensemble methods and boosting
- Lab exercises on model evaluation techniques

---

## 🎓 7. Learning Outcomes

Through this project, I gained hands-on experience with:

1. **Data Science Pipeline**: End-to-end ML workflow from data acquisition to visualization
2. **Model Comparison**: Systematic benchmarking of diverse algorithms
3. **Boosting Algorithms**: Deep understanding of XGBoost, LightGBM, and CatBoost
4. **Healthcare ML**: Domain-specific considerations for clinical applications
5. **Python Ecosystem**: Proficiency with pandas, sklearn, and visualization libraries
6. **Reproducibility**: Proper experiment tracking with checkpoints and random seeds
7. **Documentation**: Technical writing for code and results

---

## 📬 Contact

**Chidwipak Kuppani**
- GitHub: [@ChidwipakKuppani](https://github.com/ChidwipakKuppani)
- Project: CVD-ML-Classifier-Benchmark

---

*This documentation was created as part of the project preparation for GitHub publication. Last updated: January 2026*
