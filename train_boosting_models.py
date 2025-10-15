"""
COMPREHENSIVE BOOSTING MODEL TRAINING PIPELINE - 12 VARIATIONS
- Trains 12 different boosting models/configurations
- Saves models and results
"""

import pandas as pd
import numpy as np
import os
import time
import json
import joblib
import sys
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# Boosting Libraries
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

# ==================== 1. LOAD AND SPLIT DATASET ====================
print("="*100)
print("LOADING DATASET")
print("="*100)

df = pd.read_csv('preprocessing/final_dataset.csv')
X = df.drop('cardio', axis=1)
y = df['cardio']

# Split: 60% train, 20% validation, 20% test
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.25, random_state=42, stratify=y_train_val
)

print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

# Save splits (redundant if already done, but ensures consistency for this run)
os.makedirs('data_splits', exist_ok=True)
X_train.to_csv('data_splits/X_train.csv', index=False)
X_val.to_csv('data_splits/X_val.csv', index=False)
X_test.to_csv('data_splits/X_test.csv', index=False)
y_train.to_csv('data_splits/y_train.csv', index=False)
y_val.to_csv('data_splits/y_val.csv', index=False)
y_test.to_csv('data_splits/y_test.csv', index=False)

# Scale data (Boosting trees don't strictly need it, but some implementations might benefit or it's neutral)
# We will use unscaled for most tree-based boosting, but let's keep it available if needed.
# Actually, for tree-based boosting, unscaled is preferred to preserve feature meaning.

# ==================== 2. DEFINE MODELS ====================
# We need 12 distinct boosting techniques/configurations

models = {
    # 1. AdaBoost (Standard)
    'AdaBoost': AdaBoostClassifier(n_estimators=100, random_state=42),
    
    # 2. Gradient Boosting (sklearn - Deviance/Log Loss)
    'Gradient Boosting (sklearn)': GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42),
    
    # 3. Histogram Gradient Boosting (sklearn - LightGBM inspired)
    'HistGradientBoosting': HistGradientBoostingClassifier(max_iter=100, random_state=42),
    
    # 4. XGBoost (gbtree - Standard)
    'XGBoost (gbtree)': XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, booster='gbtree', random_state=42, n_jobs=-1),
    
    # 5. XGBoost (dart - Dropouts meet Multiple Additive Regression Trees)
    'XGBoost (dart)': XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, booster='dart', random_state=42, n_jobs=-1),
    
    # 6. XGBoost (gblinear - Linear boosting)
    'XGBoost (gblinear)': XGBClassifier(n_estimators=100, learning_rate=0.1, booster='gblinear', random_state=42, n_jobs=-1),
    
    # 7. LightGBM (gbdt - Standard GBDT)
    'LightGBM (gbdt)': LGBMClassifier(n_estimators=100, boosting_type='gbdt', random_state=42, n_jobs=-1, verbose=-1),
    
    # 8. LightGBM (dart)
    'LightGBM (dart)': LGBMClassifier(n_estimators=100, boosting_type='dart', random_state=42, n_jobs=-1, verbose=-1),
    
    # 9. LightGBM (goss - Gradient-based One-Side Sampling)
    'LightGBM (goss)': LGBMClassifier(n_estimators=100, boosting_type='goss', random_state=42, n_jobs=-1, verbose=-1),
    
    # 10. CatBoost (Plain)
    'CatBoost (Plain)': CatBoostClassifier(iterations=100, learning_rate=0.1, depth=6, boosting_type='Plain', verbose=0, random_state=42, allow_writing_files=False),
    
    # 11. CatBoost (Ordered - Better for small datasets, but good to compare)
    'CatBoost (Ordered)': CatBoostClassifier(iterations=100, learning_rate=0.1, depth=6, boosting_type='Ordered', verbose=0, random_state=42, allow_writing_files=False),
    
    # 12. Stochastic Gradient Boosting (sklearn - Subsample < 1.0)
    'Stochastic Gradient Boosting': GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=5, subsample=0.8, random_state=42)
}

# ==================== 3. TRAINING LOOP ====================
print("\n" + "="*100)
print("STARTING TRAINING LOOP")
print("="*100)

results = []
os.makedirs('checkpoints/boosting', exist_ok=True)

for idx, (model_name, model) in enumerate(models.items(), 1):
    print(f"\nModel {idx}/12: {model_name}")
    print("-" * 50)
    
    start_time = time.time()
    try:
        # Train
        model.fit(X_train, y_train)
        train_time = time.time() - start_time
        print(f"✓ Trained in {train_time:.2f}s")
        
        # Save
        safe_name = model_name.replace(" ", "_").replace("(", "").replace(")", "")
        model_path = f'checkpoints/boosting/{safe_name}.joblib'
        joblib.dump(model, model_path)
        print(f"✓ Saved to {model_path}")
        
        # Evaluate
        y_pred = model.predict(X_test)
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test)[:, 1]
        else:
            y_proba = model.decision_function(X_test) # For gblinear maybe?
            
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)
        
        print(f"📊 Accuracy: {acc:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")
        
        results.append({
            'Model': model_name,
            'Train Time (s)': train_time,
            'Test Accuracy': acc,
            'Test F1': f1,
            'Test ROC-AUC': auc,
            'model_path': model_path
        })
        
    except Exception as e:
        print(f"❌ Error training {model_name}: {e}")

# ==================== 4. SAVE RESULTS ====================
results_df = pd.DataFrame(results)
results_df.to_csv('boosting_results.csv', index=False)
print("\n" + "="*100)
print("TRAINING COMPLETE")
print("Results saved to boosting_results.csv")
print("="*100)
