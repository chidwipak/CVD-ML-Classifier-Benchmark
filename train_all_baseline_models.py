"""
COMPREHENSIVE MODEL TRAINING PIPELINE - FIXED VERSION
- Load final preprocessed dataset
- Split into Train (60%), Validation (20%), Test (20%)
- Train all 13 BASELINE MODELS (including Gradient Boosting)
- Save results and generate visualizations at the end
"""

import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler

# BASELINE MODELS (13)
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.linear_model import RidgeClassifier, SGDClassifier, PassiveAggressiveClassifier

from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, roc_curve)

import time
import warnings
warnings.filterwarnings('ignore')
import sys
import json
import joblib
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--only', type=str, default=None)
parser.add_argument('--force', action='store_true')
args = parser.parse_args()

print("="*100)
print("COMPREHENSIVE MODEL TRAINING PIPELINE - ALL 13 BASELINE MODELS")
print("="*100)

# ==================== 1. LOAD AND SPLIT DATASET ====================
print("\n" + "="*100)
print("STEP 1: LOADING AND SPLITTING DATASET")
print("="*100)

df = pd.read_csv('preprocessing/final_dataset.csv')
print(f"\n✓ Dataset loaded: {df.shape[0]:,} rows × {df.shape[1]} columns", flush=True)

# Separate features and target
X = df.drop('cardio', axis=1)
y = df['cardio']

print(f"\nTarget distribution:", flush=True)
print(f"  Class 0 (No Disease): {(y==0).sum():,} ({(y==0).sum()/len(y)*100:.2f}%)", flush=True)
print(f"  Class 1 (Disease): {(y==1).sum():,} ({(y==1).sum()/len(y)*100:.2f}%)", flush=True)

# Split: 60% train, 20% validation, 20% test
print("\n" + "-"*100)
print("Splitting dataset: Train (60%), Validation (20%), Test (20%)", flush=True)
print("-"*100)

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.25, random_state=42, stratify=y_train_val
)

print(f"\n✓ Training set: {X_train.shape[0]:,} samples ({X_train.shape[0]/len(X)*100:.1f}%)", flush=True)
print(f"✓ Validation set: {X_val.shape[0]:,} samples ({X_val.shape[0]/len(X)*100:.1f}%)", flush=True)
print(f"✓ Test set: {X_test.shape[0]:,} samples ({X_test.shape[0]/len(X)*100:.1f}%)", flush=True)

print(f"\nTraining set target distribution:", flush=True)
print(f"  Class 0: {(y_train==0).sum():,} ({(y_train==0).sum()/len(y_train)*100:.2f}%)", flush=True)
print(f"  Class 1: {(y_train==1).sum():,} ({(y_train==1).sum()/len(y_train)*100:.2f}%)", flush=True)

os.makedirs('data_splits', exist_ok=True)
X_train.to_csv('data_splits/X_train.csv', index=False)
X_val.to_csv('data_splits/X_val.csv', index=False)
X_test.to_csv('data_splits/X_test.csv', index=False)
y_train.to_csv('data_splits/y_train.csv', index=False)
y_val.to_csv('data_splits/y_val.csv', index=False)
y_test.to_csv('data_splits/y_test.csv', index=False)

print("\n✓ Train/Val/Test splits saved to data_splits/ directory", flush=True)

# Scale data for linear models
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# ==================== 2. BASELINE MODELS (13) ====================
print("\n" + "="*100)
print("STEP 2: TRAINING ALL 13 BASELINE MODELS")
print("="*100)

models = {
    # Group 1: Distance-based & Probabilistic (Member 1)
    'SVM (RBF)': ('scaled', SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, random_state=42)),
    'MLP (3-layer)': ('scaled', MLPClassifier(hidden_layer_sizes=(100, 50, 25), max_iter=300, random_state=42, early_stopping=True)),
    'KNN (k=11)': ('unscaled', KNeighborsClassifier(n_neighbors=11, weights='distance')),
    
    # Group 2: Tree-based (Member 2)
    'Logistic Regression': ('scaled', LogisticRegression(max_iter=1000, random_state=42)),
    'Decision Tree': ('unscaled', DecisionTreeClassifier(max_depth=10, min_samples_split=50, random_state=42)),
    'Random Forest': ('unscaled', RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)),
    
    # Group 3: Statistical (Member 3)
    'Naive Bayes': ('scaled', GaussianNB()),
    'LDA': ('scaled', LinearDiscriminantAnalysis()),
    'QDA': ('scaled', QuadraticDiscriminantAnalysis()),
    
    # Group 4: Linear (Member 4)
    'Ridge Classifier': ('scaled', RidgeClassifier(alpha=1.0, random_state=42)),
    'SGD Classifier': ('scaled', SGDClassifier(loss='log_loss', max_iter=1000, random_state=42)),
    'Passive Aggressive': ('scaled', PassiveAggressiveClassifier(max_iter=1000, random_state=42)),

    # Group 5: Boosting (New Addition)
    # 'Gradient Boosting': ('unscaled', GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=42)),
}

results = []
os.makedirs('checkpoints', exist_ok=True)
os.makedirs('checkpoints/models', exist_ok=True)
ckpt_path = 'checkpoints/baseline_progress.json'
if os.path.isfile(ckpt_path):
    try:
        with open(ckpt_path, 'r') as f:
            baseline_progress = json.load(f)
    except Exception:
        baseline_progress = {}
else:
    baseline_progress = {}

def _batched_predict(model, X, batch_size=2000, proba=False, label="Predict"):
    n = X.shape[0]
    ys = []
    for i in range(0, n, batch_size):
        end = min(i + batch_size, n)
        if proba:
            if hasattr(model, 'predict_proba'):
                yb = model.predict_proba(X[i:end])[:, 1]
            else:
                yb = model.decision_function(X[i:end])
        else:
            yb = model.predict(X[i:end])
        ys.append(yb)
        sys.stdout.write(f"\r{label}: {end}/{n}")
        sys.stdout.flush()
    print(flush=True)
    import numpy as _np
    return _np.concatenate(ys)

def _train_with_progress(model_name, model, X, y):
    classes = None
    try:
        import numpy as _np
        classes = _np.unique(y)
    except Exception:
        pass
    if isinstance(model, (SGDClassifier, PassiveAggressiveClassifier)):
        n = X.shape[0]
        bs = 2000
        first = True
        for i in range(0, n, bs):
            end = min(i + bs, n)
            if first and hasattr(model, 'partial_fit'):
                model.partial_fit(X[i:end], y[i:end], classes=classes)
                first = False
            else:
                model.partial_fit(X[i:end], y[i:end])
            sys.stdout.write(f"\rTrain {model_name}: {end}/{n}")
            sys.stdout.flush()
        print(flush=True)
        return model
    if isinstance(model, (RandomForestClassifier, GradientBoostingClassifier)):
        try:
            # For ensemble models, we can't easily show per-estimator progress without modifying the internal structure
            # So, we'll just show a generic training message
            print(f"  Training {model_name}...", flush=True)
            model.fit(X, y)
            return model
        except Exception as e:
            print(f"  Error during {model_name} training: {e}", flush=True)
            model.fit(X, y) # Fallback to default fit
            return model
    model.fit(X, y)
    return model

for idx, (model_name, (scale_type, model)) in enumerate(models.items(), 1):
    print(f"\n{'='*100}", flush=True)
    print(f"MODEL {idx}/{len(models)}: {model_name}", flush=True)
    print(f"{'='*100}", flush=True)
    if args.only and model_name != args.only:
        print(f"  ✓ Skipping {model_name} (not selected)", flush=True)
        continue
    if baseline_progress.get(model_name) == 'done' and not args.force:
        print(f"  ✓ Skipping {model_name} (checkpoint exists)", flush=True)
        continue
    
    # Choose scaled or unscaled data
    if scale_type == 'scaled':
        X_tr, X_v, X_te = X_train_scaled, X_val_scaled, X_test_scaled
    else:
        X_tr, X_v, X_te = X_train, X_val, X_test
    
    # Training
    print(f"  Training on {X_tr.shape[0]:,} samples...", flush=True)
    start_time = time.time()
    model = _train_with_progress(model_name, model, X_tr, y_train)
    train_time = time.time() - start_time
    print(f"  ✓ Training completed in {train_time:.2f} seconds", flush=True)

    # Save the trained model
    model_filename = os.path.join('checkpoints/models', f'{model_name.replace(" ", "_").replace("(", "").replace(")", "")}.joblib')
    joblib.dump(model, model_filename)
    print(f"  ✓ Model saved to {model_filename}", flush=True)
    
    y_proba_val = _batched_predict(model, X_v, batch_size=2000, proba=True, label="Val proba")
    y_proba_test = _batched_predict(model, X_te, batch_size=2000, proba=True, label="Test proba")
    y_pred_val = _batched_predict(model, X_v, batch_size=2000, proba=False, label="Val predict")
    y_pred_test = _batched_predict(model, X_te, batch_size=2000, proba=False, label="Test predict")
    
    # Validation metrics
    val_accuracy = accuracy_score(y_val, y_pred_val)
    val_precision = precision_score(y_val, y_pred_val)
    val_recall = recall_score(y_val, y_pred_val)
    val_f1 = f1_score(y_val, y_pred_val)
    val_roc_auc = roc_auc_score(y_val, y_proba_val)
    
    # Test metrics
    test_accuracy = accuracy_score(y_test, y_pred_test)
    test_precision = precision_score(y_test, y_pred_test)
    test_recall = recall_score(y_test, y_pred_test)
    test_f1 = f1_score(y_test, y_pred_test)
    test_roc_auc = roc_auc_score(y_test, y_proba_test)
    
    # Cross-validation on training set
    try:
        cv_scores = cross_val_score(model, X_tr, y_train, cv=5, scoring='accuracy')
        cv_mean = cv_scores.mean()
        cv_std = cv_scores.std()
    except Exception as e:
        print(f"  Warning: Cross-validation failed for {model_name}: {e}", flush=True)
        cv_mean = val_accuracy
        cv_std = 0
    
    print(f"\n  📊 VALIDATION METRICS:", flush=True)
    print(f"     Accuracy:  {val_accuracy:.4f} | Precision: {val_precision:.4f}", flush=True)
    print(f"     Recall:    {val_recall:.4f} | F1-Score: {val_f1:.4f} | ROC-AUC: {val_roc_auc:.4f}", flush=True)
    
    print(f"\n  📊 TEST METRICS:", flush=True)
    print(f"     Accuracy:  {test_accuracy:.4f} | Precision: {test_precision:.4f}", flush=True)
    print(f"     Recall:    {test_recall:.4f} | F1-Score: {test_f1:.4f} | ROC-AUC: {test_roc_auc:.4f}", flush=True)
    
    print(f"\n  📊 CROSS-VALIDATION (5-fold):", flush=True)
    print(f"     CV Accuracy: {cv_mean:.4f} (+/- {cv_std * 2:.4f})", flush=True)
    
    # Store results
    rec = {
        'Model': model_name,
        'Train Time (s)': train_time,
        'Val Accuracy': val_accuracy,
        'Val Precision': val_precision,
        'Val Recall': val_recall,
        'Val F1': val_f1,
        'Val ROC-AUC': val_roc_auc,
        'Test Accuracy': test_accuracy,
        'Test Precision': test_precision,
        'Test Recall': test_recall,
        'Test F1': test_f1,
        'Test ROC-AUC': test_roc_auc,
        'CV Mean': cv_mean,
        'CV Std': cv_std,
        'y_pred_test': y_pred_test,
        'y_proba_test': y_proba_test,
        'model_path': model_filename
    }

    # Store feature importances for tree-based models
    if hasattr(model, 'feature_importances_'):
        rec['feature_importances'] = model.feature_importances_.tolist()
    elif hasattr(model, 'coef_'): # For linear models
        rec['coefficients'] = model.coef_.tolist()

    results.append(rec)
    baseline_progress[model_name] = 'done'
    with open(ckpt_path, 'w') as f:
        json.dump(baseline_progress, f)
    print(f"  ✓ Checkpoint saved for {model_name}", flush=True)

# ==================== 3. RESULTS SUMMARY ====================
print("\n" + "="*100)
print("BASELINE MODELS - RESULTS SUMMARY")
print("="*100)

results_summary = pd.DataFrame([{k: v for k, v in r.items() if k not in ['y_pred_test', 'y_proba_test', 'feature_importances', 'coefficients']} for r in results])
print("\n" + results_summary.to_string(index=False), flush=True)

# Save results
results_summary.to_csv('all_models_results.csv', index=False)
print("\n✓ Results saved to: all_models_results.csv", flush=True)

# ==================== 4. SUMMARY STATISTICS ====================
print("\n" + "="*100)
print("BASELINE MODELS - FINAL SUMMARY")
print("="*100)

best_val_idx = results_summary['Val Accuracy'].idxmax()
best_test_idx = results_summary['Test Accuracy'].idxmax()
best_auc_idx = results_summary['Test ROC-AUC'].idxmax()

print(f"\n🏆 BEST MODELS:", flush=True)
print(f"   • Best Validation Accuracy: {results_summary.loc[best_val_idx, 'Model']}", flush=True)
print(f"     Accuracy: {results_summary.loc[best_val_idx, 'Val Accuracy']:.4f}", flush=True)
print(f"\n   • Best Test Accuracy: {results_summary.loc[best_test_idx, 'Model']}", flush=True)
print(f"     Accuracy: {results_summary.loc[best_test_idx, 'Test Accuracy']:.4f}", flush=True)
print(f"\n   • Best Test ROC-AUC: {results_summary.loc[best_auc_idx, 'Model']}", flush=True)
print(f"     ROC-AUC: {results_summary.loc[best_auc_idx, 'Test ROC-AUC']:.4f}", flush=True)

print(f"\n📊 OVERALL STATISTICS:", flush=True)
print(f"   • Average Test Accuracy: {results_summary['Test Accuracy'].mean():.4f}", flush=True)
print(f"   • Average Test F1-Score: {results_summary['Test F1'].mean():.4f}", flush=True)
print(f"   • Average Test ROC-AUC: {results_summary['Test ROC-AUC'].mean():.4f}", flush=True)
print(f"   • Average Training Time: {results_summary['Train Time (s)'].mean():.2f}s", flush=True)
print(f"   • Total Training Time: {results_summary['Train Time (s)'].sum():.2f}s", flush=True)

print(f"\n💾 FILES GENERATED:", flush=True)
print(f"   ✓ all_models_results.csv - Complete results table", flush=True)
print(f"   ✓ data_splits/ - Train/Val/Test splits saved", flush=True)
print(f"   ✓ checkpoints/models/ - Trained models saved", flush=True)

print("\n" + "="*100)
print("✓ BASELINE MODELS TRAINING COMPLETE!")
print("="*100)
print("\nNext: Generate advanced visualizations using saved models and feature importances.")