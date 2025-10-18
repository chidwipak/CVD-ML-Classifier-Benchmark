import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix
import joblib
import os
import json

# Set style for premium look
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_context("talk")
colors = sns.color_palette("viridis", 12)

def load_data():
    print("Loading data...")
    X_test = pd.read_csv('data_splits/X_test.csv')
    y_test = pd.read_csv('data_splits/y_test.csv').values.ravel()
    
    # Load results summary
    results = pd.read_csv('all_models_results.csv')
    return X_test, y_test, results

def plot_roc_curves(X_test, y_test, results):
    print("Generating ROC Curves...")
    plt.figure(figsize=(12, 10))
    
    for idx, row in results.iterrows():
        model_name = row['Model']
        model_path = row['model_path']
        
        try:
            model = joblib.load(model_path)
            if hasattr(model, "predict_proba"):
                y_score = model.predict_proba(X_test)[:, 1]
            else:
                y_score = model.decision_function(X_test)
                
            fpr, tpr, _ = roc_curve(y_test, y_score)
            roc_auc = auc(fpr, tpr)
            
            plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {roc_auc:.3f})')
        except Exception as e:
            print(f"Could not plot ROC for {model_name}: {e}")

    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=14, fontweight='bold')
    plt.ylabel('True Positive Rate', fontsize=14, fontweight='bold')
    plt.title('ROC Curves - All 12 Baseline Models', fontsize=18, fontweight='bold', pad=20)
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('plots/roc_curves_all_models.png', dpi=300)
    plt.close()

def plot_model_comparison(results):
    print("Generating Model Comparison Bar Charts...")
    metrics = ['Test Accuracy', 'Test F1', 'Test ROC-AUC', 'Test Precision', 'Test Recall']
    
    for metric in metrics:
        plt.figure(figsize=(14, 8))
        sorted_results = results.sort_values(by=metric, ascending=True)
        
        # Create gradient bars
        bars = plt.barh(sorted_results['Model'], sorted_results[metric], color=sns.color_palette("mako", len(results)))
        
        plt.xlabel(metric, fontsize=14, fontweight='bold')
        plt.title(f'Model Comparison: {metric}', fontsize=18, fontweight='bold', pad=20)
        plt.xlim(0, 1.05)
        
        # Add value labels
        for bar in bars:
            width = bar.get_width()
            plt.text(width + 0.01, bar.get_y() + bar.get_height()/2, 
                     f'{width:.4f}', 
                     ha='left', va='center', fontsize=10, fontweight='bold')
            
        plt.tight_layout()
        plt.savefig(f'plots/comparison_{metric.lower().replace(" ", "_")}.png', dpi=300)
        plt.close()

def plot_confusion_matrices(X_test, y_test, results):
    print("Generating Confusion Matrices...")
    n_models = len(results)
    cols = 3
    rows = (n_models + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(20, 6 * rows))
    axes = axes.flatten()
    
    for idx, row in results.iterrows():
        model_name = row['Model']
        model_path = row['model_path']
        ax = axes[idx]
        
        try:
            model = joblib.load(model_path)
            y_pred = model.predict(X_test)
            cm = confusion_matrix(y_test, y_pred)
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False,
                        annot_kws={'size': 14, 'weight': 'bold'})
            
            ax.set_title(f'{model_name}\nAcc: {row["Test Accuracy"]:.3f}', fontsize=16, fontweight='bold')
            ax.set_xlabel('Predicted', fontsize=12)
            ax.set_ylabel('Actual', fontsize=12)
        except Exception as e:
            print(f"Could not plot CM for {model_name}: {e}")
            
    # Hide empty subplots
    for i in range(idx + 1, len(axes)):
        axes[i].axis('off')
        
    plt.tight_layout()
    plt.savefig('plots/confusion_matrices_all.png', dpi=300)
    plt.close()

def main():
    os.makedirs('plots', exist_ok=True)
    
    # Wait for results file if not ready (simple check)
    if not os.path.exists('all_models_results.csv'):
        print("Results file not found. Please ensure training is complete.")
        return

    X_test, y_test, results = load_data()
    
    # Filter out Gradient Boosting if it accidentally got in
    results = results[results['Model'] != 'Gradient Boosting'].reset_index(drop=True)
    
    plot_roc_curves(X_test, y_test, results)
    plot_model_comparison(results)
    plot_confusion_matrices(X_test, y_test, results)
    
    print("\n✓ Advanced visualizations generated in plots/ directory")

if __name__ == "__main__":
    main()
