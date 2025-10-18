import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix
import joblib
import os

# Set style for premium look
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_context("talk")

def load_data():
    print("Loading data...")
    X_test = pd.read_csv('data_splits/X_test.csv')
    y_test = pd.read_csv('data_splits/y_test.csv').values.ravel()
    
    # Load results summary
    results = pd.read_csv('boosting_results.csv')
    return X_test, y_test, results

def plot_roc_curves(X_test, y_test, results):
    print("Generating ROC Curves...")
    plt.figure(figsize=(14, 12))
    
    # Sort by AUC for legend order
    results = results.sort_values('Test ROC-AUC', ascending=False)
    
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
            
            plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {roc_auc:.4f})')
        except Exception as e:
            print(f"Could not plot ROC for {model_name}: {e}")

    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=14, fontweight='bold')
    plt.ylabel('True Positive Rate', fontsize=14, fontweight='bold')
    plt.title('ROC Curves - 12 Boosting Techniques', fontsize=18, fontweight='bold', pad=20)
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('plots/boosting_roc_curves.png', dpi=300)
    plt.close()

def plot_model_comparison(results):
    print("Generating Model Comparison Bar Charts...")
    metrics = ['Test Accuracy', 'Test F1', 'Test ROC-AUC']
    
    for metric in metrics:
        plt.figure(figsize=(16, 10))
        sorted_results = results.sort_values(by=metric, ascending=True)
        
        # Create gradient bars
        bars = plt.barh(sorted_results['Model'], sorted_results[metric], color=sns.color_palette("viridis", len(results)))
        
        plt.xlabel(metric, fontsize=14, fontweight='bold')
        plt.title(f'Boosting Comparison: {metric}', fontsize=18, fontweight='bold', pad=20)
        
        # Dynamic X-axis limit to show differences better
        min_val = sorted_results[metric].min()
        max_val = sorted_results[metric].max()
        margin = (max_val - min_val) * 0.1
        plt.xlim(max(0, min_val - margin * 2), max_val + margin)
        
        # Add value labels
        for bar in bars:
            width = bar.get_width()
            plt.text(width, bar.get_y() + bar.get_height()/2, 
                     f' {width:.4f}', 
                     ha='left', va='center', fontsize=10, fontweight='bold')
            
        plt.tight_layout()
        plt.savefig(f'plots/boosting_comparison_{metric.lower().replace(" ", "_")}.png', dpi=300)
        plt.close()

def plot_training_time(results):
    print("Generating Training Time Comparison...")
    plt.figure(figsize=(16, 10))
    sorted_results = results.sort_values(by='Train Time (s)', ascending=True)
    
    bars = plt.barh(sorted_results['Model'], sorted_results['Train Time (s)'], color=sns.color_palette("rocket", len(results)))
    
    plt.xlabel('Training Time (seconds)', fontsize=14, fontweight='bold')
    plt.title('Training Speed Comparison (Lower is Better)', fontsize=18, fontweight='bold', pad=20)
    
    for bar in bars:
        width = bar.get_width()
        plt.text(width, bar.get_y() + bar.get_height()/2, 
                 f' {width:.2f}s', 
                 ha='left', va='center', fontsize=10, fontweight='bold')
        
    plt.tight_layout()
    plt.savefig('plots/boosting_training_time.png', dpi=300)
    plt.close()

def main():
    os.makedirs('plots', exist_ok=True)
    
    if not os.path.exists('boosting_results.csv'):
        print("Results file not found. Please ensure training is complete.")
        return

    X_test, y_test, results = load_data()
    
    plot_roc_curves(X_test, y_test, results)
    plot_model_comparison(results)
    plot_training_time(results)
    
    print("\n✓ Boosting visualizations generated in plots/ directory")

if __name__ == "__main__":
    main()
