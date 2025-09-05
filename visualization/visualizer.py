"""
可视化模块
负责生成各种图表和可视化结果
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List
from sklearn.metrics import roc_curve, confusion_matrix
from ..config.settings import Config
from ..utils.common import save_plot

class Visualizer:
    """可视化器"""
    
    def __init__(self):
        pass
    
    def plot_model_comparison(self, model_results: Dict, dataset_name: str):
        """模型性能比较可视化"""
        
        # 1. Model performance comparison
        plt.figure(figsize=(12, 8))
        metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'auc']
        model_names = list(model_results.keys())
        
        metric_data = {}
        for metric in metrics:
            metric_data[metric] = [model_results[model][metric] for model in model_names]
        
        df_metrics = pd.DataFrame(metric_data, index=model_names)
        df_metrics.plot(kind='bar')
        plt.title(f'{dataset_name} - Model Performance Comparison')
        plt.ylabel('Score')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.xticks(rotation=45)
        plt.tight_layout()
        save_plot('model_performance_comparison.png', dataset_name)
        plt.close()
        
        # 2. ROC Curve
        plt.figure(figsize=(10, 8))
        for name, result in model_results.items():
            fpr, tpr, _ = roc_curve(result['y_test'], result['y_prob'])
            plt.plot(fpr, tpr, label=f"{name} (AUC = {result['auc']:.3f})")
        
        plt.plot([0, 1], [0, 1], 'k--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'{dataset_name} - ROC Curve')
        plt.legend()
        plt.tight_layout()
        save_plot('roc_curve.png', dataset_name)
        plt.close()
        
    def plot_confusion_matrix(self, y_true, y_pred, dataset_name: str):
        """Plot confusion matrix"""
        plt.figure(figsize=(8, 6))
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'{dataset_name} - Confusion Matrix')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.tight_layout()
        save_plot('confusion_matrix.png', dataset_name)
        plt.close() 