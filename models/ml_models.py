"""
机器学习模型模块
负责模型构建、训练、评估和预测
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from ..config.settings import Config
from ..utils.common import print_section_header, log_analysis_step

class MLModelManager:
    """机器学习模型管理器"""
    
    def __init__(self):
        self.models = {}
        self.results = {}
        self.scalers = {}
    
    def build_models(self, data: pd.DataFrame, target_col: str, dataset_name: str) -> Dict:
        """构建预测模型"""
        print_section_header(f"{dataset_name} 模型构建")
        
        # 准备数据
        X = data.drop(columns=[target_col])
        y = data[target_col]
        
        # 划分训练测试集
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=Config.TEST_SIZE, random_state=Config.RANDOM_STATE, stratify=y
        )
        
        # 特征标准化
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        self.scalers[dataset_name] = scaler
        
        # 训练和评估模型
        model_results = {}
        
        for name, model in Config.MODELS.items():
            print(f"\n训练 {name}...")
            
            # 选择是否使用标准化数据
            if name in Config.SCALE_REQUIRED_MODELS:
                X_train_use = X_train_scaled
                X_test_use = X_test_scaled
            else:
                X_train_use = X_train
                X_test_use = X_test
            
            # 训练模型
            model.fit(X_train_use, y_train)
            
            # 预测
            y_pred = model.predict(X_test_use)
            y_prob = model.predict_proba(X_test_use)[:, 1]
            
            # 评估指标
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            auc = roc_auc_score(y_test, y_prob)
            
            # 交叉验证
            cv_scores = cross_val_score(model, X_train_use, y_train, cv=Config.CV_FOLDS)
            
            model_results[name] = {
                'model': model,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'auc': auc,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'y_test': y_test,
                'y_pred': y_pred,
                'y_prob': y_prob
            }
            
            print(f"准确率: {accuracy:.4f}")
            print(f"AUC: {auc:.4f}")
        
        # 保存最佳模型
        best_model_name = max(model_results, key=lambda x: model_results[x]['auc'])
        self.models[dataset_name] = model_results[best_model_name]
        self.results[dataset_name] = model_results
        
        print(f"\n最佳模型: {best_model_name} (AUC: {model_results[best_model_name]['auc']:.4f})")
        
        log_analysis_step(f"{dataset_name} 模型构建完成", f"最佳模型: {best_model_name}")
        
        return model_results 