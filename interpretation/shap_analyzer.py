"""
SHAP可解释性分析模块
负责模型解释和特征重要性分析
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import os
from typing import Dict, Optional, Tuple, List
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from ..config.settings import Config
from ..utils.common import print_section_header, save_plot, log_analysis_step

class SHAPAnalyzer:
    """简化的SHAP分析器 - 专注于稳定性和核心功能"""
    
    def __init__(self):
        self.explainers = {}
        self.shap_values = {}
        
    def analyze_model(self, model, X_train: pd.DataFrame, X_test: pd.DataFrame, 
                     feature_names: list, dataset_name: str, model_name: str = "best_model") -> Tuple[np.ndarray, object]:
        """简化的SHAP可解释性分析"""
        print_section_header(f"{dataset_name} SHAP可解释性分析")
        
        try:
            # 限制测试样本数量以提高稳定性
            n_test_samples = min(100, len(X_test))
            X_test_subset = X_test.iloc[:n_test_samples].copy()
            
            print(f"使用 {n_test_samples} 个测试样本进行SHAP分析")
            print(f"模型类型: {type(model).__name__}")
            
            # 选择适当的SHAP解释器
            if isinstance(model, (RandomForestClassifier, GradientBoostingClassifier)):
                print("使用TreeExplainer...")
                explainer = shap.TreeExplainer(model)
                # 尝试不同的参数组合来计算SHAP值
                try:
                    # 首先尝试禁用加法性检查
                    shap_values_raw = explainer.shap_values(X_test_subset, check_additivity=False)
                except:
                    try:
                        # 如果不支持check_additivity参数，尝试默认设置
                        shap_values_raw = explainer.shap_values(X_test_subset)
                    except:
                        # 最后尝试更小的样本集
                        X_test_smaller = X_test_subset.iloc[:50]
                        shap_values_raw = explainer.shap_values(X_test_smaller)
                        X_test_subset = X_test_smaller
                print("✅ TreeExplainer计算完成")
            elif isinstance(model, LogisticRegression):
                print("使用LinearExplainer...")
                try:
                    # 尝试使用LinearExplainer
                    explainer = shap.LinearExplainer(model, X_train.iloc[:50])
                    shap_values_raw = explainer.shap_values(X_test_subset)
                    print("✅ LinearExplainer计算完成")
                except Exception as e:
                    print(f"LinearExplainer失败: {e}")
                    print("改用KernelExplainer...")
                    # 如果LinearExplainer失败，改用KernelExplainer
                    explainer = shap.KernelExplainer(model.predict_proba, X_train.iloc[:30])
                    shap_values_raw = explainer.shap_values(X_test_subset)
                    print("✅ KernelExplainer计算完成")
            else:
                print("使用KernelExplainer...")
                explainer = shap.KernelExplainer(model.predict_proba, X_train.iloc[:30])  # 进一步限制
                shap_values_raw = explainer.shap_values(X_test_subset)
                print("✅ KernelExplainer计算完成")
            
            # 处理SHAP值维度
            if isinstance(shap_values_raw, list):
                # 如果是列表，取正类的SHAP值
                shap_values = shap_values_raw[1] if len(shap_values_raw) > 1 else shap_values_raw[0]
                print(f"使用列表格式SHAP值，形状: {shap_values.shape}")
            elif hasattr(shap_values_raw, 'shape') and len(shap_values_raw.shape) == 3:
                # 如果是三维数组，取正类的SHAP值
                shap_values = shap_values_raw[:, :, 1]
                print(f"使用三维数组SHAP值，形状: {shap_values.shape}")
            else:
                # 如果是二维数组，直接使用
                shap_values = shap_values_raw
                print(f"使用二维SHAP值，形状: {shap_values.shape}")
            
            # 保存结果
            self.explainers[f"{dataset_name}_{model_name}"] = explainer
            self.shap_values[f"{dataset_name}_{model_name}"] = shap_values
            
            # 创建核心SHAP可视化
            self._create_core_shap_visualizations(shap_values, X_test_subset, feature_names, dataset_name)
            
            log_analysis_step(f"{dataset_name} SHAP分析完成", f"模型: {type(model).__name__}")
            
            return shap_values, explainer
            
        except Exception as e:
            print(f"❌ SHAP分析过程中出现错误: {e}")
            import traceback
            traceback.print_exc()
            # 返回空结果以避免程序崩溃
            return np.array([]), None
    
    def _create_core_shap_visualizations(self, shap_values: np.ndarray, X_test: pd.DataFrame, 
                                        feature_names: list, dataset_name: str):
        """创建核心SHAP可视化图表"""
        print("生成SHAP可视化图表...")
        
        # 确保输出目录存在
        output_dir = f"outputs/{dataset_name}/shap"
        os.makedirs(output_dir, exist_ok=True)
        
        try:
            # 1. SHAP Feature Importance (Bar Plot)
            print("生成特征重要性图...")
            plt.figure(figsize=(10, 8))
            shap.summary_plot(shap_values, X_test, feature_names=feature_names, 
                             plot_type="bar", show=False, max_display=10)
            plt.title(f'{dataset_name} - SHAP Feature Importance', pad=20)
            plt.tight_layout()
            save_plot('shap_feature_importance.png', dataset_name, 'shap')
            plt.close()
            print("✅ 特征重要性图已保存")
            
        except Exception as e:
            print(f"⚠️  特征重要性图生成失败: {e}")
            plt.close()
        
        try:
            # 2. SHAP Summary Plot (Swarm Plot) - 蜂群图
            print("生成SHAP蜂群图...")
            plt.figure(figsize=(12, 8))
            shap.summary_plot(shap_values, X_test, feature_names=feature_names, 
                             show=False, max_display=10)
            plt.title(f'{dataset_name} - SHAP Feature Impact (Swarm Plot)', pad=20)
            plt.tight_layout()
            save_plot('shap_swarm_plot.png', dataset_name, 'shap')
            plt.close()
            print("🐝 蜂群图已保存")
            
        except Exception as e:
            print(f"⚠️  蜂群图生成失败: {e}")
            plt.close()
        
        try:
            # 3. 自定义特征重要性排名图
            print("生成特征重要性排名图...")
            plt.figure(figsize=(12, 8))
            feature_importance = np.abs(shap_values).mean(0)
            importance_df = pd.DataFrame({
                'feature': feature_names[:len(feature_importance)],
                'importance': feature_importance
            }).sort_values('importance', ascending=True).tail(10)
            
            plt.barh(importance_df['feature'], importance_df['importance'])
            plt.xlabel('Mean |SHAP Value|')
            plt.title(f'{dataset_name} - SHAP Feature Importance Ranking', pad=20)
            plt.tight_layout()
            save_plot('shap_importance_ranking.png', dataset_name, 'shap')
            plt.close()
            print("✅ 特征重要性排名图已保存")
            
        except Exception as e:
            print(f"⚠️  特征重要性排名图生成失败: {e}")
            plt.close()
        
        try:
            # 4. SHAP Violin Plot
            print("生成小提琴图...")
            plt.figure(figsize=(12, 8))
            shap.summary_plot(shap_values, X_test, plot_type="violin", 
                             show=False, max_display=8)
            plt.title(f'{dataset_name} - SHAP Feature Distribution (Violin Plot)', pad=20)
            plt.tight_layout()
            save_plot('shap_violin_plot.png', dataset_name, 'shap')
            plt.close()
            print("🎻 小提琴图已保存")
            
        except Exception as e:
            print(f"⚠️  小提琴图生成失败: {e}")
            plt.close()
        
        try:
            # 5. SHAP Dependence Plot for Top Feature
            print("生成依赖图...")
            mean_abs_shap = np.abs(shap_values).mean(0)
            most_important_idx = np.argmax(mean_abs_shap)
            
            plt.figure(figsize=(10, 8))
            shap.dependence_plot(most_important_idx, shap_values, X_test, 
                               feature_names=feature_names, show=False)
            plt.title(f'{dataset_name} - SHAP Dependence Plot: {feature_names[most_important_idx]}', pad=20)
            plt.tight_layout()
            save_plot('shap_dependence_plot.png', dataset_name, 'shap')
            plt.close()
            print("📈 依赖图已保存")
            
        except Exception as e:
            print(f"⚠️  依赖图生成失败: {e}")
            plt.close()
        
        # 生成简单的统计摘要
        self._print_shap_summary(shap_values, feature_names, dataset_name)
        
        print(f"✅ SHAP图表生成完成，保存位置: {output_dir}")
    
    def _print_shap_summary(self, shap_values: np.ndarray, feature_names: list, dataset_name: str):
        """打印SHAP分析摘要"""
        print_section_header(f"{dataset_name} SHAP分析摘要")
        
        # 特征重要性排名
        mean_abs_shap = np.abs(shap_values).mean(0)
        importance_ranking = sorted(
            zip(feature_names[:len(mean_abs_shap)], mean_abs_shap), 
            key=lambda x: x[1], reverse=True
        )
        
        print("🏆 特征重要性排名 (Top 8):")
        for i, (feature, importance) in enumerate(importance_ranking[:8], 1):
            print(f"{i:2d}. {feature:<20} | SHAP值: {importance:.4f}")
        
        # 整体统计
        total_importance = np.sum(mean_abs_shap)
        print(f"\n📊 SHAP分析统计:")
        print(f"   总体重要性: {total_importance:.4f}")
        print(f"   分析样本数: {shap_values.shape[0]}")
        print(f"   特征数量: {shap_values.shape[1]}")
        
        return importance_ranking