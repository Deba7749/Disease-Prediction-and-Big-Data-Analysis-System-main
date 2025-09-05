"""
多疾病关联分析模块
负责多疾病风险评估和关联分析
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict
from ..utils.common import print_section_header, save_plot, log_analysis_step

class MultiDiseaseAnalyzer:
    """多疾病分析器"""
    
    def __init__(self):
        pass
    
    def analyze_multi_disease_risk(self) -> pd.DataFrame:
        """多疾病关联分析"""
        print_section_header("多疾病关联与综合风险评估")
        
        # 创建示例综合风险评估数据
        risk_factors = {
            'age': [45, 55, 65, 70, 50, 60, 35, 80],
            'hypertension': [1, 1, 0, 1, 0, 1, 0, 1],
            'diabetes': [0, 1, 1, 1, 0, 0, 0, 1],
            'smoking': [1, 0, 1, 0, 1, 1, 0, 0],
            'heart_disease_risk': [0.3, 0.7, 0.5, 0.8, 0.2, 0.6, 0.1, 0.9],
            'stroke_risk': [0.2, 0.6, 0.4, 0.7, 0.1, 0.5, 0.05, 0.8],
            'cirrhosis_risk': [0.1, 0.3, 0.2, 0.4, 0.05, 0.25, 0.02, 0.5]
        }
        
        risk_df = pd.DataFrame(risk_factors)
        
        # 计算联合概率
        risk_df['heart_stroke_risk'] = risk_df['heart_disease_risk'] * risk_df['stroke_risk']
        risk_df['comprehensive_risk'] = (risk_df['heart_disease_risk'] + 
                                       risk_df['stroke_risk'] + 
                                       risk_df['cirrhosis_risk']) / 3
        
        # 可视化多疾病风险
        self._visualize_multi_disease_risk(risk_df)
        
        log_analysis_step("多疾病分析完成", "生成了综合风险评估")
        
        return risk_df
    
    def _visualize_multi_disease_risk(self, risk_df: pd.DataFrame):
        """可视化多疾病风险"""
        
        # 1. Single disease risk distribution
        plt.figure(figsize=(10, 6))
        diseases = ['heart_disease_risk', 'stroke_risk', 'cirrhosis_risk']
        for disease in diseases:
            plt.hist(risk_df[disease], alpha=0.7, label=disease.replace('_', ' ').title())
        plt.xlabel('Risk Probability')
        plt.ylabel('Frequency')
        plt.title('Single Disease Risk Distribution')
        plt.legend()
        plt.tight_layout()
        save_plot('single_disease_risk_distribution.png', 'multi_disease')
        plt.close()
        
        # 2. Comprehensive risk score
        plt.figure(figsize=(10, 6))
        plt.scatter(range(len(risk_df)), risk_df['comprehensive_risk'], 
                   c=risk_df['comprehensive_risk'], cmap='Reds')
        plt.xlabel('Patient ID')
        plt.ylabel('Comprehensive Risk Score')
        plt.title('Patient Comprehensive Risk Score')
        plt.colorbar()
        plt.tight_layout()
        save_plot('comprehensive_risk_score.png', 'multi_disease')
        plt.close()
        
        # 3. Joint disease risks
        plt.figure(figsize=(12, 8))
        joint_risks = ['heart_stroke_risk']
        risk_df[joint_risks].plot(kind='bar')
        plt.title('Heart Disease and Stroke Joint Risk')
        plt.ylabel('Risk Probability')
        plt.xticks(rotation=45)
        plt.tight_layout()
        save_plot('joint_disease_risks.png', 'multi_disease')
        plt.close()
        
        # 4. Risk factors correlation
        plt.figure(figsize=(10, 8))
        import seaborn as sns
        corr = risk_df[diseases + ['age', 'hypertension', 'diabetes', 'smoking']].corr()
        sns.heatmap(corr, annot=True, cmap='coolwarm', center=0)
        plt.title('Risk Factors Correlation')
        plt.tight_layout()
        save_plot('risk_factors_correlation.png', 'multi_disease')
        plt.close()
        
        # 5. High-risk patient identification
        plt.figure(figsize=(8, 8))
        high_risk_threshold = 0.4
        risk_categories = ['Low Risk', 'Medium Risk', 'High Risk']
        risk_levels = pd.cut(risk_df['comprehensive_risk'], 
                           bins=[0, 0.2, 0.4, 1.0], 
                           labels=risk_categories)
        risk_levels.value_counts().plot(kind='pie', autopct='%1.1f%%')
        plt.title('Patient Risk Stratification')
        plt.tight_layout()
        save_plot('patient_risk_stratification.png', 'multi_disease')
        plt.close() 