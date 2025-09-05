"""
特征分析模块
负责影响因素分析和特征统计检验
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from scipy import stats
from scipy.stats import chi2_contingency
from ..config.settings import Config
from ..utils.common import print_section_header, log_analysis_step

class FeatureAnalyzer:
    """特征分析器"""
    
    def __init__(self):
        self.analysis_results = {}
    
    def analyze_features(self, data: pd.DataFrame, target_col: str, dataset_name: str) -> pd.DataFrame:
        """影响因素分析"""
        print_section_header(f"{dataset_name} 影响因素分析")
        
        results = []
        X = data.drop(columns=[target_col])
        y = data[target_col]
        
        for feature in X.columns:
            if data[feature].dtype in ['int64', 'float64']:
                # 数值型变量：t检验或Mann-Whitney U检验
                group1 = data[data[target_col] == 0][feature]
                group2 = data[data[target_col] == 1][feature]
                
                # 正态性检验
                _, p_norm1 = stats.shapiro(group1.sample(min(5000, len(group1))))
                _, p_norm2 = stats.shapiro(group2.sample(min(5000, len(group2))))
                
                if p_norm1 > 0.05 and p_norm2 > 0.05:
                    # 正态分布：t检验
                    stat, p_value = stats.ttest_ind(group1, group2)
                    test_type = 't-test'
                else:
                    # 非正态分布：Mann-Whitney U检验
                    stat, p_value = stats.mannwhitneyu(group1, group2, alternative='two-sided')
                    test_type = 'Mann-Whitney U'
                    
            else:
                # 分类变量：卡方检验
                contingency_table = pd.crosstab(data[feature], data[target_col])
                stat, p_value, _, _ = chi2_contingency(contingency_table)
                test_type = 'Chi-square'
            
            results.append({
                'Feature': feature,
                'Test': test_type,
                'Statistic': stat,
                'P-value': p_value,
                'Significant': 'Yes' if p_value < Config.SIGNIFICANCE_LEVEL else 'No'
            })
        
        results_df = pd.DataFrame(results).sort_values('P-value')
        self.analysis_results[dataset_name] = results_df
        
        print("单因素分析结果:")
        print(results_df.head(10))
        
        log_analysis_step(f"{dataset_name} 特征分析完成", f"分析了{len(results)}个特征")
        
        return results_df 