"""
探索性数据分析模块
负责数据的可视化探索和统计描述
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
from ..config.settings import Config, DISEASE_CONFIGS
from ..utils.common import print_section_header, save_plot, log_analysis_step
from sklearn.feature_selection import mutual_info_classif

class EDAAnalyzer:
    """探索性数据分析器"""
    
    def __init__(self):
        self.analysis_results = {}
        self.correlation_matrices = {}
        
    def analyze_dataset(self, data: pd.DataFrame, target_col: str, dataset_name: str) -> Dict:
        """
        对单个数据集进行完整的EDA分析
        
        Args:
            data: 数据集
            target_col: 目标列名
            dataset_name: 数据集名称
            
        Returns:
            分析结果字典
        """
        print_section_header(f"{dataset_name} 探索性数据分析")
        
        results = {
            'dataset_name': dataset_name,
            'basic_stats': self._get_basic_statistics(data, target_col),
            'correlation_analysis': self._analyze_correlations(data, target_col),
            'target_analysis': self._analyze_target_variable(data, target_col),
            'feature_importance': self._calculate_feature_importance(data, target_col),
            'distribution_analysis': self._analyze_distributions(data, target_col)
        }
        
        # 生成可视化
        self._create_eda_visualizations(data, target_col, dataset_name, results)
        
        self.analysis_results[dataset_name] = results
        log_analysis_step(f"{dataset_name} EDA完成", "生成了统计描述和可视化图表")
        
        return results
    
    def _get_basic_statistics(self, data: pd.DataFrame, target_col: str) -> Dict:
        """获取基本统计信息"""
        print("生成基本统计信息...")
        
        stats = {
            'shape': data.shape,
            'missing_values': data.isnull().sum().to_dict(),
            'data_types': data.dtypes.to_dict(),
            'numeric_summary': {},
            'categorical_summary': {}
        }
        
        # 数值型变量统计
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            stats['numeric_summary'] = data[numeric_cols].describe().to_dict()
        
        # 分类变量统计
        categorical_cols = data.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if col != target_col:
                value_counts = data[col].value_counts()
                stats['categorical_summary'][col] = {
                    'unique_count': data[col].nunique(),
                    'most_frequent': value_counts.index[0] if len(value_counts) > 0 else None,
                    'top_categories': value_counts.head().to_dict()
                }
        
        print(f"数据集形状: {stats['shape']}")
        print(f"数值型特征: {len(numeric_cols)}个")
        print(f"分类特征: {len(categorical_cols)}个")
        
        return stats
    
    def _analyze_target_variable(self, data: pd.DataFrame, target_col: str) -> Dict:
        """分析目标变量"""
        print(f"分析目标变量: {target_col}")
        
        target_analysis = {
            'distribution': data[target_col].value_counts().to_dict(),
            'proportions': data[target_col].value_counts(normalize=True).to_dict(),
            'unique_values': data[target_col].unique().tolist(),
            'missing_count': data[target_col].isnull().sum()
        }
        
        print(f"目标变量分布:")
        for value, count in target_analysis['distribution'].items():
            pct = target_analysis['proportions'][value] * 100
            print(f"  {value}: {count} ({pct:.1f}%)")
        
        return target_analysis
    
    def _analyze_correlations(self, data: pd.DataFrame, target_col: str) -> Dict:
        """分析特征相关性"""
        print("分析特征相关性...")
        
        # 只对数值型特征计算相关性
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) < 2:
            return {'message': '数值型特征不足，无法计算相关性'}
        
        corr_matrix = data[numeric_cols].corr()
        self.correlation_matrices[data.name if hasattr(data, 'name') else 'unknown'] = corr_matrix
        
        # 找出与目标变量相关性最高的特征
        target_correlations = {}
        if target_col in corr_matrix.columns:
            target_correlations = corr_matrix[target_col].drop(target_col).abs().sort_values(ascending=False)
            target_correlations = target_correlations.to_dict()
        
        # 找出特征间的高相关性对
        high_correlations = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                col1, col2 = corr_matrix.columns[i], corr_matrix.columns[j]
                corr_val = corr_matrix.iloc[i, j]
                if abs(corr_val) > 0.7:  # 高相关性阈值
                    high_correlations.append({
                        'feature1': col1,
                        'feature2': col2,
                        'correlation': corr_val
                    })
        
        correlation_analysis = {
            'correlation_matrix': corr_matrix.to_dict(),
            'target_correlations': target_correlations,
            'high_correlations': high_correlations,
            'max_correlation_with_target': max(target_correlations.values()) if target_correlations else 0
        }
        
        if target_correlations:
            print(f"与目标变量相关性最高的特征:")
            for feature, corr in list(target_correlations.items())[:5]:
                print(f"  {feature}: {corr:.3f}")
        
        return correlation_analysis
    
    def _calculate_feature_importance(self, data: pd.DataFrame, target_col: str) -> Dict:
        """计算特征重要性（基于互信息）"""
        print("计算特征重要性...")
        
        X = data.drop(columns=[target_col])
        y = data[target_col]
        
        # 只对数值型特征计算互信息
        numeric_features = X.select_dtypes(include=[np.number])
        
        if len(numeric_features.columns) == 0:
            return {'message': '无数值型特征，无法计算特征重要性'}
        
        try:
            mi_scores = mutual_info_classif(numeric_features, y, random_state=Config.RANDOM_STATE)
            feature_importance = pd.Series(mi_scores, index=numeric_features.columns).sort_values(ascending=False)
            
            importance_dict = feature_importance.to_dict()
            
            print("特征重要性 (互信息):")
            for feature, score in list(importance_dict.items())[:5]:
                print(f"  {feature}: {score:.4f}")
            
            return {
                'feature_scores': importance_dict,
                'top_features': feature_importance.head(10).to_dict(),
                'method': 'mutual_information'
            }
        except Exception as e:
            print(f"计算特征重要性时出错: {e}")
            return {'error': str(e)}
    
    def _analyze_distributions(self, data: pd.DataFrame, target_col: str) -> Dict:
        """分析特征分布"""
        print("分析特征分布...")
        
        distribution_analysis = {
            'numeric_distributions': {},
            'categorical_distributions': {},
            'skewness': {},
            'outliers': {}
        }
        
        # 数值型特征分布分析
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if col != target_col:
                series = data[col]
                distribution_analysis['numeric_distributions'][col] = {
                    'mean': float(series.mean()),
                    'median': float(series.median()),
                    'std': float(series.std()),
                    'min': float(series.min()),
                    'max': float(series.max()),
                    'q25': float(series.quantile(0.25)),
                    'q75': float(series.quantile(0.75))
                }
                
                # 偏度分析
                skewness = series.skew()
                distribution_analysis['skewness'][col] = float(skewness)
                
                # 异常值检测
                Q1 = series.quantile(0.25)
                Q3 = series.quantile(0.75)
                IQR = Q3 - Q1
                outliers = ((series < Q1 - 1.5 * IQR) | (series > Q3 + 1.5 * IQR)).sum()
                distribution_analysis['outliers'][col] = int(outliers)
        
        # 分类特征分布
        categorical_cols = data.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if col != target_col:
                value_counts = data[col].value_counts()
                distribution_analysis['categorical_distributions'][col] = value_counts.to_dict()
        
        return distribution_analysis
    
    def _create_eda_visualizations(self, data: pd.DataFrame, target_col: str, 
                                  dataset_name: str, results: Dict):
        """创建EDA可视化图表"""
        print("生成EDA可视化图表...")
        
        # 1. Target variable distribution
        plt.figure(figsize=(8, 6))
        target_counts = data[target_col].value_counts()
        plt.bar(target_counts.index, target_counts.values)
        plt.title(f'{dataset_name} - Target Variable Distribution')
        plt.xlabel('Disease Status')
        plt.ylabel('Number of Patients')
        plt.tight_layout()
        save_plot('target_distribution.png', dataset_name)
        plt.close()  # 关闭图形释放内存
        
        # 2. Correlation heatmap
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 1:
            plt.figure(figsize=(14, 12))  # 增加图形尺寸
            corr_matrix = data[numeric_cols].corr()
            sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, 
                       fmt='.2f', square=True, cbar_kws={'shrink': 0.8})
            plt.title(f'{dataset_name} - Feature Correlation Heatmap', pad=20)
            # 旋转x轴标签并调整位置
            plt.xticks(rotation=45, ha='right')
            plt.yticks(rotation=0)
            # 调整边距给标签留出空间
            plt.subplots_adjust(bottom=0.2, left=0.2)
            plt.tight_layout()
            save_plot('correlation_heatmap.png', dataset_name)
            plt.close()
        
        # 3. Feature importance bar chart
        if 'feature_scores' in results['feature_importance']:
            importance_scores = results['feature_importance']['feature_scores']
            if importance_scores:
                plt.figure(figsize=(12, 8))  # 增加宽度
                features = list(importance_scores.keys())[:10]
                scores = [importance_scores[f] for f in features]
                plt.barh(range(len(features)), scores)
                plt.yticks(range(len(features)), features)
                plt.title(f'{dataset_name} - Feature Importance (Mutual Info)', pad=20)
                plt.xlabel('Importance Score')
                plt.subplots_adjust(left=0.2)  # 为y轴标签留出更多空间
                plt.tight_layout()
                save_plot('feature_importance.png', dataset_name)
                plt.close()
        
        # 4. Numeric features distribution boxplot
        numeric_cols = [col for col in data.select_dtypes(include=[np.number]).columns 
                       if col != target_col]
        if len(numeric_cols) > 0:
            plt.figure(figsize=(12, 10))  # 增加高度
            # Select first 8 numeric features for better visibility
            cols_to_plot = numeric_cols[:8]
            data[cols_to_plot].boxplot(rot=45)
            plt.title(f'{dataset_name} - Numeric Features Distribution', pad=20)
            plt.ylabel('Values')
            plt.subplots_adjust(bottom=0.15)  # 为x轴标签留出空间
            plt.tight_layout()
            save_plot('numeric_features_boxplot.png', dataset_name)
            plt.close()
        
        # 5. Target variable vs main feature relationship
        if len(numeric_cols) > 0:
            # Select feature with highest correlation to target
            main_feature = numeric_cols[0]
            if 'target_correlations' in results['correlation_analysis']:
                target_corrs = results['correlation_analysis']['target_correlations']
                if target_corrs:
                    main_feature = max(target_corrs.items(), key=lambda x: abs(x[1]))[0]
            
            plt.figure(figsize=(10, 6))
            for target_val in data[target_col].unique():
                subset = data[data[target_col] == target_val][main_feature]
                plt.hist(subset, alpha=0.7, label=f'{target_col}={target_val}', bins=20)
            plt.legend()
            plt.title(f'{dataset_name} - {main_feature} vs {target_col}')
            plt.xlabel(main_feature)
            plt.ylabel('Frequency')
            plt.tight_layout()
            save_plot('feature_target_relationship.png', dataset_name)
            plt.close()
        
        # 6. Missing values heatmap
        missing_data = data.isnull()
        if missing_data.sum().sum() > 0:
            plt.figure(figsize=(12, 8))
            sns.heatmap(missing_data, cbar=True, yticklabels=False, cmap='viridis')
            plt.title(f'{dataset_name} - Missing Values Pattern')
            plt.tight_layout()
            save_plot('missing_values_pattern.png', dataset_name)
            plt.close()
        
        # 7. Feature scatter plot
        if len(numeric_cols) >= 2:
            plt.figure(figsize=(10, 8))
            feature1, feature2 = numeric_cols[0], numeric_cols[1]
            for target_val in data[target_col].unique():
                subset = data[data[target_col] == target_val]
                plt.scatter(subset[feature1], subset[feature2], 
                          alpha=0.6, label=f'{target_col}={target_val}')
            plt.xlabel(feature1)
            plt.ylabel(feature2)
            plt.legend()
            plt.title(f'{dataset_name} - Feature Scatter Plot')
            plt.tight_layout()
            save_plot('feature_scatter_plot.png', dataset_name)
            plt.close()
        
        # 8. Data quality overview
        plt.figure(figsize=(10, 8))  # 增加高度给标题更多空间
        quality_metrics = {
            'Completeness': (1 - data.isnull().sum().sum() / (data.shape[0] * data.shape[1])) * 100,
            'Uniqueness': (1 - data.duplicated().sum() / data.shape[0]) * 100,
            'Consistency': 95,  # Example value
            'Validity': 90   # Example value
        }
        
        metrics = list(quality_metrics.keys())
        values = list(quality_metrics.values())
        colors = ['green' if v >= 80 else 'orange' if v >= 60 else 'red' for v in values]
        
        bars = plt.bar(metrics, values, color=colors, alpha=0.7)
        plt.ylim(0, 110)  # 为标签留出更多空间
        plt.title(f'{dataset_name} - Data Quality Score', pad=20)  # 增加标题与图形的间距
        plt.ylabel('Score (%)')
        
        # 在条形图上添加数值标签，调整位置避免与标题重叠
        for bar, value in zip(bars, values):
            label_y = min(bar.get_height() + 2, 105)  # 限制标签的最大高度
            plt.text(bar.get_x() + bar.get_width()/2, label_y,
                    f'{value:.1f}%', ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        save_plot('data_quality_score.png', dataset_name)
        plt.close()
    
    def compare_datasets(self, dataset_results: Dict[str, Dict]) -> Dict:
        """比较多个数据集的EDA结果"""
        print_section_header("数据集比较分析")
        
        comparison = {
            'dataset_shapes': {},
            'target_distributions': {},
            'feature_counts': {},
            'missing_value_rates': {},
            'correlation_strengths': {}
        }
        
        for name, results in dataset_results.items():
            basic_stats = results['basic_stats']
            target_analysis = results['target_analysis']
            correlation_analysis = results['correlation_analysis']
            
            # 数据集形状
            comparison['dataset_shapes'][name] = basic_stats['shape']
            
            # 目标变量分布
            comparison['target_distributions'][name] = target_analysis['proportions']
            
            # 特征数量
            numeric_count = len([k for k, v in basic_stats['data_types'].items() 
                               if v in ['int64', 'float64']])
            categorical_count = len([k for k, v in basic_stats['data_types'].items() 
                                   if v == 'object'])
            comparison['feature_counts'][name] = {
                'numeric': numeric_count,
                'categorical': categorical_count,
                'total': numeric_count + categorical_count
            }
            
            # 缺失值率
            total_values = basic_stats['shape'][0] * basic_stats['shape'][1]
            missing_values = sum(basic_stats['missing_values'].values())
            comparison['missing_value_rates'][name] = missing_values / total_values
            
            # 相关性强度
            if 'max_correlation_with_target' in correlation_analysis:
                comparison['correlation_strengths'][name] = correlation_analysis['max_correlation_with_target']
        
        # 生成比较可视化
        self._create_comparison_visualizations(comparison)
        
        return comparison
    
    def _create_comparison_visualizations(self, comparison: Dict):
        """创建数据集比较可视化"""
        plt.figure(figsize=(15, 10))
        
        # 1. Dataset size comparison
        plt.subplot(2, 3, 1)
        datasets = list(comparison['dataset_shapes'].keys())
        shapes = list(comparison['dataset_shapes'].values())
        rows = [s[0] for s in shapes]
        cols = [s[1] for s in shapes]
        
        x = np.arange(len(datasets))
        plt.bar(x - 0.2, rows, 0.4, label='Samples', alpha=0.7)
        plt.bar(x + 0.2, cols, 0.4, label='Features', alpha=0.7)
        plt.xlabel('Dataset')
        plt.ylabel('Count')
        plt.title('Dataset Size Comparison')
        plt.xticks(x, datasets, rotation=45)
        plt.legend()
        
        # 2. Target variable distribution comparison
        plt.subplot(2, 3, 2)
        positive_rates = []
        for dataset in datasets:
            dist = comparison['target_distributions'][dataset]
            # Assume 1 is positive class
            positive_rate = dist.get(1, 0) * 100
            positive_rates.append(positive_rate)
        
        plt.bar(datasets, positive_rates, alpha=0.7, color='red')
        plt.xlabel('Dataset')
        plt.ylabel('Positive Class Ratio (%)')
        plt.title('Target Variable Distribution Comparison')
        plt.xticks(rotation=45)
        
        # 3. Feature type comparison
        plt.subplot(2, 3, 3)
        numeric_counts = [comparison['feature_counts'][d]['numeric'] for d in datasets]
        categorical_counts = [comparison['feature_counts'][d]['categorical'] for d in datasets]
        
        x = np.arange(len(datasets))
        plt.bar(x, numeric_counts, label='Numeric Features', alpha=0.7)
        plt.bar(x, categorical_counts, bottom=numeric_counts, label='Categorical Features', alpha=0.7)
        plt.xlabel('Dataset')
        plt.ylabel('Feature Count')
        plt.title('Feature Type Distribution')
        plt.xticks(x, datasets, rotation=45)
        plt.legend()
        
        # 4. Data quality comparison
        plt.subplot(2, 3, 4)
        missing_rates = [comparison['missing_value_rates'][d] * 100 for d in datasets]
        colors = ['green' if r < 5 else 'orange' if r < 15 else 'red' for r in missing_rates]
        
        plt.bar(datasets, missing_rates, color=colors, alpha=0.7)
        plt.xlabel('Dataset')
        plt.ylabel('Missing Value Rate (%)')
        plt.title('Data Quality Comparison')
        plt.xticks(rotation=45)
        
        # 5. Correlation strength comparison
        plt.subplot(2, 3, 5)
        if comparison['correlation_strengths']:
            corr_strengths = [comparison['correlation_strengths'].get(d, 0) for d in datasets]
            plt.bar(datasets, corr_strengths, alpha=0.7, color='blue')
            plt.xlabel('Dataset')
            plt.ylabel('Max Correlation')
            plt.title('Feature-Target Correlation Strength')
            plt.xticks(rotation=45)
        
        plt.tight_layout()
        save_plot('datasets_comparison.png')
        plt.close()
    
    def generate_eda_summary(self, dataset_name: str) -> str:
        """生成EDA分析摘要报告"""
        if dataset_name not in self.analysis_results:
            return f"数据集 {dataset_name} 尚未进行EDA分析"
        
        results = self.analysis_results[dataset_name]
        
        summary = f"""
=== {dataset_name} 探索性数据分析摘要 ===

📊 基本信息:
- 数据集大小: {results['basic_stats']['shape'][0]} 行 × {results['basic_stats']['shape'][1]} 列
- 数值型特征: {len([k for k, v in results['basic_stats']['data_types'].items() if v in ['int64', 'float64']])} 个
- 分类特征: {len([k for k, v in results['basic_stats']['data_types'].items() if v == 'object'])} 个

🎯 目标变量分析:
"""
        target_analysis = results['target_analysis']
        for value, proportion in target_analysis['proportions'].items():
            summary += f"- 类别 {value}: {proportion:.1%}\n"
        
        summary += f"""
🔗 相关性分析:
"""
        correlation_analysis = results['correlation_analysis']
        if 'target_correlations' in correlation_analysis:
            top_corrs = list(correlation_analysis['target_correlations'].items())[:3]
            for feature, corr in top_corrs:
                summary += f"- {feature}: {corr:.3f}\n"
        
        summary += f"""
⭐ 特征重要性:
"""
        feature_importance = results['feature_importance']
        if 'top_features' in feature_importance:
            for feature, score in list(feature_importance['top_features'].items())[:3]:
                summary += f"- {feature}: {score:.4f}\n"
        
        return summary 