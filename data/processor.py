"""
数据处理模块
负责数据加载、预处理、清洗和质量检查
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional, List
from ..config.settings import Config, DISEASE_CONFIGS
from ..utils.common import (handle_missing_values, encode_categorical_features, 
                          create_sample_datasets, validate_data_quality,
                          print_section_header, log_analysis_step)

class DataProcessor:
    """数据处理器类"""
    
    def __init__(self):
        self.datasets = {}
        self.processed_datasets = {}
        self.encoders = {}
        self.quality_reports = {}
        
    def load_data(self, file_paths: Optional[Dict[str, str]] = None) -> Dict[str, pd.DataFrame]:
        """
        加载数据集
        
        Args:
            file_paths: 数据文件路径字典 {'heart': 'heart.csv', 'stroke': 'stroke.csv', ...}
                       如果为None，将使用示例数据
        
        Returns:
            加载的数据集字典
        """
        print_section_header("数据加载")
        
        if file_paths is None:
            print("未提供数据文件路径，使用示例数据进行演示...")
            self.datasets = create_sample_datasets()
            log_analysis_step("示例数据创建", "创建了心脏病、中风和肝硬化示例数据集")
        else:
            # 尝试加载真实数据文件
            for disease_key, file_path in file_paths.items():
                try:
                    data = pd.read_csv(file_path)
                    self.datasets[disease_key] = data
                    log_analysis_step(f"{disease_key}数据加载", f"成功加载 {file_path}")
                    print(f"{disease_key}数据集: {data.shape}")
                except FileNotFoundError:
                    print(f"警告: 文件 {file_path} 未找到，跳过该数据集")
                except Exception as e:
                    print(f"错误: 加载 {file_path} 时出错: {e}")
        
        # 显示加载结果
        if self.datasets:
            print(f"\n成功加载 {len(self.datasets)} 个数据集:")
            for key, data in self.datasets.items():
                print(f"- {key}: {data.shape}")
        else:
            print("未成功加载任何数据集!")
        
        return self.datasets
    
    def preprocess_data(self, dataset_key: str, target_col: str = None) -> pd.DataFrame:
        """
        预处理单个数据集
        
        Args:
            dataset_key: 数据集键名
            target_col: 目标列名，如果为None则从配置中获取
            
        Returns:
            预处理后的数据集
        """
        if dataset_key not in self.datasets:
            raise ValueError(f"数据集 {dataset_key} 不存在")
        
        data = self.datasets[dataset_key].copy()
        
        # 获取目标列名
        if target_col is None:
            if dataset_key in DISEASE_CONFIGS:
                target_col = DISEASE_CONFIGS[dataset_key]['target_col']
            else:
                raise ValueError(f"未指定目标列，且配置中未找到 {dataset_key} 的默认配置")
        
        print_section_header(f"{dataset_key} 数据预处理")
        
        # 1. 删除ID列和不相关列（如果存在）
        id_columns = ['id', 'ID', 'Id', 'patient_id', 'PatientID']
        for id_col in id_columns:
            if id_col in data.columns and id_col != target_col:
                data = data.drop(columns=[id_col])
                print(f"删除ID列: {id_col}")
        
        # 特殊处理：删除与目标变量有直接因果关系的列
        if dataset_key == 'cirrhosis':
            if 'N_Days' in data.columns:
                data = data.drop(columns=['N_Days'])
                print(f"删除生存天数列: N_Days（与目标变量有直接关系）")
        
        # 2. 基本信息
        print(f"原始数据形状: {data.shape}")
        print(f"目标变量分布:\n{data[target_col].value_counts()}")
        
        # 2. 数据质量检查
        quality_report = validate_data_quality(data, target_col)
        self.quality_reports[dataset_key] = quality_report
        
        print(f"\n数据质量报告:")
        print(f"- 缺失值总数: {sum(quality_report['missing_values'].values())}")
        print(f"- 重复行数: {quality_report['duplicated_rows']}")
        print(f"- 质量得分: {quality_report['quality_score']:.3f}")
        
        # 3. 缺失值处理
        if sum(quality_report['missing_values'].values()) > 0:
            print(f"\n缺失值统计:")
            for col, missing_count in quality_report['missing_values'].items():
                if missing_count > 0:
                    missing_pct = missing_count / data.shape[0] * 100
                    print(f"- {col}: {missing_count} ({missing_pct:.1f}%)")
            
            data = handle_missing_values(data)
            log_analysis_step("缺失值处理", "使用中位数/众数填充策略")
        
        # 4. 重复值处理
        if quality_report['duplicated_rows'] > 0:
            original_shape = data.shape
            data = data.drop_duplicates()
            print(f"删除 {original_shape[0] - data.shape[0]} 个重复行")
            log_analysis_step("重复值处理", f"删除了 {original_shape[0] - data.shape[0]} 个重复行")
        
        # 5. 数据类型处理
        print(f"\n数据类型:")
        print(data.dtypes)
        
        # 5.5. 特殊处理目标变量（针对不同数据集）
        if dataset_key == 'cirrhosis' and target_col == 'Status':
            print(f"\n处理肝硬化数据集的多分类目标变量...")
            print(f"原始Status分布: {data[target_col].value_counts()}")
            # 将Status转换为二分类：D(死亡)=1, C(治愈)/CL(其他)=0
            data[target_col] = (data[target_col] == 'D').astype(int)
            print(f"转换后分布: {data[target_col].value_counts()}")
            log_analysis_step("目标变量转换", "将肝硬化Status转换为二分类")
        
        # 6. 编码分类变量
        categorical_cols = data.select_dtypes(include=['object']).columns
        if len(categorical_cols) > 0:
            print(f"\n检测到 {len(categorical_cols)} 个分类变量，进行编码...")
            data, encoders = encode_categorical_features(data, target_col)
            self.encoders[dataset_key] = encoders
            
            print("编码的分类变量:")
            for col in categorical_cols:
                if col != target_col:
                    print(f"- {col}")
            
            log_analysis_step("分类变量编码", f"编码了 {len(categorical_cols)} 个分类变量")
        
        # 7. 异常值检测和处理（可选）
        self._detect_outliers(data, dataset_key)
        
        # 保存预处理后的数据
        self.processed_datasets[dataset_key] = data
        
        print(f"\n预处理完成!")
        print(f"处理后数据形状: {data.shape}")
        
        return data
    
    def _detect_outliers(self, data: pd.DataFrame, dataset_key: str):
        """检测异常值"""
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) == 0:
            return
        
        print(f"\n异常值检测 (使用IQR方法):")
        outlier_counts = {}
        
        for col in numeric_cols:
            Q1 = data[col].quantile(0.25)
            Q3 = data[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = ((data[col] < lower_bound) | (data[col] > upper_bound)).sum()
            if outliers > 0:
                outlier_pct = outliers / len(data) * 100
                outlier_counts[col] = outliers
                print(f"- {col}: {outliers} ({outlier_pct:.1f}%)")
        
        if outlier_counts:
            log_analysis_step("异常值检测", f"发现 {sum(outlier_counts.values())} 个异常值")
        else:
            print("未检测到明显异常值")
    
    def get_processed_data(self, dataset_key: str) -> pd.DataFrame:
        """获取预处理后的数据"""
        if dataset_key not in self.processed_datasets:
            raise ValueError(f"数据集 {dataset_key} 尚未预处理")
        return self.processed_datasets[dataset_key]
    
    def get_feature_target_split(self, dataset_key: str, target_col: str = None) -> Tuple[pd.DataFrame, pd.Series]:
        """
        获取特征和目标变量分离的数据
        
        Args:
            dataset_key: 数据集键名
            target_col: 目标列名
            
        Returns:
            (X, y) 特征矩阵和目标向量
        """
        data = self.get_processed_data(dataset_key)
        
        if target_col is None:
            if dataset_key in DISEASE_CONFIGS:
                target_col = DISEASE_CONFIGS[dataset_key]['target_col']
            else:
                raise ValueError(f"未指定目标列名")
        
        X = data.drop(columns=[target_col])
        y = data[target_col]
        
        return X, y
    
    def get_quality_report(self, dataset_key: str) -> Dict:
        """获取数据质量报告"""
        if dataset_key not in self.quality_reports:
            raise ValueError(f"数据集 {dataset_key} 的质量报告不存在")
        return self.quality_reports[dataset_key]
    
    def get_encoder(self, dataset_key: str, column: str = None):
        """获取编码器"""
        if dataset_key not in self.encoders:
            return None
        
        if column is None:
            return self.encoders[dataset_key]
        else:
            return self.encoders[dataset_key].get(column, None)
    
    def preprocess_all_datasets(self) -> Dict[str, pd.DataFrame]:
        """预处理所有已加载的数据集"""
        print_section_header("批量数据预处理")
        
        processed_count = 0
        for dataset_key in self.datasets.keys():
            try:
                self.preprocess_data(dataset_key)
                processed_count += 1
            except Exception as e:
                print(f"预处理 {dataset_key} 时出错: {e}")
        
        print(f"\n批量预处理完成! 成功处理 {processed_count}/{len(self.datasets)} 个数据集")
        
        return self.processed_datasets
    
    def get_dataset_summary(self) -> Dict:
        """获取所有数据集的摘要信息"""
        summary = {
            'total_datasets': len(self.datasets),
            'processed_datasets': len(self.processed_datasets),
            'datasets_info': {}
        }
        
        for key, data in self.datasets.items():
            info = {
                'original_shape': data.shape,
                'processed': key in self.processed_datasets,
                'columns': data.columns.tolist(),
                'data_types': data.dtypes.to_dict()
            }
            
            if key in self.processed_datasets:
                processed_data = self.processed_datasets[key]
                info['processed_shape'] = processed_data.shape
                
            if key in self.quality_reports:
                info['quality_score'] = self.quality_reports[key]['quality_score']
                
            summary['datasets_info'][key] = info
        
        return summary
    
    def export_processed_data(self, dataset_key: str, file_path: str):
        """导出预处理后的数据"""
        if dataset_key not in self.processed_datasets:
            raise ValueError(f"数据集 {dataset_key} 尚未预处理")
        
        data = self.processed_datasets[dataset_key]
        data.to_csv(file_path, index=False)
        print(f"预处理后的 {dataset_key} 数据已导出到: {file_path}")
    
    def create_feature_info(self, dataset_key: str) -> Dict:
        """创建特征信息字典"""
        if dataset_key not in self.processed_datasets:
            raise ValueError(f"数据集 {dataset_key} 尚未预处理")
        
        data = self.processed_datasets[dataset_key]
        
        feature_info = {
            'total_features': data.shape[1],
            'numeric_features': [],
            'categorical_features': [],
            'feature_stats': {}
        }
        
        # 分类特征和数值特征
        for col in data.columns:
            if data[col].dtype in ['int64', 'float64']:
                feature_info['numeric_features'].append(col)
                feature_info['feature_stats'][col] = {
                    'type': 'numeric',
                    'mean': float(data[col].mean()),
                    'std': float(data[col].std()),
                    'min': float(data[col].min()),
                    'max': float(data[col].max()),
                    'missing_count': int(data[col].isnull().sum())
                }
            else:
                feature_info['categorical_features'].append(col)
                feature_info['feature_stats'][col] = {
                    'type': 'categorical',
                    'unique_count': int(data[col].nunique()),
                    'most_frequent': str(data[col].mode().iloc[0] if len(data[col].mode()) > 0 else 'N/A'),
                    'missing_count': int(data[col].isnull().sum())
                }
        
        return feature_info 