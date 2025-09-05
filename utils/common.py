"""
通用工具函数模块
包含项目中使用的通用函数和工具
"""

import pandas as pd
import numpy as np
from typing import List, Tuple, Dict, Any, Optional
from ..config.settings import Config

def print_section_header(title: str, char: str = "=", width: int = 60):
    """打印格式化的章节标题"""
    print(f"\n{char * width}")
    print(f"{title}")
    print(f"{char * width}")

def print_subsection_header(title: str, char: str = "-", width: int = 40):
    """打印格式化的子章节标题"""
    print(f"\n{char * width}")
    print(f"{title}")
    print(f"{char * width}")

def save_plot(filename: str, dataset_name: str = None, subfolder: str = None, dpi: int = None, bbox_inches: str = None):
    """Save plot to outputs folder with optional dataset subfolder"""
    import matplotlib.pyplot as plt
    import os
    
    # Ensure outputs directory exists
    output_dir = 'outputs'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Create dataset-specific directory if specified
    if dataset_name:
        dataset_dir = os.path.join(output_dir, dataset_name.lower().replace(' ', '_'))
        if not os.path.exists(dataset_dir):
            os.makedirs(dataset_dir)
        
        # Create additional subfolder if specified
        if subfolder:
            final_dir = os.path.join(dataset_dir, subfolder)
            if not os.path.exists(final_dir):
                os.makedirs(final_dir)
            filepath = os.path.join(final_dir, filename)
        else:
            filepath = os.path.join(dataset_dir, filename)
    else:
        filepath = os.path.join(output_dir, filename)
    
    dpi = dpi or Config.DPI
    bbox_inches = bbox_inches or Config.BBOX_INCHES
    
    plt.savefig(filepath, dpi=dpi, bbox_inches=bbox_inches)
    print(f"Plot saved: {filepath}")

def get_risk_level(probability: float) -> str:
    """根据概率返回风险等级"""
    if probability < Config.RISK_THRESHOLDS['low']:
        return 'low'
    elif probability < Config.RISK_THRESHOLDS['high']:
        return 'medium'
    else:
        return 'high'

def get_risk_level_chinese(risk_level: str) -> str:
    """获取风险等级的中文描述"""
    mapping = {
        'low': '低风险',
        'medium': '中等风险', 
        'high': '高风险'
    }
    return mapping.get(risk_level, '未知风险')

def format_percentage(value: float, decimal_places: int = 1) -> str:
    """格式化百分比显示"""
    return f"{value * 100:.{decimal_places}f}%"

def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """安全除法，避免除零错误"""
    if denominator == 0:
        return default
    return numerator / denominator

def calculate_cv(values: np.ndarray) -> float:
    """计算变异系数"""
    mean_val = np.mean(values)
    std_val = np.std(values)
    return safe_divide(std_val, mean_val)

def handle_missing_values(data: pd.DataFrame, strategy: str = 'auto') -> pd.DataFrame:
    """处理缺失值的通用函数"""
    data_copy = data.copy()
    
    if strategy == 'auto':
        # 数值型变量用中位数填充
        numeric_cols = data_copy.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if data_copy[col].isnull().sum() > 0:
                data_copy[col].fillna(data_copy[col].median(), inplace=True)
        
        # 分类变量用众数填充
        categorical_cols = data_copy.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if data_copy[col].isnull().sum() > 0:
                data_copy[col].fillna(data_copy[col].mode()[0], inplace=True)
    
    return data_copy

def encode_categorical_features(data: pd.DataFrame, target_col: str = None) -> Tuple[pd.DataFrame, Dict]:
    """编码分类特征"""
    from sklearn.preprocessing import LabelEncoder
    
    data_copy = data.copy()
    encoders = {}
    
    categorical_cols = data_copy.select_dtypes(include=['object']).columns
    
    for col in categorical_cols:
        if col != target_col:
            le = LabelEncoder()
            data_copy[col] = le.fit_transform(data_copy[col].astype(str))
            encoders[col] = le
    
    return data_copy, encoders

def create_sample_datasets(random_state: int = None) -> Dict[str, pd.DataFrame]:
    """创建示例数据集用于演示和测试"""
    if random_state is None:
        random_state = Config.RANDOM_STATE
    
    np.random.seed(random_state)
    
    datasets = {}
    
    # 心脏病数据集
    n_heart = 1000
    heart_data = pd.DataFrame({
        'age': np.random.normal(55, 12, n_heart),
        'sex': np.random.choice([0, 1], n_heart),
        'cp': np.random.choice([0, 1, 2, 3], n_heart),
        'trestbps': np.random.normal(130, 20, n_heart),
        'chol': np.random.normal(240, 50, n_heart),
        'fbs': np.random.choice([0, 1], n_heart, p=[0.85, 0.15]),
        'restecg': np.random.choice([0, 1, 2], n_heart),
        'thalach': np.random.normal(150, 25, n_heart),
        'exang': np.random.choice([0, 1], n_heart, p=[0.7, 0.3]),
        'oldpeak': np.random.exponential(1, n_heart),
        'slope': np.random.choice([0, 1, 2], n_heart),
        'ca': np.random.choice([0, 1, 2, 3, 4], n_heart),
        'thal': np.random.choice([0, 1, 2, 3], n_heart)
    })
    
    # 基于特征生成目标变量
    risk_score = (heart_data['age'] / 100 + 
                 heart_data['trestbps'] / 200 +
                 heart_data['chol'] / 400 +
                 heart_data['exang'] * 0.3 +
                 np.random.normal(0, 0.2, n_heart))
    heart_data['target'] = (risk_score > np.percentile(risk_score, 60)).astype(int)
    datasets['heart'] = heart_data
    
    # 中风数据集
    n_stroke = 800
    stroke_data = pd.DataFrame({
        'gender': np.random.choice(['Male', 'Female'], n_stroke),
        'age': np.random.normal(60, 15, n_stroke),
        'hypertension': np.random.choice([0, 1], n_stroke, p=[0.7, 0.3]),
        'heart_disease': np.random.choice([0, 1], n_stroke, p=[0.8, 0.2]),
        'ever_married': np.random.choice(['Yes', 'No'], n_stroke, p=[0.8, 0.2]),
        'work_type': np.random.choice(['Private', 'Self-employed', 'Govt_job', 'children', 'Never_worked'], n_stroke),
        'Residence_type': np.random.choice(['Urban', 'Rural'], n_stroke),
        'avg_glucose_level': np.random.normal(110, 30, n_stroke),
        'bmi': np.random.normal(28, 5, n_stroke),
        'smoking_status': np.random.choice(['formerly smoked', 'never smoked', 'smokes', 'Unknown'], n_stroke)
    })
    
    # 生成中风目标变量
    risk_score = (stroke_data['age'] / 100 + 
                 stroke_data['hypertension'] * 0.3 +
                 stroke_data['heart_disease'] * 0.4 +
                 stroke_data['avg_glucose_level'] / 200 +
                 np.random.normal(0, 0.2, n_stroke))
    stroke_data['stroke'] = (risk_score > np.percentile(risk_score, 85)).astype(int)
    datasets['stroke'] = stroke_data
    
    # 肝硬化数据集
    n_cirrhosis = 600
    cirrhosis_data = pd.DataFrame({
        'age': np.random.normal(55, 12, n_cirrhosis),
        'sex': np.random.choice(['M', 'F'], n_cirrhosis),
        'ascites': np.random.choice(['Y', 'N'], n_cirrhosis, p=[0.3, 0.7]),
        'hepatomegaly': np.random.choice(['Y', 'N'], n_cirrhosis, p=[0.4, 0.6]),
        'spiders': np.random.choice(['Y', 'N'], n_cirrhosis, p=[0.2, 0.8]),
        'edema': np.random.choice(['Y', 'N', 'S'], n_cirrhosis),
        'bilirubin': np.random.exponential(2, n_cirrhosis),
        'cholesterol': np.random.normal(250, 60, n_cirrhosis),
        'albumin': np.random.normal(3.5, 0.8, n_cirrhosis),
        'copper': np.random.exponential(50, n_cirrhosis),
        'alk_phos': np.random.exponential(1000, n_cirrhosis),
        'sgot': np.random.exponential(100, n_cirrhosis),
        'tryglicerides': np.random.normal(120, 40, n_cirrhosis),
        'platelets': np.random.normal(250, 80, n_cirrhosis),
        'prothrombin': np.random.normal(11, 2, n_cirrhosis)
    })
    
    # 生成肝硬化目标变量
    risk_score = (cirrhosis_data['bilirubin'] / 10 + 
                 cirrhosis_data['sgot'] / 200 +
                 (cirrhosis_data['ascites'] == 'Y') * 0.5 +
                 np.random.normal(0, 0.3, n_cirrhosis))
    cirrhosis_data['status'] = (risk_score > np.percentile(risk_score, 70)).astype(int)
    datasets['cirrhosis'] = cirrhosis_data
    
    return datasets

def validate_data_quality(data: pd.DataFrame, target_col: str) -> Dict[str, Any]:
    """验证数据质量"""
    quality_report = {
        'shape': data.shape,
        'missing_values': data.isnull().sum().to_dict(),
        'target_distribution': data[target_col].value_counts().to_dict(),
        'data_types': data.dtypes.to_dict(),
        'duplicated_rows': data.duplicated().sum(),
        'quality_score': 0.0
    }
    
    # 计算质量得分
    missing_ratio = data.isnull().sum().sum() / (data.shape[0] * data.shape[1])
    duplicate_ratio = quality_report['duplicated_rows'] / data.shape[0]
    
    # 简单的质量得分计算
    quality_score = max(0, 1 - missing_ratio - duplicate_ratio)
    quality_report['quality_score'] = quality_score
    
    return quality_report

def log_analysis_step(step_name: str, details: str = ""):
    """记录分析步骤"""
    timestamp = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {step_name}")
    if details:
        print(f"    详情: {details}")

class AnalysisTimer:
    """分析计时器"""
    
    def __init__(self):
        self.start_time = None
        self.step_times = {}
    
    def start(self):
        """Start timing"""
        import time
        self.start_time = time.time()
        print("Analysis started...")
    
    def step(self, step_name: str):
        """Record step time"""
        import time
        if self.start_time is None:
            self.start()
        
        current_time = time.time()
        elapsed = current_time - self.start_time
        self.step_times[step_name] = elapsed
        print(f"[Step] {step_name} - Time: {elapsed:.2f}s")
    
    def finish(self):
        """Finish timing"""
        import time
        if self.start_time is None:
            return
        
        total_time = time.time() - self.start_time
        print(f"\nAnalysis completed! Total time: {total_time:.2f}s")
        return total_time 