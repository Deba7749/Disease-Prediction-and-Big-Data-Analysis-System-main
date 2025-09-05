"""
配置文件
包含项目的全局配置、导入和常量定义
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

# 机器学习库
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, roc_auc_score, confusion_matrix, 
                           classification_report, roc_curve)
from sklearn.feature_selection import SelectKBest, chi2, mutual_info_classif

# 统计分析
from scipy import stats
from scipy.stats import chi2_contingency
import itertools

# SHAP可解释性分析
import shap

# 忽略警告
warnings.filterwarnings('ignore')

# 设置英文字体和图形样式
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")

# 初始化SHAP JavaScript可视化
shap.initjs()

# 全局配置常量
class Config:
    """全局配置类"""
    
    # 数据相关配置
    RANDOM_STATE = 42
    TEST_SIZE = 0.2
    CV_FOLDS = 5
    
    # 图像保存配置
    DPI = 300
    BBOX_INCHES = 'tight'
    
    # 模型配置
    MODELS = {
        'Logistic Regression': LogisticRegression(random_state=RANDOM_STATE),
        'Random Forest': RandomForestClassifier(random_state=RANDOM_STATE),
        'Gradient Boosting': GradientBoostingClassifier(random_state=RANDOM_STATE),
        'SVM': SVC(probability=True, random_state=RANDOM_STATE)
    }
    
    # 需要标准化的模型
    SCALE_REQUIRED_MODELS = ['Logistic Regression', 'SVM']
    
    # 风险分级阈值
    RISK_THRESHOLDS = {
        'low': 0.3,
        'high': 0.7
    }
    
    # 统计显著性阈值
    SIGNIFICANCE_LEVEL = 0.05
    
    # SHAP分析配置
    SHAP_CONFIGS = {
        'max_display': 10,
        'top_k_features': 8,
        'sample_size_for_kernel': 100
    }
    
    # 特征选择配置
    FEATURE_SELECTION = {
        'importance_percentile': 50,
        'stability_percentile': 50
    }

# 疾病类型配置
DISEASE_CONFIGS = {
    'heart': {
        'target_col': 'HeartDisease',
        'display_name': 'Heart Disease'
    },
    'stroke': {
        'target_col': 'stroke', 
        'display_name': 'Stroke'
    },
    'cirrhosis': {
        'target_col': 'Status',
        'display_name': 'Cirrhosis'
    }
}

# 预防建议配置
PREVENTION_RECOMMENDATIONS = {
    'heart': [
        '控制血压和胆固醇水平',
        '戒烟限酒',
        '保持健康体重',
        '规律运动',
        '健康饮食（低盐、低脂）',
        '管理糖尿病',
        '定期体检'
    ],
    'stroke': [
        '控制高血压',
        '管理心房颤动',
        '控制糖尿病',
        '戒烟',
        '限制酒精摄入',
        '保持健康体重',
        '规律运动',
        '健康饮食'
    ],
    'cirrhosis': [
        '限制酒精摄入',
        '预防病毒性肝炎',
        '控制体重',
        '避免肝毒性药物',
        '健康饮食',
        '定期肝功能检查',
        '疫苗接种（甲肝、乙肝）'
    ]
}

# 个性化建议模板
RISK_LEVEL_RECOMMENDATIONS = {
    'low': [
        "维持当前健康的生活方式",
        "定期进行常规体检",
        "继续保持良好的健康习惯"
    ],
    'medium': [
        "加强生活方式干预",
        "增加体检频率至每6个月一次",
        "重点关注主要风险因素的改善",
        "考虑咨询专科医生"
    ],
    'high': [
        "立即咨询专科医生进行详细评估",
        "制定积极的治疗和预防方案",
        "密切监控相关健康指标",
        "考虑药物干预或其他治疗措施"
    ]
} 