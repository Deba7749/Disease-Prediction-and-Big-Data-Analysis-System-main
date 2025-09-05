"""
疾病预测与大数据分析系统
Disease Prediction and Big Data Analysis System

数学建模竞赛专用代码库
"""

__version__ = "1.0.0"
__author__ = "Data Science Team"

# 主要组件导入
from .data.processor import DataProcessor
from .analysis.eda import EDAAnalyzer
from .analysis.feature_analysis import FeatureAnalyzer
from .analysis.multi_disease import MultiDiseaseAnalyzer
from .models.ml_models import MLModelManager
from .interpretation.shap_analyzer import SHAPAnalyzer
from .visualization.visualizer import Visualizer
from .reports.generator import ReportGenerator

__all__ = [
    'DataProcessor',
    'EDAAnalyzer', 
    'FeatureAnalyzer',
    'MultiDiseaseAnalyzer',
    'MLModelManager',
    'SHAPAnalyzer',
    'Visualizer',
    'ReportGenerator'
] 