"""
报告生成模块
负责生成分析报告和建议
"""

import os
from datetime import datetime
from typing import Dict, List
from ..config.settings import PREVENTION_RECOMMENDATIONS, RISK_LEVEL_RECOMMENDATIONS
from ..utils.common import get_risk_level, get_risk_level_chinese, print_section_header

class ReportGenerator:
    """报告生成器"""
    
    def __init__(self):
        # 确保输出目录存在
        self.output_dir = 'outputs'
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
        
        # 创建reports子目录
        self.reports_dir = os.path.join(self.output_dir, 'reports')
        if not os.path.exists(self.reports_dir):
            os.makedirs(self.reports_dir)
    
    def generate_prevention_recommendations(self):
        """生成预防建议并保存到文件"""
        print_section_header("WHO预防建议报告")
        
        # 生成报告内容
        report_content = self._generate_who_report_content()
        
        # 打印到控制台
        print(report_content)
        
        # 保存到文件
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"WHO_Prevention_Recommendations_{timestamp}.txt"
        filepath = os.path.join(self.reports_dir, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        print(f"\n📄 WHO预防建议报告已保存到: {filepath}")
        
        # 同时生成英文版本
        self._generate_english_report(filepath)
        
        return filepath
    
    def _generate_who_report_content(self):
        """生成WHO报告内容"""
        content = f"""
致世界卫生组织：

基于我们对心血管疾病、中风和肝硬化的数据分析和预测模型研究，我们提出以下预防建议：

一、心血管疾病预防策略：
"""
        for i, rec in enumerate(PREVENTION_RECOMMENDATIONS['heart'], 1):
            content += f"{i}. {rec}\n"
            
        content += """
二、中风预防策略：
"""
        for i, rec in enumerate(PREVENTION_RECOMMENDATIONS['stroke'], 1):
            content += f"{i}. {rec}\n"
            
        content += """
三、肝硬化预防策略：
"""
        for i, rec in enumerate(PREVENTION_RECOMMENDATIONS['cirrhosis'], 1):
            content += f"{i}. {rec}\n"
            
        content += """
四、综合预防建议：
1. 建立多疾病筛查体系，重点关注高风险人群
2. 加强健康教育，提高公众健康意识
3. 推进精准医学，个性化风险评估
4. 完善医疗保健体系，提高早期诊断能力
5. 制定国际合作机制，共享最佳实践

五、基于数据分析的关键发现：
1. 年龄是三种疾病的共同风险因素
2. 高血压与心脏病和中风高度相关
3. 生活方式因素（吸烟、饮酒）显著影响疾病风险
4. 早期筛查和干预可有效降低疾病发生率

六、实施建议：
1. 建立全国性健康监测网络
2. 推广个性化风险评估工具
3. 加强基层医疗机构能力建设
4. 开展大规模健康教育项目
5. 建立多部门协作机制

此致
敬礼！

数据科学团队
报告生成时间：""" + datetime.now().strftime("%Y年%m月%d日 %H:%M:%S")
        
        return content
    
    def _generate_english_report(self, chinese_filepath):
        """生成英文版报告"""
        english_content = f"""
To the World Health Organization:

Based on our data analysis and predictive modeling research on cardiovascular disease, stroke, and cirrhosis, we propose the following prevention recommendations:

I. Cardiovascular Disease Prevention Strategies:
1. Control blood pressure and cholesterol levels
2. Quit smoking and limit alcohol consumption
3. Maintain healthy weight
4. Regular exercise
5. Healthy diet (low salt, low fat)
6. Manage diabetes
7. Regular health check-ups

II. Stroke Prevention Strategies:
1. Control hypertension
2. Manage atrial fibrillation
3. Control diabetes
4. Quit smoking
5. Limit alcohol intake
6. Maintain healthy weight
7. Regular exercise
8. Healthy diet

III. Cirrhosis Prevention Strategies:
1. Limit alcohol consumption
2. Prevent viral hepatitis
3. Control weight
4. Avoid hepatotoxic drugs
5. Healthy diet
6. Regular liver function tests
7. Vaccination (hepatitis A, B)

IV. Comprehensive Prevention Recommendations:
1. Establish multi-disease screening systems, focusing on high-risk populations
2. Strengthen health education and raise public health awareness
3. Promote precision medicine and personalized risk assessment
4. Improve healthcare systems and early diagnosis capabilities
5. Establish international cooperation mechanisms and share best practices

V. Key Findings Based on Data Analysis:
1. Age is a common risk factor for all three diseases
2. Hypertension is highly correlated with heart disease and stroke
3. Lifestyle factors (smoking, alcohol) significantly affect disease risk
4. Early screening and intervention can effectively reduce disease incidence

VI. Implementation Recommendations:
1. Establish a national health monitoring network
2. Promote personalized risk assessment tools
3. Strengthen primary healthcare institution capabilities
4. Conduct large-scale health education programs
5. Establish multi-sectoral collaboration mechanisms

Best regards,

Data Science Team
Report Generation Time: """ + datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # 保存英文版
        english_filepath = chinese_filepath.replace('.txt', '_English.txt')
        with open(english_filepath, 'w', encoding='utf-8') as f:
            f.write(english_content)
        
        print(f"📄 English version saved to: {english_filepath}")
    
    def generate_personalized_report(self, risk_probability: float, feature_contributions: List, patient_id: str = None) -> Dict:
        """生成个性化报告并保存到文件"""
        risk_level = get_risk_level(risk_probability)
        risk_level_chinese = get_risk_level_chinese(risk_level)
        
        report = {
            'patient_id': patient_id or 'Unknown',
            'risk_probability': risk_probability,
            'risk_level': risk_level_chinese,
            'recommendations': RISK_LEVEL_RECOMMENDATIONS[risk_level],
            'top_risk_factors': feature_contributions[:5]
        }
        
        # 生成报告内容
        report_content = self._generate_personalized_report_content(report)
        
        # 打印到控制台
        print(f"\n个性化风险评估报告:")
        print(f"风险概率: {risk_probability:.3f}")
        print(f"风险等级: {risk_level_chinese}")
        print(f"个性化建议:")
        for i, rec in enumerate(report['recommendations'], 1):
            print(f"{i}. {rec}")
        
        # 保存到文件
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        patient_suffix = f"_Patient_{patient_id}" if patient_id else ""
        filename = f"Personalized_Risk_Assessment{patient_suffix}_{timestamp}.txt"
        filepath = os.path.join(self.reports_dir, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        print(f"📄 个性化报告已保存到: {filepath}")
        
        return report
    
    def _generate_personalized_report_content(self, report: Dict):
        """生成个性化报告内容"""
        content = f"""
个性化疾病风险评估报告
Personalized Disease Risk Assessment Report

患者信息 / Patient Information:
患者ID / Patient ID: {report['patient_id']}
报告生成时间 / Report Time: {datetime.now().strftime("%Y年%m月%d日 %H:%M:%S")}

风险评估结果 / Risk Assessment Results:
风险概率 / Risk Probability: {report['risk_probability']:.3f}
风险等级 / Risk Level: {report['risk_level']}

主要风险因素分析 / Top Risk Factors Analysis:
"""
        for i, (feature, contribution) in enumerate(report['top_risk_factors'], 1):
            content += f"{i}. {feature}: 影响强度 {contribution:.4f}\n"
        
        content += f"""
个性化预防建议 / Personalized Prevention Recommendations:
"""
        for i, rec in enumerate(report['recommendations'], 1):
            content += f"{i}. {rec}\n"
        
        content += f"""
后续行动建议 / Follow-up Actions:
1. 定期复查相关健康指标
2. 与医生讨论个性化预防方案
3. 调整生活方式以降低风险
4. 必要时考虑药物干预

注意事项 / Important Notes:
• 本报告基于机器学习模型预测，仅供参考
• 具体治疗方案请咨询专业医生
• 定期更新健康数据以获得更准确的评估

---
报告生成系统: 疾病预测与大数据分析系统
Report Generated by: Disease Prediction and Big Data Analysis System
"""
        
        return content
    
    def generate_comprehensive_analysis_report(self, analysis_summary: Dict):
        """生成综合分析报告"""
        print_section_header("生成综合分析报告")
        
        content = f"""
疾病预测与大数据分析系统 - 综合分析报告
Disease Prediction and Big Data Analysis System - Comprehensive Analysis Report

报告生成时间 / Report Generation Time: {datetime.now().strftime("%Y年%m月%d日 %H:%M:%S")}

分析概览 / Analysis Overview:
"""
        
        # 添加分析摘要
        if 'datasets_processed' in analysis_summary:
            content += f"• 处理数据集数量 / Datasets Processed: {analysis_summary['datasets_processed']}\n"
        if 'models_trained' in analysis_summary:
            content += f"• 训练模型数量 / Models Trained: {analysis_summary['models_trained']}\n"
        if 'eda_results' in analysis_summary:
            content += f"• EDA分析结果 / EDA Results: {analysis_summary['eda_results']}\n"
        
        content += """
分析内容 / Analysis Content:
1. 数据预处理与质量评估
2. 探索性数据分析与可视化
3. 影响因素统计分析
4. 机器学习模型构建与评估
5. SHAP可解释性分析
6. 多疾病关联分析
7. 预防建议生成

输出文件 / Output Files:
• 数据预处理报告
• EDA可视化图表
• 模型性能评估报告
• SHAP可解释性分析图表
• 多疾病风险分析图表
• WHO预防建议报告
• 个性化风险评估报告

技术特点 / Technical Features:
• 模块化设计，支持扩展
• 自动化分析流程
• 多算法模型对比
• 可解释性分析
• 个性化风险评估
• 循证医学建议

---
本报告由疾病预测与大数据分析系统自动生成
This report is automatically generated by the Disease Prediction and Big Data Analysis System
"""
        
        # 保存综合分析报告
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"Comprehensive_Analysis_Report_{timestamp}.txt"
        filepath = os.path.join(self.reports_dir, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content)
        
        print(f"📄 综合分析报告已保存到: {filepath}")
        
        return filepath 