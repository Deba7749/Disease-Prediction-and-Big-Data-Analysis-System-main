"""
疾病预测与大数据分析主程序
整合所有模块的完整分析流程
"""

from typing import Optional, Dict
from .data.processor import DataProcessor
from .analysis.eda import EDAAnalyzer
from .analysis.feature_analysis import FeatureAnalyzer
from .analysis.multi_disease import MultiDiseaseAnalyzer
from .models.ml_models import MLModelManager
from .interpretation.shap_analyzer import SHAPAnalyzer
from .visualization.visualizer import Visualizer
from .reports.generator import ReportGenerator
from .config.settings import DISEASE_CONFIGS
from .utils.common import AnalysisTimer, print_section_header, log_analysis_step

class DiseaseAnalysisSystem:
    """疾病分析系统主类"""
    
    def __init__(self):
        self.data_processor = DataProcessor()
        self.eda_analyzer = EDAAnalyzer()
        self.feature_analyzer = FeatureAnalyzer()
        self.multi_disease_analyzer = MultiDiseaseAnalyzer()
        self.ml_manager = MLModelManager()
        self.shap_analyzer = SHAPAnalyzer()
        self.visualizer = Visualizer()
        self.report_generator = ReportGenerator()
        self.timer = AnalysisTimer()
        
    def run_complete_analysis(self, file_paths: Optional[Dict[str, str]] = None):
        """运行完整分析流程"""
        print("🚀 开始疾病预测与大数据分析...")
        self.timer.start()
        
        try:
            # 1. 数据加载和预处理
            self._load_and_preprocess_data(file_paths)
            self.timer.step("数据加载和预处理")
            
            # 2. 探索性数据分析
            self._run_eda_analysis()
            self.timer.step("探索性数据分析")
            
            # 3. 特征分析
            self._run_feature_analysis()
            self.timer.step("特征分析")
            
            # 4. 机器学习建模
            self._run_ml_modeling()
            self.timer.step("机器学习建模")
            
            # 5. SHAP分析
            self._run_shap_analysis()
            self.timer.step("SHAP可解释性分析")
            
            # 6. 多疾病关联分析
            self._run_multi_disease_analysis()
            self.timer.step("多疾病关联分析")
            
            # 7. 生成报告
            self._generate_reports()
            self.timer.step("报告生成")
            
            # 完成分析
            total_time = self.timer.finish()
            self._print_completion_summary()
            
        except Exception as e:
            print(f"❌ 分析过程中出现错误: {e}")
            raise
    
    def _load_and_preprocess_data(self, file_paths: Optional[Dict[str, str]]):
        """数据加载和预处理"""
        print_section_header("第一步：数据加载和预处理")
        
        # 加载数据
        self.data_processor.load_data(file_paths)
        
        # 预处理所有数据集
        self.data_processor.preprocess_all_datasets()
        
        log_analysis_step("数据预处理完成", f"处理了{len(self.data_processor.processed_datasets)}个数据集")
    
    def _run_eda_analysis(self):
        """探索性数据分析"""
        print_section_header("第二步：探索性数据分析")
        
        eda_results = {}
        for dataset_key in self.data_processor.processed_datasets.keys():
            # 获取数据和目标列
            data = self.data_processor.get_processed_data(dataset_key)
            target_col = DISEASE_CONFIGS.get(dataset_key, {}).get('target_col', 'target')
            dataset_name = DISEASE_CONFIGS.get(dataset_key, {}).get('display_name', dataset_key)
            
            # 进行EDA分析
            results = self.eda_analyzer.analyze_dataset(data, target_col, dataset_name)
            eda_results[dataset_name] = results
        
        # 数据集比较分析
        if len(eda_results) > 1:
            self.eda_analyzer.compare_datasets(eda_results)
            
        log_analysis_step("EDA分析完成", f"分析了{len(eda_results)}个数据集")
    
    def _run_feature_analysis(self):
        """特征分析"""
        print_section_header("第三步：特征分析")
        
        for dataset_key in self.data_processor.processed_datasets.keys():
            data = self.data_processor.get_processed_data(dataset_key)
            target_col = DISEASE_CONFIGS.get(dataset_key, {}).get('target_col', 'target')
            dataset_name = DISEASE_CONFIGS.get(dataset_key, {}).get('display_name', dataset_key)
            
            # 进行特征分析
            self.feature_analyzer.analyze_features(data, target_col, dataset_name)
            
        log_analysis_step("特征分析完成", "完成了影响因素统计检验")
    
    def _run_ml_modeling(self):
        """机器学习建模"""
        print_section_header("第四步：机器学习建模")
        
        for dataset_key in self.data_processor.processed_datasets.keys():
            data = self.data_processor.get_processed_data(dataset_key)
            target_col = DISEASE_CONFIGS.get(dataset_key, {}).get('target_col', 'target')
            dataset_name = DISEASE_CONFIGS.get(dataset_key, {}).get('display_name', dataset_key)
            
            # 构建模型
            model_results = self.ml_manager.build_models(data, target_col, dataset_name)
            
            # 可视化模型性能
            self.visualizer.plot_model_comparison(model_results, dataset_name)
            
        log_analysis_step("机器学习建模完成", f"训练了{len(self.ml_manager.models)}个最佳模型")
    
    def _run_shap_analysis(self):
        """SHAP可解释性分析"""
        print_section_header("第五步：SHAP可解释性分析")
        
        shap_analysis_count = 0
        for dataset_key in self.data_processor.processed_datasets.keys():
            dataset_name = DISEASE_CONFIGS.get(dataset_key, {}).get('display_name', dataset_key)
            if dataset_name in self.ml_manager.models:
                try:
                    data = self.data_processor.get_processed_data(dataset_key)
                    target_col = DISEASE_CONFIGS.get(dataset_key, {}).get('target_col', 'target')
                    
                    print(f"\n开始对 {dataset_name} 进行SHAP分析...")
                    
                    # 获取特征和模型
                    X, y = self.data_processor.get_feature_target_split(dataset_key, target_col)
                    model_info = self.ml_manager.models[dataset_name]  # 使用dataset_name而不是dataset_key
                    model = model_info['model']
                    
                    print(f"模型类型: {type(model).__name__}")
                    print(f"数据形状: {X.shape}")
                    
                    # 分割训练测试集用于SHAP分析
                    from sklearn.model_selection import train_test_split
                    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
                    
                    print(f"SHAP分析数据 - 训练集: {X_train.shape}, 测试集: {X_test.shape}")
                    
                    # 进行SHAP分析 - 生成所有SHAP图表
                    shap_values, explainer = self.shap_analyzer.analyze_model(
                        model, X_train, X_test, X.columns.tolist(), dataset_name
                    )
                    
                    print(f"✅ {dataset_name} SHAP分析完成")
                    shap_analysis_count += 1
                    
                except Exception as e:
                    print(f"❌ {dataset_name} SHAP分析失败: {e}")
                    import traceback
                    traceback.print_exc()
            else:
                print(f"⚠️  跳过 {dataset_name}：未找到训练好的模型")
                
        if shap_analysis_count > 0:
            log_analysis_step("SHAP分析完成", f"完成了{shap_analysis_count}个数据集的模型可解释性分析")
            print(f"\n🐝 SHAP蜂群图和其他SHAP图表已保存到 outputs/[dataset_name]/shap/ 文件夹")
        else:
            print("⚠️  没有完成任何SHAP分析")
    
    def _run_multi_disease_analysis(self):
        """多疾病关联分析"""
        print_section_header("第六步：多疾病关联分析")
        
        # 进行多疾病风险分析
        risk_results = self.multi_disease_analyzer.analyze_multi_disease_risk()
        
        log_analysis_step("多疾病分析完成", "完成了综合风险评估")
    
    def _generate_reports(self):
        """生成报告"""
        print_section_header("第七步：报告生成")
        
        # 生成预防建议报告
        who_report_path = self.report_generator.generate_prevention_recommendations()
        
        # 生成EDA摘要
        for dataset_name in self.eda_analyzer.analysis_results.keys():
            summary = self.eda_analyzer.generate_eda_summary(dataset_name)
            print(summary)
        
        # 生成综合分析报告
        analysis_summary = self.get_analysis_summary()
        comprehensive_report_path = self.report_generator.generate_comprehensive_analysis_report(analysis_summary)
        
        # 生成示例个性化报告
        self._generate_sample_personalized_reports()
        
        log_analysis_step("报告生成完成", f"生成了预防建议、综合分析报告和个性化报告")
        
        # 打印报告文件位置
        print(f"\n📁 报告文件位置:")
        print(f"• WHO预防建议: {who_report_path}")
        print(f"• 综合分析报告: {comprehensive_report_path}")
        print(f"• 所有报告文件保存在: {self.report_generator.reports_dir}")
    
    def _generate_sample_personalized_reports(self):
        """生成示例个性化报告"""
        print_section_header("生成示例个性化报告")
        
        # 生成不同风险等级的示例报告
        sample_cases = [
            {
                'patient_id': 'P001',
                'risk_probability': 0.15,
                'feature_contributions': [('age', 0.05), ('bmi', 0.03), ('exercise', -0.02)]
            },
            {
                'patient_id': 'P002', 
                'risk_probability': 0.45,
                'feature_contributions': [('hypertension', 0.15), ('age', 0.12), ('smoking', 0.08)]
            },
            {
                'patient_id': 'P003',
                'risk_probability': 0.78,
                'feature_contributions': [('diabetes', 0.25), ('hypertension', 0.18), ('age', 0.15), ('obesity', 0.12)]
            }
        ]
        
        for case in sample_cases:
            self.report_generator.generate_personalized_report(
                case['risk_probability'],
                case['feature_contributions'],
                case['patient_id']
            )
    
    def _print_completion_summary(self):
        """打印完成总结"""
        print_section_header("🎉 分析完成总结", "=", 80)
        
        print("""
✅ 已完成的分析内容:
1. 📊 数据加载和质量评估
2. 🔍 探索性数据分析与可视化
3. 📈 影响因素统计分析
4. 🤖 多种机器学习模型构建与评估
5. 🎯 SHAP可解释性分析
6. 🔗 多疾病关联分析
7. 📋 预防建议报告生成

📁 Generated output files (in outputs/ folder):
""")
        
        # List generated files
        datasets = list(self.data_processor.processed_datasets.keys())
        for dataset_key in datasets:
            dataset_name = DISEASE_CONFIGS.get(dataset_key, {}).get('display_name', dataset_key)
            print(f"• outputs/{dataset_name}_eda_analysis.png - Exploratory data analysis")
            print(f"• outputs/{dataset_name}_model_comparison.png - Model performance comparison")
            print(f"• outputs/{dataset_name}_shap_analysis.png - SHAP interpretability analysis")
        
        print("• outputs/datasets_comparison.png - Dataset comparison analysis")
        print("• outputs/multi_disease_risk_analysis.png - Multi-disease risk analysis")
        
        print("""
🎯 Key findings:
• Model performance evaluation completed, best models identified
• Feature importance ranking generated
• Personalized risk assessment framework established
• Prevention recommendations based on data analysis results

💡 All results saved as image files in outputs/ folder, ready for academic reports and math modeling competitions!
""")
    
    def get_analysis_summary(self) -> Dict:
        """获取分析摘要"""
        return {
            'datasets_processed': len(self.data_processor.processed_datasets),
            'models_trained': len(self.ml_manager.models),
            'eda_results': len(self.eda_analyzer.analysis_results),
            'feature_analysis_results': len(self.feature_analyzer.analysis_results),
            'data_quality_reports': self.data_processor.quality_reports
        }

def main():
    """主函数 - 用于直接运行分析"""
    # 创建分析系统
    system = DiseaseAnalysisSystem()
    
    # 运行完整分析（使用示例数据）
    system.run_complete_analysis()
    
    # 如果要使用真实数据文件，请提供文件路径:
    # file_paths = {
    #     'heart': 'heart.csv',
    #     'stroke': 'stroke.csv', 
    #     'cirrhosis': 'cirrhosis.csv'
    # }
    # system.run_complete_analysis(file_paths)

if __name__ == "__main__":
    main() 