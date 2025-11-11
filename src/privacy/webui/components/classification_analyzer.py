from presidio_analyzer import AnalyzerEngine, RecognizerRegistry, PatternRecognizer, Pattern
from presidio_analyzer.nlp_engine import NlpEngineProvider
import re

class ClassificationAnalyzer:
    def __init__(self):
        self.analyzer = self.initialize_analyzer()
    
    def initialize_analyzer(self):
        """初始化分析器引擎"""
        try:
            # 配置NLP引擎（中英文模型）
            nlp_configuration = {
                "nlp_engine_name": "spacy",
                "models": [
                    {"lang_code": "en", "model_name": "en_core_web_lg"},
                    {"lang_code": "zh", "model_name": "zh_core_web_lg"}
                ]
            }
            provider = NlpEngineProvider(nlp_configuration=nlp_configuration)
            nlp_engine = provider.create_engine()

            # 初始化注册表，支持中英文
            registry = RecognizerRegistry(supported_languages=["en", "zh"])
            registry.load_predefined_recognizers()  # 加载预定义识别器

            # 1. 中文手机号识别器（11位数字，以1开头）
            chinese_phone_pattern = Pattern(
                name="chinese_phone",
                regex=r"1[3-9]\d{9}",
                score=0.9
            )
            phone_recognizer = PatternRecognizer(
                supported_entity="PHONE_NUMBER",
                patterns=[chinese_phone_pattern],
                supported_language="zh",
                context=["电话", "手机号", "手机号码", "联系电话"]
            )
            registry.add_recognizer(phone_recognizer)

            # 2. 中文邮箱识别器
            chinese_email_pattern = Pattern(
                name="chinese_email",
                regex=r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+",
                score=0.9
            )
            email_recognizer = PatternRecognizer(
                supported_entity="EMAIL_ADDRESS",
                patterns=[chinese_email_pattern],
                supported_language="zh",
                context=["邮箱", "电子邮件", "email"]
            )
            registry.add_recognizer(email_recognizer)

            # 3. 中文身份证识别器
            chinese_id_pattern = Pattern(
                name="chinese_id",
                regex=r"\d{17}[\dXx]",
                score=0.95
            )
            id_recognizer = PatternRecognizer(
                supported_entity="ID",
                patterns=[chinese_id_pattern],
                supported_language="zh",
                context=["身份证", "身份证号", "证件号"]
            )
            registry.add_recognizer(id_recognizer)

            # 4. 信用卡识别器
            credit_card_pattern = Pattern(
                name="credit_card",
                regex=r"(\d{4}[-\s]?){3}\d{4}",
                score=0.8
            )
            credit_card_recognizer = PatternRecognizer(
                supported_entity="CREDIT_CARD",
                patterns=[credit_card_pattern],
                supported_language="zh",
                context=["信用卡", "卡号", "银行卡"]
            )
            registry.add_recognizer(credit_card_recognizer)

            # 5. IP地址识别器
            ip_pattern = Pattern(
                name="ip_address",
                regex=r"(?<!\d)(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)(?!\d)",
                score=0.9
            )
            ip_recognizer = PatternRecognizer(
                supported_entity="IP_ADDRESS",
                patterns=[ip_pattern],
                supported_language="zh",
                context=["IP", "IP地址", "网络地址"]
            )
            registry.add_recognizer(ip_recognizer)

            # 6. URL识别器
            url_pattern = Pattern(
                name="url",
                regex=r"https?://[^\s]+",
                score=0.9
            )
            url_recognizer = PatternRecognizer(
                supported_entity="URL",
                patterns=[url_pattern],
                supported_language="zh",
                context=["网址", "链接", "URL"]
            )
            registry.add_recognizer(url_recognizer)

            # 7. 中文年龄识别器
            chinese_age_pattern = Pattern(
                name="chinese_age",
                regex=r"(?<!\d)([1-9][0-9]?|100)\s*岁(?!\d)",
                score=0.95
            )
            age_recognizer_zh = PatternRecognizer(
                supported_entity="AGE",
                patterns=[chinese_age_pattern],
                supported_language="zh",
                context=["年龄", "年纪", "岁", "今年", "已经"]
            )
            registry.add_recognizer(age_recognizer_zh)

            # 8. 中文性别识别器
            chinese_gender_pattern = Pattern(
                name="chinese_gender",
                regex=r"(男|女|男人|女人|男性|女性)",
                score=0.95
            )
            gender_recognizer_zh = PatternRecognizer(
                supported_entity="GENDER",
                patterns=[chinese_gender_pattern],
                supported_language="zh",
                context=["性别", "性", "是"]
            )
            registry.add_recognizer(gender_recognizer_zh)

            # 9. 英文年龄识别器
            english_age_pattern = Pattern(
                name="english_age",
                regex=r"(?<!\d)([1-9][0-9]?|100)\s*(years old|yrs?\.?)(?!\d)",
                score=0.95
            )
            age_recognizer_en = PatternRecognizer(
                supported_entity="AGE",
                patterns=[english_age_pattern],
                supported_language="en",
                context=["age", "years", "old", "is"]
            )
            registry.add_recognizer(age_recognizer_en)

            # 10. 英文性别识别器
            english_gender_pattern = Pattern(
                name="english_gender",
                regex=r"(?<!\w)(male|female)(?!\w)",
                score=0.95
            )
            gender_recognizer_en = PatternRecognizer(
                supported_entity="GENDER",
                patterns=[english_gender_pattern],
                supported_language="en",
                context=["gender", "sex", "is"]
            )
            registry.add_recognizer(gender_recognizer_en)

            # 创建分析器引擎
            analyzer = AnalyzerEngine(
                registry=registry,
                nlp_engine=nlp_engine,
                supported_languages=["en", "zh"]
            )
            return analyzer
            
        except Exception as e:
            print(f"初始化分析器失败: {e}")
            # 返回一个基础的分析器
            return AnalyzerEngine()

    def analyze_text(self, text: str, language: str):
        """分析文本中的敏感信息"""
        try:
            results = self.analyzer.analyze(text=text, language=language)
            
            # 用于跟踪已处理的文本位置，避免重复识别
            processed_positions = set()
            analyzed_results = []
            
            # 按置信度排序，优先处理高置信度的结果
            sorted_results = sorted(results, key=lambda x: x.score, reverse=True)
            
            for result in sorted_results:
                entity_type = result.entity_type
                start = result.start
                end = result.end
                score = result.score
                entity_value = text[start:end]
                
                # 检查这个位置是否已经被更高置信度的实体处理过
                position_overlap = False
                for pos in range(start, end):
                    if pos in processed_positions:
                        position_overlap = True
                        break
                
                # 如果位置已被处理，跳过这个结果
                if position_overlap:
                    continue
                
                # 标记这些位置为已处理
                for pos in range(start, end):
                    processed_positions.add(pos)
                
                # 敏感级别分类
                if entity_type in ["CREDIT_CARD", "US_SSN", "ID","PHONE_NUMBER"]:
                    sensitivity_level = "HIGH"
                elif entity_type in ["PERSON",  "EMAIL_ADDRESS", "LOCATION", "AGE", "GENDER"]:
                    sensitivity_level = "MEDIUM"
                else:
                    sensitivity_level = "LOW"
                
                analyzed_results.append({
                    "entity_type": entity_type,
                    "value": entity_value,
                    "start_position": start,
                    "end_position": end,
                    "confidence_score": round(score, 3),
                    "sensitivity_level": sensitivity_level
                })
            
            # 按原始位置排序结果
            analyzed_results.sort(key=lambda x: x["start_position"])
            return analyzed_results
            
        except Exception as e:
            print(f"分析文本时出错: {e}")
            return []