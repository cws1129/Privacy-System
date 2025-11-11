import json
from typing import TYPE_CHECKING
import re

from ...extras.packages import is_gradio_available
from .classification_analyzer import ClassificationAnalyzer

if is_gradio_available():
    import gradio as gr

if TYPE_CHECKING:
    from gradio.components import Component

    from ..engine import Engine

def create_classification_tab(engine: "Engine") -> dict[str, "Component"]:
    elem_dict = {}
    
    # 初始化分类分级分析器
    analyzer = ClassificationAnalyzer()
    
    with gr.Column(elem_classes="card"):
        gr.Markdown("### 分类分级识别")
        gr.Markdown("输入文本内容，系统将自动识别其中的敏感信息并进行分类分级")
        
        with gr.Row():
            with gr.Column(scale=1):
                language = gr.Dropdown(
                    choices=["自动检测", "中文", "英文"],
                    value="自动检测",
                    label="语言选择"
                )
                analyze_btn = gr.Button("开始分析", variant="primary", size="lg")
                clear_btn = gr.Button("清空", variant="secondary")
            
            with gr.Column(scale=2):
                input_text = gr.Textbox(
                    label="输入文本",
                    placeholder="请输入需要分析的文本内容...",
                    lines=8,
                    max_lines=15
                )
        
        with gr.Row():
            with gr.Column():
                results_json = gr.JSON(
                    label="识别结果详情",
                    visible=True
                )
        
        with gr.Row():
            with gr.Column():
                summary_md = gr.Markdown(
                    label="分析摘要",
                    value="等待分析..."
                )
        
        # 统计信息
        with gr.Row():
            with gr.Column():
                stats_html = gr.HTML(
                    value="<div style='padding: 10px; background: #f5f5f5; border-radius: 5px;'>"
                          "<h4>统计信息</h4>"
                          "<p>等待分析...</p>"
                          "</div>"
                )

    def analyze_text(text, lang_choice):
        if not text.strip():
            return {
                results_json: {},
                summary_md: "❌ 请输入要分析的文本内容",
                stats_html: "<div style='padding: 10px; background: #f5f5f5; border-radius: 5px;'>"
                           "<h4>统计信息</h4><p>无数据</p></div>"
            }
        
        try:
            # 确定语言
            if lang_choice == "自动检测":
                # 简单的语言检测：如果包含中文字符则认为是中文
                if re.search(r'[\u4e00-\u9fff]', text):
                    lang = "zh"
                else:
                    lang = "en"
            elif lang_choice == "中文":
                lang = "zh"
            else:
                lang = "en"
            
            # 分析文本
            results = analyzer.analyze_text(text, lang)
            
            # 生成摘要
            summary_lines = ["## 📊 分析摘要"]
            if results:
                summary_lines.append(f"**识别到 {len(results)} 个敏感实体**")
                
                # 按敏感级别统计
                level_count = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
                type_count = {}
                
                for result in results:
                    level_count[result["sensitivity_level"]] += 1
                    entity_type = result["entity_type"]
                    type_count[entity_type] = type_count.get(entity_type, 0) + 1
                
                summary_lines.append("\n### 敏感级别分布")
                for level, count in level_count.items():
                    if count > 0:
                        level_icon = "🔴" if level == "HIGH" else "🟡" if level == "MEDIUM" else "🟢"
                        summary_lines.append(f"- {level_icon} {level}: {count} 个")
                
                summary_lines.append("\n### 实体类型分布")
                for entity_type, count in type_count.items():
                    summary_lines.append(f"- `{entity_type}`: {count} 个")
                
                # 高敏感实体提醒
                high_entities = [r for r in results if r["sensitivity_level"] == "HIGH"]
                if high_entities:
                    summary_lines.append("\n### ⚠️ 高敏感实体提醒")
                    for entity in high_entities[:3]:  # 显示前3个
                        summary_lines.append(f"- `{entity['entity_type']}`: `{entity['value']}`")
                
            else:
                summary_lines.append("✅ 未发现敏感信息")
            
            # 生成统计信息HTML
            stats_content = ["<h4>统计信息</h4>"]
            if results:
                total_chars = len(text)
                sensitive_chars = sum(len(result["value"]) for result in results)
                coverage_rate = (sensitive_chars / total_chars) * 100 if total_chars > 0 else 0
                
                stats_content.extend([
                    f"<p>📝 文本长度: {total_chars} 字符</p>",
                    f"<p>🔍 敏感信息覆盖率: {coverage_rate:.1f}%</p>",
                    f"<p>🎯 识别实体数: {len(results)} 个</p>",
                    f"<p>📊 语言: {'中文' if lang == 'zh' else '英文'}</p>"
                ])
            else:
                stats_content.append("<p>📝 未发现敏感信息</p>")
            
            return {
                results_json: results,
                summary_md: "\n".join(summary_lines),
                stats_html: f"<div style='padding: 10px; background: #f5f5f5; border-radius: 5px;'>{''.join(stats_content)}</div>"
            }
            
        except Exception as e:
            error_msg = f"❌ 分析过程中出现错误: {str(e)}"
            return {
                results_json: {},
                summary_md: error_msg,
                stats_html: "<div style='padding: 10px; background: #f5f5f5; border-radius: 5px;'>"
                           "<h4>统计信息</h4><p>分析错误</p></div>"
            }
    
    def clear_all():
        return {
            input_text: "",
            results_json: {},
            summary_md: "等待分析...",
            stats_html: "<div style='padding: 10px; background: #f5f5f5; border-radius: 5px;'>"
                       "<h4>统计信息</h4><p>等待分析...</p></div>"
        }
    
    # 绑定事件
    analyze_btn.click(
        analyze_text,
        inputs=[input_text, language],
        outputs=[results_json, summary_md, stats_html]
    )
    
    clear_btn.click(
        clear_all,
        outputs=[input_text, results_json, summary_md, stats_html]
    )
    
    # 添加到元素字典
    elem_dict.update({
        "language": language,
        "input_text": input_text,
        "analyze_btn": analyze_btn,
        "clear_btn": clear_btn,
        "results_json": results_json,
        "summary_md": summary_md,
        "stats_html": stats_html
    })
    
    return elem_dict