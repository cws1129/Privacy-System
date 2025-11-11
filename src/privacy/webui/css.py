CSS = r"""
:root {
    /* 主色调 - 深蓝色系 */
    --primary-color: #0F4C81;        /* 主蓝色 */
    --primary-dark: #0A365C;         /* 深蓝 - 用于悬停状态 */
    --primary-light: #2C74B3;        /* 浅蓝 - 交互元素 */
    --primary-bg: #E6F0FA;           /* 浅蓝背景 */
    
    /* 辅助色 - 蓝色渐变 */
    --gradient-primary: linear-gradient(135deg, var(--primary-color), var(--primary-dark));
    --gradient-light: linear-gradient(135deg, var(--primary-light), var(--primary-color));
    
    /* 中性色 - 灰阶 */
    --text-primary: #2C3E50;         /* 主要文字 */
    --text-secondary: #6C7A89;       /* 次级文字 */
    --text-muted: #95A5A6;           /* 弱化文字 */
    --border-color: #B8C5D6;         /* 边框颜色 */
    --bg-light: #F5F8FA;             /* 浅灰背景 */
    --bg-card: #FFFFFF;              /* 卡片背景 */
    --bg-hover: #ECF0F1;             /* 悬停背景 */
    
    /* 功能色 */
    --success-color: #27AE60;        /* 成功色 */
    --warning-color: #F39C12;        /* 警告色 */
    --error-color: #E74C3C;          /* 错误色 */
    
    /* 阴影 */
    --shadow-sm: 0 2px 8px rgba(0, 0, 0, 0.08);
    --shadow-md: 0 4px 12px rgba(0, 0, 0, 0.12);
    --shadow-lg: 0 8px 24px rgba(0, 0, 0, 0.16);
    
    /* 尺寸 */
    --border-radius-sm: 4px;
    --border-radius-md: 6px;
    --border-radius-lg: 8px;
    --spacing-sm: 8px;
    --spacing-md: 16px;
    --spacing-lg: 24px;
    
    /* 字体 */
    --font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Microsoft YaHei", sans-serif;
    --font-size-sm: 12px;
    --font-size-base: 14px;
    --font-size-lg: 16px;
    --font-size-xl: 18px;
    --font-weight-normal: 400;
    --font-weight-medium: 500;
    --font-weight-semibold: 600;
}

/* 基础重置 */
* {
    box-sizing: border-box;
}

html, body {
    margin: 0 !important;
    padding: 0 !important;
    overflow-x: hidden !important;
    font-family: var(--font-family) !important;
    font-size: var(--font-size-base) !important;
    line-height: 1.5 !important;
    color: var(--text-primary) !important;
    background-color: var(--bg-light) !important;
}

/* 容器布局 */
.app.svelte-4a45dv.svelte-4a45dv {
    position: relative;
    margin: 0 !important;
    padding: var(--spacing-md) 0 !important;
    width: 100%;
    height: 100%;
    max-width: 100% !important;
    min-width: 1200px !important;
}

.gradio-container, .container {
    max-width: 100% !important;
    padding: 0 !important;
    margin: 0 !important;
}

/* 顶部导航栏 */
.sidebar-controls {
    padding: 15px var(--spacing-md);
    border-bottom: 1px solid var(--border-color);
    background: var(--gradient-primary);
    display: flex;
    align-items: center;
    justify-content: space-between;
    min-width: 1200px !important;
    height: 100px;
}

/* 用户状态区域 */
.user-status-column {
    display: flex;
    align-items: center;
    justify-content: center;
    min-height: 70px;
    background: transparent !important;
    border: none !important;
}

.user-status-column div {
    color: white !important;
    font-size: 15px !important;
    text-align: center;
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
}

/* 主容器 */
.main-container {
    height: calc(100vh - 120px);
    min-height: 600px;
    background-color: var(--bg-light);
    display: flex;
    overflow: hidden;
    min-width: 1200px !important;
}

/* 侧边栏 */
.sidebar {
    border-right: 1px solid var(--border-color);
    padding: var(--spacing-md);
    height: 100%;
    overflow-y: auto;
    transition: all 0.2s ease;
    background-color: var(--bg-card);
    box-shadow: 2px 0 5px rgba(0, 0, 0, 0.02);
    z-index: 10;
    min-width: 300px !important;
    flex-shrink: 0;
}

/* 侧边栏标题 */
.sidebar .gr-accordion-header {
    padding: var(--spacing-md) !important;
    font-weight: var(--font-weight-semibold) !important;
    color: var(--text-primary) !important;
    border-bottom: 2px solid var(--primary-color) !important;
    background: linear-gradient(135deg, var(--primary-bg), var(--bg-card)) !important;
    font-size: var(--font-size-xl) !important;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

.sidebar .gr-accordion-open .gr-accordion-header {
    background: var(--gradient-primary) !important;
    color: white !important;
    border-bottom: 2px solid var(--primary-light) !important;
}

/* 主内容区域 */
.main-content {
    padding: var(--spacing-md);
    height: 100%;
    overflow-y: auto;
    flex: 1;
    min-width: 800px !important;
}

/* 卡片样式 */
.card {
    height: 100%;
    box-sizing: border-box;
    background: var(--bg-card);
    border-radius: var(--border-radius-lg);
    box-shadow: var(--shadow-sm);
    transition: all 0.2s;
    padding: var(--spacing-lg);
    margin-bottom: var(--spacing-lg);
    border-top: 3px solid var(--primary-color);
    min-width: 0 !important;
}

.card:hover {
    box-shadow: var(--shadow-md);
}

/* 按钮样式 */
.primary-button {
    background: var(--gradient-primary) !important;
    color: white !important;
    border-radius: var(--border-radius-md) !important;
    padding: 10px 20px !important;
    font-weight: var(--font-weight-medium) !important;
    box-shadow: var(--shadow-sm);
    transition: all 0.2s;
    border: none !important;
}

.primary-button:hover {
    background: var(--gradient-light) !important;
    transform: translateY(-2px);
    box-shadow: var(--shadow-md);
}

.secondary-button {
    background-color: var(--bg-card) !important;
    color: var(--text-primary) !important;
    border-radius: var(--border-radius-md) !important;
    padding: 10px 20px !important;
    border: 1px solid var(--border-color) !important;
    transition: all 0.2s;
    font-weight: var(--font-weight-medium) !important;
}

.secondary-button:hover {
    background-color: var(--bg-hover) !important;
    border-color: var(--primary-light) !important;
    transform: translateY(-1px);
}

.stop-button {
    background-color: var(--error-color) !important;
    color: white !important;
    border-radius: var(--border-radius-md) !important;
    padding: 10px 20px !important;
    transition: all 0.2s;
    border: none !important;
    font-weight: var(--font-weight-medium) !important;
}

.stop-button:hover {
    background-color: #C0392B !important;
    transform: translateY(-2px);
    box-shadow: 0 4px 8px rgba(231, 76, 60, 0.2);
}

/* 表单元素 */
.gr-block {
    border: 1px solid var(--border-color) !important;
    border-radius: var(--border-radius-md) !important;
    padding: var(--spacing-md) !important;
    margin-bottom: var(--spacing-md) !important;
    background-color: var(--bg-card) !important;
    box-shadow: var(--shadow-sm);
}

.gr-box {
    border: 1px solid var(--border-color) !important;
    border-radius: var(--border-radius-md) !important;
    background-color: var(--bg-card) !important;
}

.gr-input, .gr-textbox {
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: var(--border-radius-sm) !important;
    padding: 8px 12px !important;
    transition: all 0.2s;
    font-size: var(--font-size-base) !important;
    height: 40px !important;
}

.gr-input:focus, .gr-textbox:focus {
    border-color: var(--primary-color) !important;
    box-shadow: 0 0 0 2px rgba(15, 76, 129, 0.2) !important;
    outline: none !important;
}

.gr-dropdown {
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: var(--border-radius-sm) !important;
    transition: all 0.2s;
    height: 40px !important;
}

.gr-dropdown:focus {
    border-color: var(--primary-color) !important;
    box-shadow: 0 0 0 2px rgba(15, 76, 129, 0.2) !important;
    outline: none !important;
}

/* 标签页 */
.gr-tabs {
    background-color: var(--bg-light) !important;
    border-radius: var(--border-radius-lg) var(--border-radius-lg) 0 0 !important;
    padding: var(--spacing-sm) var(--spacing-sm) 0 !important;
    margin-bottom: 0 !important;
    border-bottom: 1px solid var(--border-color) !important;
    min-width: 800px !important;
}

.gr-tab-item {
    padding: 12px 24px !important;
    border-radius: var(--border-radius-md) var(--border-radius-md) 0 0 !important;
    background-color: var(--bg-card) !important;
    margin-right: 4px !important;
    transition: all 0.2s;
    font-weight: var(--font-weight-medium) !important;
    color: var(--text-secondary) !important;
    border: 1px solid transparent !important;
    border-bottom: none !important;
}

.gr-tab-item.selected {
    background-color: var(--bg-card) !important;
    color: var(--primary-color) !important;
    font-weight: var(--font-weight-semibold) !important;
    border-color: var(--border-color) !important;
    border-bottom: 2px solid var(--primary-color) !important;
    margin-bottom: -1px !important;
}

/* 手风琴组件 */
.gr-accordion {
    background-color: var(--bg-card) !important;
    border-radius: var(--border-radius-md) !important;
    margin-bottom: var(--spacing-md) !important;
    border: 1px solid var(--border-color) !important;
    box-shadow: none !important;
    overflow: hidden;
}

.gr-accordion-header {
    padding: var(--spacing-md) !important;
    font-weight: var(--font-weight-medium) !important;
    color: var(--text-primary) !important;
    border-bottom: 1px solid var(--border-color) !important;
    background-color: var(--bg-light) !important;
}

.gr-accordion-open .gr-accordion-header {
    border-bottom: none !important;
}

.gr-accordion-content {
    padding: var(--spacing-md) !important;
    border-top: 1px solid var(--border-color) !important;
}

.gr-accordion-open {
    background-color: var(--primary-bg) !important;
}

/* 滑块 */
.gr-slider {
    background-color: var(--bg-light) !important;
    border-radius: var(--border-radius-sm) !important;
    padding: var(--spacing-sm) !important;
}

/* 复选框 */
.gr-checkbox {
    background-color: var(--bg-light) !important;
    border-radius: var(--border-radius-sm) !important;
    padding: var(--spacing-sm) !important;
}

.gr-checkbox input[type="checkbox"] {
    width: 16px !important;
    height: 16px !important;
    border-color: var(--border-color) !important;
}

.gr-checkbox input[type="checkbox"]:checked {
    background-color: var(--primary-color) !important;
    border-color: var(--primary-color) !important;
}

/* 布局 */
.gr-row {
    margin-bottom: var(--spacing-md) !important;
}

.gr-column {
    padding: 0 var(--spacing-sm) !important;
}

/* 标题 */
h1, h2, h3, h4 {
    color: var(--primary-color) !important;
    margin-bottom: var(--spacing-md) !important;
    font-weight: var(--font-weight-semibold) !important;
}

h1 { font-size: 20px !important; }
h2 { font-size: 18px !important; }
h3 { font-size: 16px !important; }

/* 语言选择器 */
.lang-selector {
    height: 70px !important;
    display: flex !important;
    align-items: center !important;
    background: var(--gradient-primary) !important;
    color: white !important;
    border: none !important;
}

.lang-selector .wrap {
    position: relative !important;
    height: 100% !important;
}

/* 隐藏不需要的元素 */
.icon-button-wrapper.top-panel.hide-top-corner.svelte-9lsba8 {
    display: none !important;
}

button.svelte-zxsjoa {
    cursor: default !important;
}

/* 用户管理区域 */
.user-management-area {
    display: flex;
    align-items: center;
    justify-content: flex-end;
}

/* 模态框 */
.modal-box {
    position: fixed;
    top: 50%;
    left: 50%;
    transform: translate(-50%, -50%);
    background: var(--bg-card);
    padding: 20px;
    border-radius: var(--border-radius-lg);
    box-shadow: var(--shadow-lg);
    z-index: 1000;
    max-width: 500px;
    width: 90%;
    border-top: 3px solid var(--primary-color);
}

.modal-box h3, .modal-box h4 {
    margin: 0 0 15px 0;
    color: var(--primary-color);
}

/* 数据预览弹窗 */
.modal-box .preview-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 15px;
    padding-bottom: 10px;
    border-bottom: 1px solid var(--border-color);
}

.modal-box .preview-controls {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-top: 15px;
    padding-top: 10px;
    border-top: 1px solid var(--border-color);
}

.modal-box .preview-nav {
    display: flex;
    gap: 10px;
}

.modal-box .preview-close {
    margin-left: auto;
    background: var(--error-color) !important;
    color: white !important;
    border: none !important;
    border-radius: var(--border-radius-sm) !important;
    width: 30px !important;
    height: 30px !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
}

.modal-box .preview-close:hover {
    background: #C0392B !important;
}

/* 紧凑下拉框 */
.compact-dropdown .wrap {
    max-height: 120px !important;
    overflow-y: auto !important;
}

.compact-dropdown .wrap .option {
    display: inline-block !important;
    width: auto !important;
    min-width: 120px !important;
    margin: 2px !important;
    padding: 4px 8px !important;
    border: 1px solid var(--border-color) !important;
    border-radius: var(--border-radius-sm) !important;
    background: var(--bg-light) !important;
    font-size: var(--font-size-sm) !important;
    line-height: 1.2 !important;
    transition: all 0.2s;
}

.compact-dropdown .wrap .option:hover {
    background: var(--primary-bg) !important;
    border-color: var(--primary-light) !important;
}

.compact-dropdown .wrap .option.selected {
    background: var(--primary-color) !important;
    color: white !important;
    border-color: var(--primary-color) !important;
}

/* 文本样式增强 */
span.svelte-g2oxp3, span.svelte-1w6vloh {
    font-family: var(--font-family) !important;
}

span.svelte-g2oxp3 {
    font-size: 1.1em;
    font-weight: var(--font-weight-semibold) !important;
}

span.svelte-1w6vloh {
    font-weight: var(--font-weight-semibold);
    font-size: var(--font-size-xl);
}

div.svelte-j9uq24 {
    margin-bottom: var(--spacing-md);
    font-family: var(--font-family) !important;
}

button.svelte-1tcem6n.svelte-1tcem6n {
    font-family: var(--font-family) !important;
    font-size: 1.1em;
    font-weight: var(--font-weight-semibold) !important;
}
.gradio-container.gradio-container-5-31-0 .contain span.svelte-g2oxp3 {
    font-weight: 600 !important;
    color: #1a1a1a !important;   
    text-shadow: 0 1px 1px rgba(0, 0, 0, 0.1) !important;
}
/* 响应式设计 */
@media (max-width: 768px) {
    .user-management-area {
        flex-direction: column;
        align-items: flex-end;
    }
    
    .user-status-column {
        min-height: 40px;
    }
}

@media (max-width: 1200px) {
    .app.svelte-4a45dv.svelte-4a45dv {
        overflow-x: auto !important;
    }
    
    .main-container {
        overflow-x: auto !important;
    }
}
"""