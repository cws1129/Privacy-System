import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import os
import platform

from ..extras.misc import fix_proxy, is_env_enabled
from ..extras.packages import is_gradio_available
from .common import save_config
from .components import (
    create_chat_box,
    create_eval_tab,
    create_export_tab,
    create_footer,
    create_infer_tab,
    create_top,
    create_train_tab,
    create_classification_tab,
)
from .css import CSS
from .engine import Engine
from .components.user_manager import user_manager  # 导入用户管理器

logo_path = os.path.join(os.path.dirname(__file__), "logo.png")

if is_gradio_available():
    import gradio as gr


def create_ui(demo_mode: bool = False) -> "gr.Blocks":
    engine = Engine(demo_mode=demo_mode, pure_chat=False)
    hostname = os.getenv("HOSTNAME", os.getenv("COMPUTERNAME", platform.node())).split(".")[0]

    with gr.Blocks(
        title=f"Privacy Web ({hostname})", 
        css=CSS,
        theme=gr.themes.Default(
            primary_hue="blue",
            secondary_hue="blue",
            neutral_hue="gray",
        )
    ) as demo:
        # 状态变量
        sidebar_expanded = gr.State(True)
        current_user = gr.State("")  # 当前登录用户
        is_vip_user = gr.State(False)  # 是否是VIP用户
        
        # 顶部状态栏
        with gr.Row(elem_classes="sidebar-controls"):
            # 左侧logo和标题
            with gr.Column(scale=3):
                with gr.Row():
                    with gr.Column(scale=1, min_width=80):
                        logo = gr.Image(
                            value=logo_path,
                            show_label=False,
                            interactive=False,
                            elem_classes="logo",
                            height=60,
                            width=60,
                            container=False, 
                            show_download_button=False,
                            show_fullscreen_button=False
                        )
                    with gr.Column(scale=9, min_width=200):
                        gr.HTML("""
                            <div style="display: flex; align-items: center; height: 100%; color: white; font-weight: 600; font-size: 20px; white-space: nowrap ">
                                面向大模型的全流程数据隐私合规系统
                            </div>
                        """)
            with gr.Column(scale=3):
                gr.HTML("")
            # 用户管理区域 - 修改布局结构
            with gr.Column(scale=3, elem_classes="user-management-area"):
                with gr.Row():
                    # 语言选择
                    with gr.Column(scale=0.3, min_width=60):
                        lang = gr.Dropdown(
                            choices=["en", "ru", "zh", "ko", "ja"], 
                            value=None, 
                            show_label=False,
                            elem_classes="lang-selector"
                        )
                    
                    # 用户状态显示 
                    with gr.Column(scale=0.2, min_width=60, elem_classes="user-status-column"):
                        user_status = gr.HTML(
                            value="<div style='color: white; font-size: 15px; text-align: center;'>游客状态</div>",
                            visible=True
                        )
                    
                    # 用户管理下拉菜单
                    with gr.Column(scale=0.5, min_width=80):
                        user_dropdown = gr.Dropdown(
                            choices=["登录/注册", "个人中心", "充值VIP", "退出登录"],
                            value="登录/注册",
                            label="用户管理",
                            show_label=False,
                            interactive=True,
                            elem_classes="lang-selector"  
                        )
                
                # 先添加基础元素到manager
                engine.manager.add_elems("top", dict(
                    lang=lang,
                    current_user=current_user,
                    is_vip_user=is_vip_user
                ))

        # 用户管理模态框 - 只包含登录和注册标签页
        with gr.Column(visible=False, elem_classes="modal-box") as user_modal:
            with gr.Row():
                gr.HTML("<h3>用户管理</h3>")
                close_user_modal = gr.Button("关闭", size="sm")
            
            with gr.Tabs() as user_modal_tabs:
                # 登录标签页
                with gr.TabItem("登录") as login_tab:
                    with gr.Column():
                        login_username = gr.Textbox(label="用户名", placeholder="请输入用户名")
                        login_password = gr.Textbox(label="密码", placeholder="请输入密码", type="password")
                        login_btn = gr.Button("登录", variant="primary")
                        login_result = gr.HTML()
                
                # 注册标签页
                with gr.TabItem("注册"):
                    with gr.Column():
                        reg_username = gr.Textbox(label="用户名", placeholder="请输入用户名")
                        reg_password = gr.Textbox(label="密码", placeholder="请输入密码", type="password")
                        reg_email = gr.Textbox(label="邮箱", placeholder="请输入邮箱（可选）")
                        reg_btn = gr.Button("注册", variant="primary")
                        reg_result = gr.HTML()

        # 充值VIP模态框
        with gr.Column(visible=False, elem_classes="modal-box") as vip_modal:
            with gr.Row():
                gr.HTML("<h3>充值VIP</h3>")
                close_vip_modal = gr.Button("关闭", size="sm")
            
            with gr.Column():
                vip_info = gr.HTML("<p>成为VIP用户即可解锁全部功能</p>")
                recharge_amount = gr.Radio(
                    choices=["月卡 ¥99", "季卡 ¥249", "年卡 ¥899"],
                    value="月卡 ¥99",
                    label="选择套餐"
                )
                recharge_btn = gr.Button("申请充值", variant="primary")
                recharge_result = gr.HTML()

        # 错误提示模态框
        with gr.Column(visible=False, elem_classes="modal-box") as error_modal:
            with gr.Row():
                gr.HTML("<h3 style='color: #d9534f;'>提示</h3>")
                close_error_modal = gr.Button("关闭", size="sm")
            error_message = gr.HTML()

        # 个人中心模态框
        with gr.Column(visible=False, elem_classes="modal-box") as user_info_modal:
            with gr.Row():
                gr.HTML("<h3>个人中心</h3>")
                close_user_info_modal = gr.Button("关闭", size="sm")
            
            with gr.Column():
                user_info_display = gr.HTML()  
                vip_renew_btn = gr.Button("续费VIP", variant="primary")  

        # 主布局容器
        with gr.Row(elem_classes="main-container"):
            # 左侧边栏 - Model Configuration
            with gr.Column(
                scale=1 if sidebar_expanded.value else 0, 
                visible=sidebar_expanded.value,
                elem_classes="sidebar"
            ) as sidebar:
                # 创建顶部配置并添加到manager
                top_elems = create_top(lang)
                engine.manager.add_elems("top", top_elems)
            
            # 右侧主内容区域
            with gr.Column(scale=3, elem_classes="main-content"):
                lang: gr.Dropdown = engine.manager.get_elem_by_id("top.lang")

                # 标签页区域
                with gr.Tabs(elem_classes="gr-tabs"):
                    with gr.TabItem("模型微调", elem_classes="gr-tab-item"):
                        with gr.Column(elem_classes="card"):
                            engine.manager.add_elems("train", create_train_tab(engine))

                    with gr.TabItem("模型评估", elem_classes="gr-tab-item"):
                        with gr.Column(elem_classes="card"):
                            engine.manager.add_elems("eval", create_eval_tab(engine))

                    with gr.TabItem("实时对话", elem_classes="gr-tab-item"):
                        with gr.Column(elem_classes="card"):
                            engine.manager.add_elems("infer", create_infer_tab(engine))
                            
                    with gr.TabItem("分类分级识别", elem_classes="gr-tab-item"):
                        with gr.Column(elem_classes="card"):
                            engine.manager.add_elems("classification", create_classification_tab(engine))

                    if not demo_mode:
                        with gr.TabItem("导出模型", elem_classes="gr-tab-item"):
                            with gr.Column(elem_classes="card"):
                                engine.manager.add_elems("export", create_export_tab(engine))

                # 底部区域
                with gr.Column(elem_classes="card"):
                    engine.manager.add_elems("footer", create_footer())

        # 用户管理相关事件处理
        def open_user_modal(choice, current_user, current_is_vip_user, current_user_status):
            # 游客状态处理（未登录）
            if not current_user:
                if choice in ["登录/注册", "个人中心"]:
                    return [
                        current_user,  
                        current_is_vip_user, 
                        current_user_status,  # 保持原有状态
                        gr.update(visible=True),    
                        gr.update(visible=False),   
                        gr.update(visible=False),   
                        gr.update(visible=False),
                        gr.update(value=""),
                        gr.update(value=""),  
                        gr.update(value=""),  
                        gr.update(value=""),  
                        gr.update(value=""),  
                        gr.update(value=""),  
                        gr.update(value=""),  
                        gr.update(value="")   
                    ]
                elif choice == "充值VIP":
                    # 游客点击充值VIP，显示用户管理模态框（登录注册）
                    return [
                        current_user,
                        current_is_vip_user,
                        current_user_status,
                        gr.update(visible=True), 
                        gr.update(visible=False), 
                        gr.update(visible=False), 
                        gr.update(visible=False), 
                        gr.update(value=""),      
                        gr.update(value=""),  
                        gr.update(value=""),  
                        gr.update(value=""),  
                        gr.update(value=""),  
                        gr.update(value=""),  
                        gr.update(value=""),  
                        gr.update(value="")   
                    ]
                elif choice == "退出登录":
                    return [
                        current_user,
                        current_is_vip_user,
                        current_user_status,
                        gr.update(visible=True),
                        gr.update(visible=False),
                        gr.update(visible=False),
                        gr.update(visible=False),
                        gr.update(value=""),
                        gr.update(value=""),  
                        gr.update(value=""),  
                        gr.update(value=""),  
                        gr.update(value=""),  
                        gr.update(value=""),  
                        gr.update(value=""),  
                        gr.update(value="")   
                    ]
            # 登录状态处理
            else:
                if choice == "个人中心":
                    user_info = user_manager.get_user_info(current_user)
                    if not user_info:  
                        return show_error_modal("用户信息获取失败")
                    
                    vip_status = "已开通" if user_info.get("vip", False) else "未开通"
                    application_status = "已申请" if user_info.get("vip_application", 0) == 1 else "未申请"
                    
                    user_info_html = f"""
                    <div style='padding: 10px;'>
                        <p>用户名: {current_user}</p>
                        <p>VIP状态: {vip_status}</p>
                        <p>VIP申请状态: {application_status}</p>
                        <p>账户余额: {user_info.get('balance', 0.0)}元</p>
                    </div>
                    """
                    return [
                        current_user,  
                        current_is_vip_user,  
                        current_user_status,
                        gr.update(visible=False),   
                        gr.update(visible=False),   
                        gr.update(visible=True),    
                        gr.update(visible=False),
                        gr.update(value=user_info_html),
                        gr.update(),  
                        gr.update(),  
                        gr.update(),  
                        gr.update(),  
                        gr.update(),  
                        gr.update(),  
                        gr.update()   
                    ]
                elif choice == "充值VIP":
                    # 用户点击充值VIP，显示VIP充值模态框
                    return [
                        current_user,
                        current_is_vip_user,
                        current_user_status,
                        gr.update(visible=False), 
                        gr.update(visible=True),  
                        gr.update(visible=False), 
                        gr.update(visible=False), 
                        gr.update(value=""),       
                        gr.update(),  
                        gr.update(),  
                        gr.update(),  
                        gr.update(),  
                        gr.update(),  
                        gr.update(),  
                        gr.update()   
                    ]
                elif choice == "退出登录":
                    return [
                        "", 
                        False,  
                        gr.update(value="<div style='color: white; font-size: 5; text-align: center;'>游客状态</div>"),
                        gr.update(visible=False),
                        gr.update(visible=False),
                        gr.update(visible=False),
                        gr.update(visible=False),
                        gr.update(value=""),
                        gr.update(value=""),  
                        gr.update(value=""),  
                        gr.update(value=""),  
                        gr.update(value=""),  
                        gr.update(value=""),  
                        gr.update(value=""),  
                        gr.update(value="")   
                    ]
            # 默认情况：隐藏所有模态框
            return [
                current_user,
                current_is_vip_user,
                current_user_status,
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(value=""),
                gr.update(value=""),  
                gr.update(value=""),  
                gr.update(value=""),  
                gr.update(value=""),  
                gr.update(value=""),  
                gr.update(value=""),  
                gr.update(value="")   
            ]
        
        def show_error_modal(message):
            return (
                gr.Column(visible=True),
                f"<div style='color: #d9534f; font-size: 16px; padding: 20px; text-align: center;'>{message}</div>"
            )
        
        def handle_login(username, password):
            if not username or not password:
                gr.Warning("请输入用户名和密码")
                return "<div style='color: red;'>请输入用户名和密码</div>"
            
            if user_manager.login_user(username, password):
                is_vip = user_manager.is_vip(username)
                vip_text = "VIP用户" if is_vip else "普通用户"
                status_html = f"<div style='color: white; font-size: 15px; text-align: center;'>欢迎 {username} ({vip_text})</div>"

                return (
                    "<div style='color: green;'>登录成功！</div>",
                    username,
                    is_vip,  
                    status_html,  
                    gr.Column(visible=False)
                )
            else:
                gr.Warning("用户名或密码错误，请重新输入")  
                # 登录失败时，只更新登录结果，保持用户状态不变
                return (
                    "<div style='color: red;'>用户名或密码错误</div>",
                    gr.update(),  # current_user 保持不变
                    gr.update(),  # is_vip_user 保持不变  
                    gr.update(),  # user_status 保持不变
                    gr.update()   # user_modal 保持不变，让用户继续尝试
                )
        
        def handle_register(username, password, email):
            if not username or not password:
                gr.Warning("请输入用户名和密码")  
                return "<div style='color: red;'>请输入用户名和密码</div>"
            
            if user_manager.register_user(username, password, email):
                return (
                    "<div style='color: green;'>注册成功！请登录。</div>",
                    gr.Column(visible=True)
                )
            else:
                gr.Warning("用户名已存在，请更换用户名")  
                return "<div style='color: red;'>用户名已存在</div>"
        
        def handle_recharge(username, amount_choice, current_user_status):
            if not username:
                return show_error_modal("请先登录")
            
            # 解析金额
            amount_map = {
                "月卡 ¥99": 99.0,
                "季卡 ¥249": 249.0,
                "年卡 ¥899": 899.0
            }
            amount = amount_map.get(amount_choice, 99.0)
            
            if user_manager.apply_vip(username, amount):
                gr.Warning("VIP申请已提交，等待管理员审核")
                return (
                    "<div style='color: green;'>申请成功！请等待管理员审核。</div>",
                    is_vip_user,  
                    current_user_status,  
                    gr.Column(visible=False)
                )
            else:
                gr.Warning("申请失败，请重试")
                return (
                    "<div style='color: red;'>申请失败，请重试</div>",
                    is_vip_user,
                    current_user_status,  
                    gr.Column(visible=False)
                )

        # 绑定事件
        user_dropdown.change(
            open_user_modal,
            inputs=[user_dropdown, current_user, is_vip_user, user_status],  
            outputs=[current_user, is_vip_user, user_status, user_modal, vip_modal, user_info_modal, error_modal, user_info_display,
                     login_username, login_password, reg_username, reg_password, reg_email,login_result,reg_result]
        )

        # 关闭按钮事件
        close_user_modal.click(
            lambda: gr.Column(visible=False),
            outputs=[user_modal]
        )
        
        close_vip_modal.click(
            lambda: gr.Column(visible=False),
            outputs=[vip_modal]
        )
        
        close_user_info_modal.click(
            lambda: gr.Column(visible=False),
            outputs=[user_info_modal]
        )
        
        close_error_modal.click(
            lambda: gr.Column(visible=False),
            outputs=[error_modal]
        )

        # 个人中心续费按钮事件
        vip_renew_btn.click(
            lambda: [
                gr.update(visible=False),  
                gr.update(visible=True), 
                gr.update(visible=False) 
            ],
            outputs=[user_modal, vip_modal, user_info_modal]
        )

        # 登录注册充值按钮事件
        login_btn.click(
            handle_login,
            [login_username, login_password],
            [login_result, current_user, is_vip_user, user_status, user_modal]  
        ).then(
            lambda: (gr.Column(visible=False), ""),
            outputs=[error_modal, error_message]
        )
        
        reg_btn.click(
            handle_register,
            [reg_username, reg_password, reg_email],
            [reg_result, user_modal]
        ).then(
            lambda: (gr.Column(visible=False), ""),
            outputs=[error_modal, error_message]
        )
        
        recharge_btn.click(
            handle_recharge,
            [current_user, recharge_amount, user_status],  # 添加 user_status 参数
            [recharge_result, is_vip_user, user_status, vip_modal]  
        ).then(
            lambda: (gr.Column(visible=False), ""),
            outputs=[error_modal, error_message]
        )

        
        # 加载和语言切换逻辑
        demo.load(
            engine.resume, 
            outputs=engine.manager.get_elem_list(), 
            concurrency_limit=None
        )

        lang.change(
            engine.change_lang, 
            [lang], 
            engine.manager.get_elem_list(), 
            queue=False
        )

        lang.input(
            save_config, 
            inputs=[lang], 
            queue=False
        )

    return demo

def create_web_demo() -> "gr.Blocks":
    engine = Engine(pure_chat=True)
    hostname = os.getenv("HOSTNAME", os.getenv("COMPUTERNAME", platform.node())).split(".")[0]

    with gr.Blocks(
        title=f"Privacy Web Demo ({hostname})", 
        css=CSS,
        theme=gr.themes.Default(
            primary_hue="blue",
            secondary_hue="blue",
            neutral_hue="gray",
        )
    ) as demo:
        
        with gr.Column(elem_classes="card"):
            lang = gr.Dropdown(choices=["en", "ru", "zh", "ko", "ja"], scale=1, label="语言")
            engine.manager.add_elems("top", dict(lang=lang))

        _, _, chat_elems = create_chat_box(engine, visible=True)
        engine.manager.add_elems("infer", chat_elems)


        demo.load(engine.resume, outputs=engine.manager.get_elem_list(), concurrency_limit=None)
        lang.change(engine.change_lang, [lang], engine.manager.get_elem_list(), queue=False)
        lang.input(save_config, inputs=[lang], queue=False)

    return demo


def run_web_ui() -> None:
    gradio_ipv6 = is_env_enabled("GRADIO_IPV6")
    gradio_share = is_env_enabled("GRADIO_SHARE")
    server_name = os.getenv("GRADIO_SERVER_NAME", "[::]" if gradio_ipv6 else "0.0.0.0")
    print("访问 http://ip:port 打开Web界面,例如 http://127.0.0.1:7860")
    fix_proxy(ipv6_enabled=gradio_ipv6)
    create_ui().queue().launch(share=gradio_share, server_name=server_name, inbrowser=True)


def run_web_demo() -> None:
    gradio_ipv6 = is_env_enabled("GRADIO_IPV6")
    gradio_share = is_env_enabled("GRADIO_SHARE")
    server_name = os.getenv("GRADIO_SERVER_NAME", "[::]" if gradio_ipv6 else "0.0.0.0")
    print("访问 http://ip:port 打开Web界面,例如 http://127.0.0.1:7860")
    fix_proxy(ipv6_enabled=gradio_ipv6)
    create_web_demo().queue().launch(share=gradio_share, server_name=server_name, inbrowser=True)
