import json
import os
from typing import Dict, Optional, Any

class UserManager:
    def __init__(self):
        self.users_file = "users.json"
        self._ensure_users_file()
    
    def _ensure_users_file(self):
        """确保用户文件存在"""
        if not os.path.exists(self.users_file):
            # 创建空的用户文件
            with open(self.users_file, 'w', encoding='utf-8') as f:
                json.dump({}, f)
            print(f"创建用户文件: {self.users_file}")
    
    def _load_users(self) -> Dict:
        """加载所有用户数据"""
        try:
            with open(self.users_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"加载用户文件失败: {e}")
            return {}
    
    def _save_users(self, users: Dict) -> bool:
        """保存用户数据"""
        try:
            with open(self.users_file, 'w', encoding='utf-8') as f:
                json.dump(users, f, indent=2, ensure_ascii=False)
            return True
        except Exception as e:
            print(f"保存用户文件失败: {e}")
            return False
    
    def register_user(self, username: str, password: str, email: str = "") -> bool:
        """注册用户"""
        users = self._load_users()
        
        # 检查用户名是否已存在
        if username in users:
            return False
        
        # 创建新用户
        users[username] = {
            "username": username,
            "password": password,
            "email": email,
            "vip": False,
            "balance": 0.0,
            "vip_application": 0,
            "created_at": self._get_current_time(),
            "updated_at": self._get_current_time()
        }
        
        return self._save_users(users)
    
    def login_user(self, username: str, password: str) -> bool:
        """用户登录验证"""
        users = self._load_users()
        
        if username in users and users[username]["password"] == password:
            return True
        return False
    
    def is_vip(self, username: str) -> bool:
        """检查用户是否为VIP"""
        users = self._load_users()
        
        if username in users:
            return users[username].get("vip", False)
        return False
    
    def has_vip_application(self, username: str) -> bool:
        """检查用户是否有VIP申请"""
        users = self._load_users()
        
        if username in users:
            return users[username].get("vip_application", 0) == 1
        return False
    
    def apply_vip(self, username: str, amount: float = 99.0) -> bool:
        """申请VIP（设置申请标记）"""
        users = self._load_users()
        
        if username in users:
            users[username]["vip_application"] = 1
            users[username]["updated_at"] = self._get_current_time()
            return self._save_users(users)
        return False
    
    def get_user_info(self, username: str) -> Optional[Dict]:
        """获取用户信息"""
        users = self._load_users()
        
        if username in users:
            return users[username]
        return None
    
    def update_user_balance(self, username: str, new_balance: float) -> bool:
        """更新用户余额"""
        users = self._load_users()
        
        if username in users:
            users[username]["balance"] = new_balance
            users[username]["updated_at"] = self._get_current_time()
            return self._save_users(users)
        return False
    
    def _get_current_time(self) -> str:
        """获取当前时间字符串"""
        from datetime import datetime
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    def close_connection(self):
        pass
    
    def refresh_connection(self):
        pass

# 全局用户管理器实例
user_manager = UserManager()