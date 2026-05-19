"""
用户模块
用于隔离用户数据及信息，轻量化无感设计
"""

import os
import sys
import json
import time
import uuid
import threading
from pathlib import Path
from typing import Optional, Dict, List
from dataclasses import dataclass

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import get_config


_thread_local = threading.local()


@dataclass
class UserContext:
    """用户上下文信息"""
    user_id: str
    username: str
    created_at: float


class UserService:
    """用户服务（轻量化无感设计）

    在底层自动处理用户隔离，业务层无需感知
    """

    _user_data_path: str = None
    _default_db_name: str = None

    @classmethod
    def _ensure_config(cls):
        """确保配置已初始化"""
        if cls._user_data_path is None:
            config = get_config()
            cls._user_data_path = config.user_data_base_path
            cls._default_db_name = config.default_user_database_name

    @classmethod
    def set_user_context(cls, user_id: str) -> str:
        """设置当前用户上下文（由框架调用，业务层无感）

        Args:
            username: 用户名

        Returns:
            user_id: 用户ID
        """
        cls._ensure_config()

        user_dir = Path(cls._user_data_path)
        user_db_path = user_dir / user_id
        # user_info_path = user_db_path / "user_info.json"

        # if not user_info_path.exists():
        #     user_info_path.parent.mkdir(parents=True, exist_ok=True)
        #     # user_id = str(uuid.uuid4())
        #     user_info = {
        #         'user_id': user_id,
        #         'created_at': time.time()
        #     }
        #     with open(user_info_path, 'w', encoding='utf-8') as f:
        #         json.dump(user_info, f, ensure_ascii=False, indent=2)
        # else:
        #     with open(user_info_path, 'r', encoding='utf-8') as f:
        #         user_info = json.load(f)
        #         user_id = user_info['user_id']

        # _thread_local.username = username
        _thread_local.user_id = user_id
        return user_id

    @classmethod
    def get_current_username(cls) -> Optional[str]:
        """获取当前用户名"""
        return getattr(_thread_local, 'username', None)

    @classmethod
    def get_current_user_id(cls) -> Optional[str]:
        """获取当前用户ID"""
        return getattr(_thread_local, 'user_id', None)

    @classmethod
    def get_current_user_db_path(cls) -> Optional[str]:
        """获取当前用户数据库路径（供数据库模块使用）"""
        username = cls.get_current_username()
        if username:
            cls._ensure_config()
            return str(Path(cls._user_data_path) / username)
        return None

    # @classmethod
    # def get_user_info(cls, username: str) -> Optional[Dict]:
    #     """获取用户信息"""
    #     cls._ensure_config()
    #     user_info_path = Path(cls._user_data_path) / username / "user_info.json"

    #     if user_info_path.exists():
    #         with open(user_info_path, 'r', encoding='utf-8') as f:
    #             return json.load(f)
    #     return None

    @classmethod
    def list_users(cls) -> List[str]:
        """列出所有用户"""
        cls._ensure_config()
        user_dir = Path(cls._user_data_path)
        users = []

        if user_dir.exists():
            for user_path in user_dir.iterdir():
                if user_path.is_dir():
                    users.append(user_path.basename)

        return users

    @classmethod
    def delete_user(cls, username: str) -> bool:
        """删除用户"""
        cls._ensure_config()

        user_path = Path(cls._user_data_path) / username
        if user_path.exists():
            import shutil
            shutil.rmtree(user_path)
            return True
        return False

    @classmethod
    def reset(cls):
        """重置当前用户上下文（用于测试）"""
        _thread_local.username = None
        _thread_local.user_id = None
