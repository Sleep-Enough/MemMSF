"""
记忆更新服务

依据深度更新元，在指定时机进行深度更新
- 定期执行（每n轮）
- 会话结束时执行
"""

import time
import logging
from typing import List, Optional

from src.core.unity import UnityService, DeepUpdateUnit
from src.modular.base import MemoryItem, UserProfile, MemoryTrend

logger = logging.getLogger(__name__)


class MemoryUpdateService:
    """记忆更新服务

    在指定时机调用深度更新元进行记忆更新
    """

    def __init__(self, user_id: str = None):
        self.unity_service = UnityService(user_id=user_id)
        self.last_update_time = 0
        self.last_update_turn = 0

    def should_deep_update(self, session_turn_count: int, interval: int = 10) -> bool:
        """判断是否应该进行深度更新

        Args:
            session_turn_count: 当前会话轮次数
            interval: 深度更新间隔（轮次）

        Returns:
            bool: 是否应该进行深度更新
        """
        return session_turn_count - self.last_update_turn >= interval

    def update_on_interval(
        self,
        user_id: str,
        session_turn_count: int,
        recent_memories: List[MemoryItem] = None,
        session_id: str = None,
        interval: int = 10
    ) -> Optional[DeepUpdateUnit]:
        """按间隔进行深度更新

        Args:
            user_id: 用户ID
            session_turn_count: 当前会话轮次数
            recent_memories: 最近记忆列表（可选）
            session_id: 会话ID（可选）
            interval: 深度更新间隔（轮次）

        Returns:
            DeepUpdateUnit: 深度更新结果，未达到更新时机时返回None
        """
        if not self.should_deep_update(session_turn_count, interval):
            logger.info(f"Deep update not needed yet. Current: {session_turn_count}, Last: {self.last_update_turn}, Interval: {interval}")
            return None

        logger.info(f"Performing deep update for user {user_id} at turn {session_turn_count}")

        deep_unit = self.unity_service.perform_deep_update(
            user_id=user_id,
            recent_memories=recent_memories,
            session_id=session_id,
            session_turn_count=session_turn_count,
        )

        self.last_update_time = time.time()
        self.last_update_turn = session_turn_count

        logger.info(f"Deep update completed. Extracted {len(deep_unit.extracted_memories)} permanent memories")
        return deep_unit

    def update_on_session_end(
        self,
        user_id: str,
        session_id: str,
        recent_memories: List[MemoryItem] = None
    ) -> DeepUpdateUnit:
        """会话结束时进行深度更新

        Args:
            user_id: 用户ID
            session_id: 会话ID
            recent_memories: 最近记忆列表（可选）

        Returns:
            DeepUpdateUnit: 深度更新结果
        """
        logger.info(f"Performing session-end deep update for user {user_id}, session {session_id}")

        deep_unit = self.unity_service.perform_deep_update(
            user_id=user_id,
            recent_memories=recent_memories,
            session_id=session_id
        )

        self.last_update_time = time.time()

        logger.info(f"Session-end deep update completed. Extracted {len(deep_unit.extracted_memories)} permanent memories")
        return deep_unit

    def force_update(
        self,
        user_id: str,
        recent_memories: List[MemoryItem] = None,
        session_id: str = None
    ) -> DeepUpdateUnit:
        """强制进行深度更新

        Args:
            user_id: 用户ID
            recent_memories: 最近记忆列表（可选）
            session_id: 会话ID（可选）

        Returns:
            DeepUpdateUnit: 深度更新结果
        """
        logger.info(f"Force deep update for user {user_id}")

        deep_unit = self.unity_service.perform_deep_update(
            user_id=user_id,
            recent_memories=recent_memories,
            session_id=session_id
        )

        self.last_update_time = time.time()

        return deep_unit

    def get_update_status(self) -> dict:
        """获取更新状态

        Returns:
            dict: 更新状态信息
        """
        return {
            'last_update_time': self.last_update_time,
            'last_update_turn': self.last_update_turn,
            'time_since_last_update': time.time() - self.last_update_time if self.last_update_time > 0 else None
        }