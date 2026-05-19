"""
MemMFS服务

Multi-Level Scene Focusing Memory System for Large Models

封装整个记忆系统，形成MemMFS的openai接口
用户输入时触发记忆检索，收到大模型回复时进行记忆提取，到达条件时进行记忆更新
"""

import time
import logging
from typing import Dict, List, Any, Optional, Callable

from src.modular.llm_client import get_llm_service
from src.modular.base import UserProfile
from src.orchestration.memory_extraction import MemoryExtractionService
from src.orchestration.memory_retrieval import MemoryRetrievalService
from src.orchestration.memory_update import MemoryUpdateService

logger = logging.getLogger(__name__)


class MemMFSService:
    """MemMFS服务

    封装整个记忆系统，提供OpenAI兼容接口
    """

    def __init__(
        self,
        user_id: str,
        user_profile: Optional[UserProfile] = None
    ):
        """初始化MemMFS服务

        Args:
            user_id: 用户ID
            user_profile: 用户属性
        """
        self.user_id = user_id
        self.user_profile = user_profile or UserProfile(user_id=user_id, name="用户")

        self.memory_retrieval = MemoryRetrievalService(user_id=self.user_id)
        self.memory_extraction = MemoryExtractionService()
        self.memory_update = MemoryUpdateService(user_id=self.user_id)

        self.llm_service = get_llm_service()
        self.session_id = f"session_{int(time.time())}"
        self.conversation_turn = 0

        self.conversation_history: List[Dict[str, str]] = []

        logger.info(f"MemMFSService initialized for user {user_id}")

    def chat(
        self,
        user_input: str,
        system_prompt: str = ""
    ) -> str:
        """处理用户输入并返回回复

        Args:
            user_input: 用户输入
            system_prompt: 系统提示词

        Returns:
            str: LLM生成的回复
        """
        self.conversation_turn += 1

        logger.info(f"[Turn {self.conversation_turn}] Processing user input")

        self.conversation_history.append({
            "role": "user",
            "content": user_input
        })

        retrieval_context = self._do_memory_retrieval(user_input)

        llm_response = self._do_llm_call(user_input, system_prompt, retrieval_context)

        self.conversation_history.append({
            "role": "assistant",
            "content": llm_response
        })

        self._do_memory_extraction()

        self._check_and_do_memory_update()

        return llm_response

    def _do_memory_retrieval(self, user_input: str) -> str:
        """执行记忆检索

        Args:
            user_input: 用户输入

        Returns:
            str: 检索上下文
        """
        def search_func(query: str) -> List:
            from src.modular.database import get_service
            db = get_service().get_database("default")
            if db is None:
                return []
            results = db.search(query, top_k=5)
            return [m for m, s in results]

        self.memory_retrieval.retrieve(
            user_input=user_input,
            user_profile=self.user_profile,
            search_func=search_func
        )

        context = self.memory_retrieval.get_retrieval_context()
        logger.info(f"Memory retrieval completed, context length: {len(context)}")
        return context

    def _do_llm_call(
        self,
        user_input: str,
        system_prompt: str,
        retrieval_context: str
    ) -> str:
        """调用LLM生成回复

        Args:
            user_input: 用户输入
            system_prompt: 系统提示词
            retrieval_context: 记忆检索上下文

        Returns:
            str: LLM生成的回复
        """
        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        if retrieval_context:
            context_prompt = f"""请结合以下记忆上下文来回答用户的问题。

记忆上下文：
{retrieval_context}

用户问题：{user_input}

请基于记忆上下文给出回答："""
            messages.append({"role": "user", "content": context_prompt})
        else:
            messages.append({"role": "user", "content": user_input})

        response = ""
        for chunk in self.llm_service.stream_chat(messages, module_tag="memmsf_chat"):
            response += chunk

        logger.info(f"LLM response generated, length: {len(response)}")
        return response

    def _do_memory_extraction(self):
        """执行记忆提取"""
        if len(self.conversation_history) < 2:
            return

        recent_turn = {
            "role": "user" if self.conversation_turn % 2 == 1 else "assistant",
            "content": self.conversation_history[-1]["content"],
            "speaker_id": self.user_id,
            "speaker_name": self.user_profile.name,
            "timestamp": str(time.time())
        }

        prev_turn = {
            "role": "assistant" if self.conversation_turn % 2 == 1 else "user",
            "content": self.conversation_history[-2]["content"],
            "speaker_id": "assistant",
            "speaker_name": "助手",
            "timestamp": str(time.time())
        }

        turn_messages = [prev_turn, recent_turn] if self.conversation_turn % 2 == 1 else [recent_turn, prev_turn]

        conversation = {
            "conversation_id": self.session_id,
            "messages": turn_messages
        }

        fragments, atoms = self.memory_extraction.process_conversation(
            conversation,
            context=f"用户{self.user_profile.name}的对话"
        )

        if fragments and atoms:
            self.memory_extraction.store_to_database(fragments, atoms)
            logger.info(f"Memory extraction completed: {len(fragments)} fragments, {len(atoms)} atoms")

    def _check_and_do_memory_update(self):
        """检查条件并执行记忆更新"""
        if self.memory_update.should_deep_update(self.conversation_turn):
            logger.info(f"Triggering deep update at turn {self.conversation_turn}")
            self.memory_update.update_on_interval(
                user_id=self.user_id,
                session_turn_count=self.conversation_turn,
                session_id=self.session_id
            )

    def end_session(self):
        """结束会话，触发会话结束的深度更新"""
        logger.info(f"Ending session {self.session_id}, performing session-end deep update")
        self.memory_update.update_on_session_end(
            user_id=self.user_id,
            session_id=self.session_id
        )

    def force_deep_update(self):
        """强制执行深度更新"""
        logger.info("Force deep update triggered")
        return self.memory_update.force_update(
            user_id=self.user_id,
            session_id=self.session_id
        )

    def get_conversation_history(self) -> List[Dict[str, str]]:
        """获取对话历史

        Returns:
            List[Dict[str, str]]: 对话历史
        """
        return self.conversation_history.copy()

    def get_service_stats(self) -> Dict[str, Any]:
        """获取服务统计信息

        Returns:
            Dict: 统计信息
        """
        return {
            "user_id": self.user_id,
            "session_id": self.session_id,
            "conversation_turn": self.conversation_turn,
            "conversation_count": len(self.conversation_history),
            "memory_update_status": self.memory_update.get_update_status()
        }