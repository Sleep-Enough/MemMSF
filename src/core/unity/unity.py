"""
记忆核心元实现

临时会话面、永久记忆面、记忆提取元、深度更新元、记忆检索元、记忆回忆元
"""

import json
import sys
import time
import logging
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))
from config import get_config
from src.modular.base import (
    MemoryItem,
    MemoryFragment,
    MemoryAtom,
    TempMemory,
    PermanentMemory,
    Cluster
)
from src.modular.llm_client import get_llm_service
from src.modular.database import VectorDatabase
from src.modular.user import UserService

from collections import defaultdict


logger = logging.getLogger(__name__)
_config = get_config()


@dataclass
class TempSessionSurface:
    """临时会话面

    存储当前会话轮相关的记忆颗粒（记忆元和记忆片段）
    """
    session_id: int = 0
    # turns: List[Dict[str, Any]] = field(default_factory=list)
    memory_items: List[MemoryFragment] = field(default_factory=list)
    # current_turn: int = 0

    def to_dict(self) -> Dict:
        return {
            'session_id': self.session_id,
            'memory_items': [item.to_dict() if hasattr(item, 'to_dict') else item for item in self.memory_items],
        }
    
    def to_look(self) -> Dict:
        return {
            'session_id': self.session_id,
            'memory_items': [item.to_step3() if hasattr(item, 'to_step3') else item for item in self.memory_items],
        }
    
    def get_recent_memories_for_extract(self, session_turn_count: int = None) -> List[MemoryItem]:
        """从数据库获取最近n轮的记忆

        Args:
            session_id: 会话ID（可选，不提供时获取所有记忆中最新的）
        """
        n = _config.ut_temp_session_size

        if n <= 0:
            return []

        db = VectorDatabase.get_db()
        if db is None:
            return []

        all_memories = db.memories_item
        # filtered = [m for m in all_memories if m.speaker_id == self.user_id]

        filtered = [m for m in all_memories if session_turn_count - n <= m.turn_id < session_turn_count]

        filtered = [m for m in filtered if m.category == "记忆片段"]

        # if session_id:
        #     filtered = [m for m in filtered if getattr(m, 'session_id', '') == session_id]

        filtered.sort(key=lambda x: x.timestamp, reverse=True)

        self.memory_items = filtered
        return filtered
    
    def get_recent_memories_for_update(self, session_turn_count: int = None) -> List[MemoryItem]:
        """从数据库获取最近n轮的记忆

        Args:
            session_id: 会话ID（可选，不提供时获取所有记忆中最新的）
        """
        n = _config.ut_deep_update_interval

        # print("into get_recent_memories_for_update")
        if n <= 0:
            return []

        db = VectorDatabase.get_db()
        if db is None:
            return []

        all_memories = db.memories_item
        
        # for m in all_memories:
        #     print(f"id: {m.turn_id}, type: {m.category}")
        # filtered = [m for m in all_memories if m.speaker_id == self.user_id]


        filtered = [m for m in all_memories if session_turn_count - n < m.turn_id <= session_turn_count]
        # print('111')
        # for m in filtered:
        #     print(f"id: {m.turn_id}, type: {m.category}")
        filtered = [m for m in filtered if m.category == "记忆片段"]
        # print('222')
        # for m in filtered:
        #     print(f"id: {m.turn_id}, type: {m.category}")

        # if session_id:
        #     filtered = [m for m in filtered if getattr(m, 'session_id', '') == session_id]

        filtered.sort(key=lambda x: x.timestamp, reverse=True)

        self.memory_items = filtered

        return filtered
    

    def get_recent_memories_for_retrieval(self, session_turn_count: int = None) -> List[MemoryItem]:
        """从数据库获取最近n轮的记忆

        Args:
            session_id: 会话ID（可选，不提供时获取所有记忆中最新的）
        """
        n = _config.tr_temp_session_size

        if n <= 0:
            return []

        db = VectorDatabase.get_db()
        if db is None:
            return []

        all_memories = db.memories_item
        # filtered = [m for m in all_memories if m.speaker_id == self.user_id]

        filtered = [m for m in all_memories if session_turn_count - n <= m.turn_id <= session_turn_count]

        filtered = [m for m in filtered if m.category == "记忆片段"]

        # if session_id:
        #     filtered = [m for m in filtered if getattr(m, 'session_id', '') == session_id]

        filtered.sort(key=lambda x: x.timestamp, reverse=True)

        self.memory_items = filtered
        return filtered

@dataclass
class PermanentMemorySurface:
    """永久记忆面

    从永久记忆中获取相关的部分
    """
    memories: List[PermanentMemory] = field(default_factory=list)
    total_count: int = 0


    
    def _load_permanentmemories(self, question):
        
        db = VectorDatabase.get_db()
        topk = _config.ut_max_perm_memories

        memories = db.permanent_memories

        memories_score = db.search(question, memories, topk)

        result_memories = [m[0] for m in memories_score]

        self.memories = result_memories

        return result_memories


    def to_dict(self) -> Dict:
        return {
            'memories': [m.to_dict() if hasattr(m, 'to_dict') else m for m in self.memories],
            'total_count': self.total_count
        }


@dataclass
class MemoryExtractionUnit:
    """记忆提取元

    组合临时会话面、永久记忆面、个人属性、记忆趋势形成记忆提取元
    """
    temp_session: TempSessionSurface
    permanent_memory: PermanentMemorySurface
    user_profile: Optional[Any] = field(default=None)
    memory_trend: Optional[Any] = field(default=None)
    created_at: float = field(default_factory=time.time)


    def to_dict(self) -> Dict:
        return {
            'temp_session': self.temp_session.to_dict(),
            'permanent_memory': self.permanent_memory.to_dict(),
            'user_profile': self.user_profile,
            'memory_trend': self.memory_trend,
            'created_at': self.created_at
        }

    def get_context_for_extraction(self) -> str:
        """获取用于记忆提取的上下文"""
        context_parts = []

        context_parts.append("=== 临时会话 ===")
        for i, turn in enumerate(self.temp_session.memory_items):
            context_parts.append(f"轮次{i+1}: {turn.to_str()}")

        if self.permanent_memory.memories:
            context_parts.append("\n=== 永久记忆 ===")
            relevant_perm = self.permanent_memory.memories
            for mem in relevant_perm:
                content = getattr(mem, 'content', getattr(mem, 'key_content', str(mem)))
                context_parts.append(f"- {content}")

        if self.user_profile:
            context_parts.append("\n=== 个人属性 ===")
            for key, value in self.user_profile.items():
                if key in ('user_id', 'last_updated'):
                    continue
                if isinstance(value, list):
                    context_parts.append(f"{key}: {', '.join(str(v) for v in value)}")
                else:
                    context_parts.append(f"{key}: {value}")

        if self.memory_trend:
            context_parts.append("\n=== 记忆趋势 ===")
            context_parts.append(f"- {self.memory_trend}")

        return "\n".join(context_parts)


@dataclass
class DeepUpdateUnit:
    """深度更新元

    定期进行深度更新，提取具有深远影响的永久记忆，更新个人属性和记忆趋势。

    仅接收少量信息，内部从数据库获取数据进行深度更新：
    - 输入：用户ID、会话轮次数
    - 数据来源：数据库中的聚类记忆、个人属性、记忆趋势
    """
    session_turn_id: int
    user_id: str = UserService.get_current_user_id()
    deep_insights: str = ""
    updated_at: float = 0
    llm_service = get_llm_service()


    def perform_deep_update(self, recent_memories: List[MemoryItem]) -> 'DeepUpdateUnit':
        """执行深度更新

        流程：
        1. 接收最近n轮的记忆列表（n=UT_DEEP_UPDATE_INTERVAL）
        2. 按聚类分组这些记忆
        3. 调用LLM分析聚类，提取深远影响的永久记忆
        4. 更新个人属性和记忆趋势
        """
        self.updated_at = time.time()

        memories_by_cluster = self._group_memories_by_cluster(recent_memories)

        # print(f"recent_memories: {recent_memories}")
        # print(memories_by_cluster)

        self._analyze_clusters_and_extract(memories_by_cluster)
        self._parse_permanent_memories()
        self._update_profile(recent_memories)
        self._update_trend(recent_memories)

        # self._update_profile_and_trend()

        return self

    def _group_memories_by_cluster(
        self,
        memories: List[MemoryFragment]
    ) -> Dict[int, List[MemoryFragment]]:
        """按聚类ID分组记忆"""
        memories_by_cluster: Dict[int, List[MemoryItem]] = {}

        for mem in memories:
            cluster_id = mem.cluster_id if hasattr(mem, 'cluster_id') and mem.cluster_id else 0
            if cluster_id not in memories_by_cluster:
                memories_by_cluster[cluster_id] = []
            memories_by_cluster[cluster_id].append(mem)

        return memories_by_cluster

    def _analyze_clusters_and_extract(
        self,
        memories_by_cluster: Dict[int, List[MemoryItem]]
    ) -> None:
        """分析每个聚类，提取深远影响的永久记忆"""
        prompt = self._build_analysis_prompt(memories_by_cluster)

        messages = [{"role": "user", "content": prompt}]
        response = ""

        for chunk in self.llm_service.stream_chat(messages, module_tag="deep_update"):
            response += chunk

        self.deep_insights = response.strip()
    
    def _build_analysis_prompt(
        self,
        memories_by_cluster: Dict[int, List[MemoryItem]]
    ) -> str:
        """构建分析提示词"""
        cluster_summaries = []

        for cluster_id, memories in memories_by_cluster.items():
            memory_contents = [m.to_str() for m in memories]
            summary = f"聚类{cluster_id}: " + "; ".join(memory_contents)
            cluster_summaries.append(summary)

        prompt = f"""你是一个记忆分析专家。请分析以下记忆聚类，提取具有深远影响的永久记忆。

            会话轮次: {self.session_turn_id}

            记忆聚类信息:
            {chr(10).join(cluster_summaries)}

            请分析：
            哪些记忆对用户的长期发展或重要决策有深远影响？提取1-3个应该永久保存的核心记忆。

            请以列表格式返回：
            ["永久记忆1", "永久记忆2"]

            只返回记忆列表，不要其他解释。"""

        return prompt
        

    def _parse_permanent_memories(self) -> None:
        """解析永久记忆"""
        try:
            permanent_memories = json.loads(self.deep_insights)
            # print(f"response: {self.deep_insights}, permanent_memories: {permanent_memories}")
            db = VectorDatabase.get_db()
            for m in permanent_memories:
                # print(f"m: {m}")
                db.insert_permanent_memories(m, self.session_turn_id)
            logger.info(f"Deep update extracted {len(permanent_memories)} permanent memories")
            # exit(0)
        except json.JSONDecodeError:
            logger.warning(f"Failed to parse permanent memories: {self.deep_insights[:500]}")
            self.extracted_memories = []

    def _build_profile_prompt(self, memories: List[MemoryFragment], user_profile) -> str:
        """构建个人属性更新提示词"""
        memory_contents = [m.to_str() for m in memories]

        current_profile = f"""
            当前用户属性：
            {json.dumps(user_profile, ensure_ascii=False, indent=2)}
            """

        prompt = f"""你是一个个人属性分析专家。基于最新的记忆，获取用户的个人属性信息。

            {current_profile}
            最新记忆内容：
            {chr(10).join(f"- {content}" for content in memory_contents)}

            请分析记忆内容，判断记忆中与用户个人信息相关的内容，如用户喜欢的活动、性格特点、家庭状况等。
            并提取为字典的JSON格式。
            例如：{{"喜欢的活动": "露营", "性格特点": "开朗", "家庭状况": "有孩子"}}
            其中"喜欢的活动"、"性格特点"、"家庭状况"是动态字段，根据记忆分析生成。

            请以字典格式返回，包含动态字段：
            {{
            "动态属性键": "动态属性值"
            }}

            只返回字典，不要其他解释。"""
        return prompt

    def _update_profile(self, memories: List[MemoryItem]) -> None:
        """更新个人属性"""
        db = VectorDatabase.get_db()
        user_profile = db.user_profile
        prompt = self._build_profile_prompt(memories, user_profile)

        messages = [{"role": "user", "content": prompt}]
        response = ""

        for chunk in self.llm_service.stream_chat(messages, module_tag="deep_update"):
            response += chunk

        try:
            import json
            data = json.loads(response.strip())



            user_profile.update(data)
            db.user_profile = user_profile
            db._save_db()

            logger.info(f"Updated user profile with dynamic keys: {list(data.keys())}")

        except json.JSONDecodeError:
            logger.warning(f"Failed to parse profile update response: {response[:500]}")
        except Exception as e:
            logger.error(f"Error updating profile: {e}")

    def _build_trend_prompt(self, memories: List[MemoryItem], memory_trend) -> str:
        """构建记忆趋势更新提示词"""
        memory_contents = [m.to_str() for m in memories]

        prompt = f"""你是一个记忆趋势分析专家。基于最新的记忆，分析用户关注的主题趋势。

            {memory_trend}
            最新记忆内容：
            {chr(10).join(f"- {content}" for content in memory_contents)}

            请分析记忆内容，用1-2句话描述用户当前关注的主要趋势或话题。
            例如："用户最近关注家庭和旅行，计划拓展社交圈"
            只返回趋势描述的句子，不要其他解释。"""
        return prompt

    def _update_trend(self, memories: List[MemoryItem]) -> None:
        """更新记忆趋势"""

        db = VectorDatabase.get_db()
        memory_trend = db.memory_trend
        prompt = self._build_trend_prompt(memories, memory_trend)

        messages = [{"role": "user", "content": prompt}]
        response = ""

        for chunk in self.llm_service.stream_chat(messages, module_tag="deep_update"):
            response += chunk

        try:
            trend_description = response.strip()

            memory_trend = trend_description
            db.memory_trend = memory_trend
            db._save_db()


            logger.info(f"Updated memory trend: {trend_description}")

        except json.JSONDecodeError:
            logger.warning(f"Failed to parse trend update response: {response[:500]}")
        except Exception as e:
            logger.error(f"Error updating trend: {e}")




    def to_dict(self) -> Dict:
        return {
            'user_id': self.user_id,
            'user_profile': self.user_profile.to_dict() if self.user_profile else None,
            'memory_trend': self.memory_trend.to_dict() if self.memory_trend else None,
            'updated_clusters': self.updated_clusters,
            'extracted_memories': self.extracted_memories,
            'deep_insights': self.deep_insights[:200] if self.deep_insights else "",
            'updated_at': self.updated_at
        }


@dataclass
class MemoryRetrievalUnit:
    """记忆检索元

    组合临时会话面和个人属性形成记忆检索元
    """
    temp_session: TempSessionSurface
    perm_surface: PermanentMemorySurface
    user_profile: dict
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict:
        return {
            'temp_session': self.temp_session.to_dict(),
            'user_profile': self.user_profile,
            'created_at': self.created_at
        }


    def get_context_for_retrieve(self) -> str:
        """获取用于记忆提取的上下文"""
        context_parts = []

        context_parts.append("=== 临时会话 ===")
        for i, turn in enumerate(self.temp_session.memory_items):
            context_parts.append(f"轮次{i+1}: {turn.to_str()}")

        if self.perm_surface.memories:
            context_parts.append("\n=== 永久记忆 ===")
            relevant_perm = self.perm_surface.memories
            for mem in relevant_perm:
                content = getattr(mem, 'content', getattr(mem, 'key_content', str(mem)))
                context_parts.append(f"- {content}")

        if self.user_profile:
            context_parts.append("\n=== 个人属性 ===")
            for key, value in self.user_profile.items():
                if key in ('user_id', 'last_updated'):
                    continue
                if isinstance(value, list):
                    context_parts.append(f"{key}: {', '.join(str(v) for v in value)}")
                else:
                    context_parts.append(f"{key}: {value}")

        return "\n".join(context_parts)



@dataclass
class MemoryRecallUnit:
    """记忆回忆元

    以用户输入和记忆检索元为输入，进行迭代检索回忆
    """
    question: str
    retrieval_unit: MemoryRetrievalUnit
    recall_results: List[MemoryItem] = field(default_factory=list)
    iterations: int = 0
    max_iterations: int = 5
    is_complete: bool = False
    refine_question: List[str] = field(default_factory=list)
    results_by_iteration: Dict[int, List[MemoryItem]] = field(default_factory=dict)

    def add_result(self, item: MemoryItem, iteration: int = None):
        """添加回忆结果，可指定轮次"""
        if iteration is not None:
            if iteration not in self.results_by_iteration:
                self.results_by_iteration[iteration] = []
            self.results_by_iteration[iteration].append(item)
        self.recall_results.append(item)

    def set_complete(self):
        """设置完成"""
        self.is_complete = True


    def to_dict(self) -> Dict:
        return {
            'question': self.question,
            'retrieval_unit': self.retrieval_unit.to_dict(),
            'recall_results': [r.to_dict() if hasattr(r, 'to_dict') else r for r in self.recall_results],
            'iterations': self.iterations,
            'is_complete': self.is_complete,
            'results_by_iteration': {k: [r.to_step3() for r in v] for k, v in self.results_by_iteration.items()},
            'refine_question': self.refine_question,
        }


class UnityService:
    """记忆核心元服务

    提供记忆提取、深度更新、记忆检索、记忆回忆的整合服务
    """

    def __init__(self):
        self.llm_service = get_llm_service()
        self.user_id = UserService.get_current_user_id()
        self.session_turn_count = 0
        self.last_update = 0
        self.retrieve_time = defaultdict(list)


    def extract_memories(
        self,
        question: str
    ) -> MemoryExtractionUnit:
        """记忆提取元

        根据当前会话信息，动态形成临时会话面、永久记忆面，
        并静态获取个人属性、记忆趋势，组合形成记忆提取元
        """

        db = VectorDatabase.get_db()
        user_profile = db.user_profile
        memory_trend = db.memory_trend

        perm_surface = PermanentMemorySurface()
        perm_surface._load_permanentmemories(question)

        temp_session = TempSessionSurface()
        temp_session.get_recent_memories_for_extract(self.session_turn_count)

        extraction_unit = MemoryExtractionUnit(
            temp_session=temp_session,
            permanent_memory=perm_surface,
            user_profile=user_profile,
            memory_trend=memory_trend
        )

        return extraction_unit
    
    def should_deep_update(self):
        t = _config.ut_deep_update_interval
        print(f"\n===\nsession_turn_count: {self.session_turn_count}, last_update: {self.last_update}, deep_update_interval: {t}  ===\n")
        if (self.session_turn_count - self.last_update) >= t:
            return True
        
        return False

    def perform_deep_update(
        self,
        user_id: str,
        session_id: str = '',
        session_turn_count: int = 0,
    ) -> DeepUpdateUnit:
        """深度更新元

        定期执行，提取深远影响的永久记忆，更新用户属性

        传入信息（可选）：
        - user_id: 用户ID
        - recent_memories: 最近n轮的记忆列表（可选，不传入时从数据库获取）
        - session_id: 会话ID（可选，用于精确获取某个会话的记忆）

        数据流：
        1. 如果传入 recent_memories，直接使用
        2. 否则从数据库获取最近n轮的记忆
        3. 按聚类分组，调用LLM分析
        4. 提取的永久记忆存入数据库
        """
        self.last_update = self.session_turn_count
        # return

        deep_unit = DeepUpdateUnit(session_turn_id=self.session_turn_count)


        
        recent_memories = TempSessionSurface()
        recent_memories.get_recent_memories_for_update(self.session_turn_count)



        json.dump(recent_memories.to_look(), open(f"./eval_results/step1_extraction/recent_memories_{user_id}_{session_turn_count}.json", "w"), ensure_ascii=False, indent=2)        


        deep_unit.perform_deep_update(recent_memories.memory_items)
        return deep_unit

    def create_retrieval_unit(
        self,
        question,
    ) -> MemoryRetrievalUnit:
        """记忆检索元

        组合临时会话面和个人属性形成记忆检索元
        """

        db = VectorDatabase.get_db()
        user_profile = db.user_profile

        perm_surface = PermanentMemorySurface()
        perm_surface._load_permanentmemories(question)

        temp_session = TempSessionSurface()
        temp_session.get_recent_memories_for_retrieval(self.session_turn_count)


        return MemoryRetrievalUnit(
            temp_session=temp_session,
            perm_surface=perm_surface,
            user_profile=user_profile
        )

    def recall_memories(
        self,
        question: str,
    ) -> MemoryRecallUnit:
        """记忆回忆元

        迭代检索直到获取足够信息或达到最大迭代次数
        """
        start = time.time()
        retrieval_unit = self.create_retrieval_unit(
            question=question,
        )
        self.retrieve_time['检索元'].append(time.time() - start)


        recall_unit = MemoryRecallUnit(
            question=question,
            retrieval_unit=retrieval_unit,
            max_iterations=_config.ut_max_recall_iterations
        )

        

        current_query = question
        all_results = []

        db = VectorDatabase.get_db()

        start = time.time()
        for i in range(recall_unit.max_iterations):
            recall_unit.iterations = i + 1
            iteration = recall_unit.iterations

            results = db.search(current_query, db.memories_item)
            for item, _score in results:
                recall_unit.add_result(item, iteration=iteration)
                all_results.append(item)

            is_sufficient = self._check_retrieval_sufficient(question, all_results)

            if is_sufficient:
                recall_unit.set_complete()
                logger.info(f"LLM determined retrieval sufficient at iteration {i + 1}")
                break
            self.retrieve_time[f'回忆{recall_unit.iterations}'].append(time.time() - start)
            # if len(all_results) >= _config.ut_temp_session_size:
            #     break

            current_query = self._generate_refined_query(question, retrieval_unit, all_results)
            recall_unit.refine_question.append(current_query)
        

        return recall_unit

    def _check_retrieval_sufficient(self, user_input: str, results: List) -> bool:
        """让大模型判断当前检索结果是否足够回答问题"""
        if not results:
            return False

        result_contents = [(r.key_content, r.timestamp) for r in results]
        result_text = "\n".join(f"- time: {t}, content: {c}" for (c, t) in result_contents)

        prompt = f"""用户问题：{user_input}

            当前检索到的相关信息：
            {result_text}

            请判断：这些检索结果是否足够回答用户的问题？
            如果足够，返回"是"；如果不足，返回"否"。

            只返回"是"或"否"，不要其他内容。"""

        messages = [{"role": "user", "content": prompt}]
        response = ""
        for chunk in self.llm_service.stream_chat(messages, module_tag="recall_check"):
            response += chunk

        return "是" in response.strip()

    def _generate_refined_query(
        self,
        original_query: str,
        retrieval_unit: MemoryRetrievalUnit,
        existing_results: List[MemoryItem]
    ) -> str:
        """生成细化的查询内容"""
        prompt = f"""基于用户原始输入和已检索结果，生成一个更精准的查询：

            原始输入: {original_query}
            
            当前问题的上下文信息：
            {retrieval_unit.get_context_for_retrieve()}

            已检索结果:
            {chr(10).join([r.key_content if hasattr(r, 'key_content') else str(r) for r in existing_results])}

            请生成一个新的查询来获取更多相关信息。直接返回查询内容，不要其他解释。"""

        try:
            messages = [{"role": "user", "content": prompt}]
            response = ""
            for chunk in self.llm_service.stream_chat(messages, module_tag="unity_recall"):
                response += chunk
            return response.strip()
        except Exception as e:
            logger.error(f"Failed to generate refined query: {e}")
            return original_query


    # def should_deep_update(self) -> bool:
    #     """判断是否应该进行深度更新"""
    #     return self.session_turn_count >= _config.ut_deep_update_interval
