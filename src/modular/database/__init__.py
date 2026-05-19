"""
向量数据库服务
在src/modular/database/目录下
提供创建数据库、连接数据库、数据插入、数据检索、聚类获取、日志分析接口

基于bge-m3模型进行向量化
使用FlagEmbedding库加载模型
"""

import os
import sys
import json
import time
import logging
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field, asdict
from pathlib import Path
import threading

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import get_config
from src.modular.base.base import MemoryItem, TempMemory, PermanentMemory, MemoryFragment, MemoryAtom, Cluster

from src.modular.user import UserService

_config = get_config()

_stopwords: Optional[set] = None


def _load_stopwords() -> set:
    """加载停用词表"""
    global _stopwords
    if _stopwords is None:
        stopwords_path = Path(_config.db_stopwords_path)
        if stopwords_path.exists():
            with open(stopwords_path, 'r', encoding='utf-8') as f:
                _stopwords = set(line.strip() for line in f if line.strip())
            logger.info(f"Loaded {len(_stopwords)} stopwords from {stopwords_path}")
        else:
            logger.warning(f"Stopwords file not found: {stopwords_path}, using empty set")
            _stopwords = set()
    return _stopwords


def get_stopwords() -> set:
    """获取停用词集合"""
    return _load_stopwords()


logger = logging.getLogger(__name__)


try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False
    logger.warning("numpy not available, using fallback embeddings")


_embedding_model = None


def _get_embedding_model():
    """获取bge-m3嵌入模型"""
    global _embedding_model
    if _embedding_model is not None:
        return _embedding_model

    try:
        from FlagEmbedding import BGEM3FlagModel
        _embedding_model = BGEM3FlagModel(_config.db_bge_model_path, use_fp16=True)
        logger.info(f"BGE-M3 model loaded from {_config.db_bge_model_path}")
        return _embedding_model
    except Exception as e:
        logger.error(f"Failed to load BGE-M3 model: {e}")
        return None


_db = {}

class VectorDatabase:
    """向量数据库核心类"""

    def __init__(self):
        self.user_id = UserService.get_current_user_id()
        
        self.base_path = Path(_config.db_data_base_path) / self.user_id
        self.memories_item_path = self.base_path / "memories_item_.json"
        self.temp_memories_path = self.base_path / "temp_memories.json"
        self.permanent_db_path = self.base_path / "permanent_memories.json"
        self.user_profile_path = self.base_path / "user_profile.json"
        self.memory_trend_path = self.base_path / "memory_trend.json"
        self.clusters_path = self.base_path / "clusters.json"
        self.log_path = self.base_path / "logs"

        self.memories_item: List[MemoryItem] = []
        self.temp_memories: List[MemoryItem] = []
        self.permanent_memories: List[PermanentMemory] = []
        self.user_profile: Dict[str, Any] = {}
        self.memory_trend: str = ""
        self.clusters: Dict[int, Cluster] = {}
        self.cluster_counter = 0

        self.log_path.mkdir(parents=True, exist_ok=True)
        self._load_db()
        self._load_clusters()

        logger.info(f"VectorDatabase initialized for user '{self.user_id}'")
    
    @classmethod
    def get_db(cls):
        user_id = UserService.get_current_user_id()
        if user_id not in _db:
            _db[user_id] = VectorDatabase()
            return _db[user_id]
        return _db[user_id]

    def _load_db(self):
        """加载数据库"""
        if self.memories_item_path.exists():
            try:
                with open(self.memories_item_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    memories_list = data
                    for item_data in memories_list:
                        if item_data["category"] == "记忆片段":
                            memory = MemoryFragment.from_dict(item_data)
                        elif item_data["category"] == "记忆元":
                            memory = MemoryAtom.from_dict(item_data)
                        else:
                            raise ValueError(f"load memories category not spport: {item_data['category']}, path: {self.memories_item_path}")
                        
                        self.memories_item.append(memory)
                logger.info(f"Loaded {len(self.memories_item)} memories from '{self.user_id}'")
            except Exception as e:
                logger.error(f"Failed to load memories '{self.user_id}': {e}")
        # exit(0)
        if self.temp_memories_path.exists():
            try:
                with open(self.temp_memories_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    memories_list = data
                    for item_data in memories_list:
                        memory = MemoryItem.from_dict(item_data)
                        self.temp_memories.append(memory)
                logger.info(f"Loaded {len(self.temp_memories)} memories from '{self.user_id}'")
            except Exception as e:
                logger.error(f"Failed to load memories '{self.user_id}': {e}")

        if self.permanent_db_path.exists():
            try:
                with open(self.permanent_db_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    permanent_list = data
                    for item_data in permanent_list:
                        memory = PermanentMemory.from_dict(item_data)
                        self.permanent_memories.append(memory)
                logger.info(f"Loaded {len(self.permanent_memories)} permanent memories")
            except Exception as e:
                logger.error(f"Failed to load permanent memories: {e}")

        if self.user_profile_path.exists():
            try:
                with open(self.user_profile_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.user_profile = data
                logger.info(f"Loaded user_profile")
            except Exception as e:
                logger.error(f"Failed to load user_profile: {e}")

        if self.memory_trend_path.exists():
            try:
                with open(self.memory_trend_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.memory_trend = data
                logger.info(f"Loaded memory_trend")
            except Exception as e:
                logger.error(f"Failed to load memory_trend: {e}")

    def _save_db(self):
        """保存数据库到磁盘"""

        self.base_path.mkdir(parents=True, exist_ok=True)

        with open(self.memories_item_path, 'w', encoding='utf-8') as f:
            json.dump([memory.to_dict() for memory in self.memories_item], f, ensure_ascii=False, indent=2)

        if self.temp_memories_path:
            with open(self.temp_memories_path, 'w', encoding='utf-8') as f:
                json.dump([memory.to_dict() for memory in self.temp_memories], f, ensure_ascii=False, indent=2)
            # logger.info(f"Saved {len(self.temp_memories)} permanent memories")


        if self.permanent_memories:
            with open(self.permanent_db_path, 'w', encoding='utf-8') as f:
                json.dump([memory.to_dict() for memory in self.permanent_memories], f, ensure_ascii=False, indent=2)
            # logger.info(f"Saved {len(self.permanent_memories)} permanent memories")

        if self.user_profile:
            with open(self.user_profile_path, 'w', encoding='utf-8') as f:
                json.dump(self.user_profile, f, ensure_ascii=False, indent=2)
            # logger.info(f"Saved user_profile")

        if self.memory_trend:
            with open(self.memory_trend_path, 'w', encoding='utf-8') as f:
                json.dump(self.memory_trend, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Saved  {len(self.memory_trend)} memory_trend")
        # 记录所有保存数据长度的日志
        logger.info(f"'{self.user_id}' Saved {len(self.memories_item)} memories, {len(self.temp_memories)} temp memories, {len(self.permanent_memories)} permanent memories, {len(self.user_profile.keys())} user_profile, {len(self.memory_trend)} memory_trend")

    # not
    def _load_clusters(self):
        """加载聚类信息"""
        if self.clusters_path.exists():
            try:
                with open(self.clusters_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.cluster_counter = data.get('counter', 0)
                    for cluster_data in data.get('clusters', []):
                        cluster = Cluster.from_dict(cluster_data)
                        self.clusters[cluster.cluster_id] = cluster
                logger.info(f"Loaded {len(self.clusters)} clusters")
            except Exception as e:
                logger.error(f"Failed to load clusters: {e}")
    # not
    def _save_clusters(self):
        """保存聚类信息到磁盘"""
        self.base_path.mkdir(parents=True, exist_ok=True)
        data = {
            'counter': self.cluster_counter,
            'clusters': [cluster.to_dict() for cluster in self.clusters.values()]
        }
        with open(self.clusters_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    # not
    def _generate_id(self) -> str:
        """生成唯一ID"""
        return f"{int(time.time() * 1000000)}"

    def _extract_keywords(self, text: str) -> List[str]:
        """基于关键内容自动提取关键词（使用jieba分词）"""
        if not text:
            return []

        try:
            import jieba
            words = jieba.cut(text)
            words = [w.strip() for w in words if w.strip()]
        except ImportError:
            import re
            words = []
            current_word = ""
            for char in text:
                if char.isalnum():
                    current_word += char
                else:
                    if current_word:
                        words.append(current_word)
                        current_word = ""
            if current_word:
                words.append(current_word)

        stop_words = get_stopwords()
        keywords = [w for w in words if len(w) > 1 and w.lower() not in stop_words]
        return keywords[:_config.db_max_keywords]

    def _get_embedding(self, text: str) -> Tuple[List[float], List[float]]:
        """使用bge-m3获取文本向量"""
        if not text:
            return [0.0] * _config.db_vector_dimension, [0.0] * _config.db_vector_dimension
        
        start_time = time.time()
        model = _get_embedding_model()

        if model is not None and NUMPY_AVAILABLE:
            try:
                outputs = model.encode([text], return_dense=True, return_sparse=True, return_colbert_vecs=False)

                dense_vec = outputs['dense_vecs'][0].tolist()

                lexical_weights = outputs.get('lexical_weights', [{}])[0]
                max_dim = len(dense_vec)
                sparse_vec = [lexical_weights.get(i, 0.0) for i in range(max_dim)]

                return dense_vec, sparse_vec

                logger.info(f"embedding time: {time.time() - start_time}")
            except Exception as e:
                logger.error(f"Failed to get embedding: {e}")
                return self._get_fallback_embedding()

        return self._get_fallback_embedding()

    def _get_fallback_embedding(self) -> Tuple[List[float], List[float]]:
        """获取备用向量"""
        if NUMPY_AVAILABLE:
            np.random.seed(hash(time.time()) % (2**32))
            dense = np.random.rand(1024).tolist()
        else:
            dense = [0.0] * 1024
        sparse = [0.0] * len(dense)
        return dense, sparse
    
    # def insert_memoryitem(
    #     self,
    #     memory,
    # ) -> str:
    #     """插入记忆数据

    #     Args:
    #         original_text: 原始文本
    #         key_content: 关键内容
    #         category: 数据类别（记忆元/记忆片段）
    #         speaker: 说话人
    #         timestamp: 说话时间戳
    #         speaker_id: 说话ID
    #         object_type: 存储对象类别
    #         **extra_fields: 自适应更多字段

    #     Returns:
    #         memory_id: 插入的记忆ID
    #     """
        
    #     key_content = memory.key_content
    #     dense_vec, sparse_vec = self._get_embedding(key_content)
    #     keywords = self._extract_keywords(key_content)


    #     self.memories.append(memory)

    #     self._update_clusters(memory)

    #     self._save_db()
    #     self._save_clusters()

    #     # logger.info(f"Inserted memory to database '{self.user_id}'")
    #     return memory
    
    def insert_permanent_memories(
        self,
        content,
        session_turn_id,
    ) -> str:
        """插入记忆数据

        Args:
            original_text: 原始文本
            key_content: 关键内容
            category: 数据类别（记忆元/记忆片段）
            speaker: 说话人
            timestamp: 说话时间戳
            speaker_id: 说话ID
            object_type: 存储对象类别
            **extra_fields: 自适应更多字段

        Returns:
            memory_id: 插入的记忆ID
        """
        
        key_content = content
        dense_vec, sparse_vec = self._get_embedding(key_content)
        keywords = self._extract_keywords(key_content)

        memory = PermanentMemory.from_dict({
            "content": key_content,
            "dense_vector": dense_vec,
            "sparse_vector": sparse_vec,
            "keywords": keywords,
            "turn_id": session_turn_id,
        })


        self.permanent_memories.append(memory)


        # logger.info(f"Inserted memory to database '{self.user_id}'")
        return memory


    def insert_memories_item(
        self,
        memory: MemoryItem,
    ) -> str:
        """插入记忆数据

        Args:
            original_text: 原始文本
            key_content: 关键内容
            category: 数据类别（记忆元/记忆片段）
            speaker: 说话人
            timestamp: 说话时间戳
            speaker_id: 说话ID
            object_type: 存储对象类别
            **extra_fields: 自适应更多字段

        Returns:
            memory_id: 插入的记忆ID
        """
        

        key_content = memory.key_content
        dense_vec, sparse_vec = self._get_embedding(key_content)
        keywords = self._extract_keywords(key_content)

        memory.dense_vector = dense_vec
        memory.sparse_vector = sparse_vec
        memory.keywords = keywords


        self._update_clusters(memory)

        self.memories_item.append(memory)


        # logger.info(f"Inserted memory to database '{self.user_id}'")
        return memory

    # not
    def insert(
        self,
        original_text: str,
        key_content: str,
        category: str,
        speaker: str,
        timestamp: float,
        speaker_id: str,
        object_type: str = "",
        dia_id: List[str] = None,
        **extra_fields
    ) -> str:
        """插入记忆数据

        Args:
            original_text: 原始文本
            key_content: 关键内容
            category: 数据类别（记忆元/记忆片段）
            speaker: 说话人
            timestamp: 说话时间戳
            speaker_id: 说话ID
            object_type: 存储对象类别
            **extra_fields: 自适应更多字段

        Returns:
            memory_id: 插入的记忆ID
        """
        memory_id = self._generate_id()

        dense_vec, sparse_vec = self._get_embedding(key_content)
        keywords = self._extract_keywords(key_content)

        memory = MemoryItem(
            memory_id=memory_id,
            original_text=original_text,
            key_content=key_content,
            category=category,
            speaker=speaker,
            timestamp=timestamp,
            speaker_id=speaker_id,
            dense_vector=dense_vec,
            sparse_vector=sparse_vec,
            keywords=keywords,
            object_type=object_type,
            extra_fields=extra_fields,
            dia_id=dia_id,
        )

        if category == "永久记忆":
            self.permanent_memories.append(memory)
        elif categor == "记忆颗粒":
            self.memories.append(memory)
        else:
            raise ValueError("insert memory not support")

        self._update_clusters(memory)

        self._save_db()
        self._save_clusters()

        logger.info(f"Inserted memory to database '{self.user_id}'")
        return memory

    def _update_clusters(self, memory: MemoryItem):
        """更新聚类 - 聚类向量在每次插入时动态变化"""
        cluster_threshold = _config.db_cluster_threshold

        if not memory.dense_vector:
            return

        if not NUMPY_AVAILABLE:
            new_cluster_id = self.cluster_counter + 1
            self.cluster_counter = new_cluster_id
            self.clusters[new_cluster_id] = Cluster(
                cluster_id=new_cluster_id,
                vector=memory.dense_vector.copy(),
                member_ids=[memory.memory_id]
            )
            memory.cluster_id = new_cluster_id
            return

        memory_vec = np.array(memory.dense_vector)
        best_cluster = None
        best_similarity = -1

        for cluster in self.clusters.values():
            if not cluster.vector:
                continue
            cluster_vec = np.array(cluster.vector)
            norm_mem = np.linalg.norm(memory_vec)
            norm_clu = np.linalg.norm(cluster_vec)
            if norm_mem == 0 or norm_clu == 0:
                continue
            similarity = np.dot(memory_vec, cluster_vec) / (norm_mem * norm_clu)

            if similarity > best_similarity:
                best_similarity = similarity
                best_cluster = cluster

        if best_cluster and best_similarity >= cluster_threshold:
            best_cluster.member_ids.append(memory.memory_id)
            n = len(best_cluster.member_ids)
            new_vector = (np.array(best_cluster.vector) * (n - 1) + memory_vec) / n
            best_cluster.vector = new_vector.tolist()
            memory.cluster_id = best_cluster.cluster_id
            logger.debug(f"Memory {memory.memory_id} added to cluster {best_cluster.cluster_id}")
        else:
            new_cluster_id = self.cluster_counter + 1
            self.cluster_counter = new_cluster_id
            new_cluster = Cluster(
                cluster_id=new_cluster_id,
                vector=memory.dense_vector.copy(),
                member_ids=[memory.memory_id]
            )
            self.clusters[new_cluster_id] = new_cluster
            memory.cluster_id = new_cluster_id
            logger.debug(f"Memory {memory.memory_id} created new cluster {new_cluster_id}")

    def search(
        self,
        query: str,
        memories,
        top_k: Optional[int] = None
    ) -> List[Tuple[MemoryItem, float]]:
        """数据检索 - 3重计算得分，按4:3:3合并得分

        Args:
            query: 查询文本
            top_k: 返回数量，默认从环境变量RETRIEVAL_TOP_K获取

        Returns:
            List[(MemoryItem, total_score)]: 按得分降序排列的结果
        """
        if top_k is None:
            top_k = _config.db_retrieval_top_k

        if top_k <= 0:
            return []

        if not query:
            return [(m, 0.0) for m in memories[:top_k]]

        query_dense, query_sparse = self._get_embedding(query)
        query_keywords = self._extract_keywords(query)

        results = []
        for memory in memories:
            if not memory.dense_vector:
                continue

            sparse_score = self._compute_sparse_score(query_sparse, memory.sparse_vector)
            dense_score = self._compute_dense_score(query_dense, memory.dense_vector)
            keyword_score = self._compute_keyword_score(query_keywords, memory.keywords)

            total_score = (
                _config.db_retrieval_weights[0] * sparse_score +
                _config.db_retrieval_weights[1] * dense_score +
                _config.db_retrieval_weights[2] * keyword_score
            )

            results.append((memory, total_score))
        


        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    def _compute_sparse_score(self, vec1: Optional[List[float]], vec2: Optional[List[float]]) -> float:
        """计算稀疏向量得分 (IOU)"""
        if not NUMPY_AVAILABLE or not vec1 or not vec2:
            return 0.0
        v1 = np.array(vec1)
        v2 = np.array(vec2)
        v1_pos = np.maximum(v1, 0)
        v2_pos = np.maximum(v2, 0)
        intersection = np.sum(np.minimum(v1_pos, v2_pos))
        union = np.sum(np.maximum(v1_pos, v2_pos))
        return intersection / union if union > 0 else 0.0

    def _compute_dense_score(self, vec1: Optional[List[float]], vec2: Optional[List[float]]) -> float:
        """计算稠密向量得分 (余弦相似度)"""
        if not NUMPY_AVAILABLE or not vec1 or not vec2:
            return 0.0
        v1 = np.array(vec1)
        v2 = np.array(vec2)
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return np.dot(v1, v2) / (norm1 * norm2)

    def _compute_keyword_score(self, query_keywords: List[str], memory_keywords: List[str]) -> float:
        """计算关键词得分 (Jaccard)"""
        if not query_keywords or not memory_keywords:
            return 0.0
        query_set = set(query_keywords)
        memory_set = set(memory_keywords)
        intersection = len(query_set & memory_set)
        union = len(query_set | memory_set)
        return intersection / union if union > 0 else 0.0

    def get_clusters(self) -> List[Cluster]:
        """获取所有聚类

        Returns:
            List[Cluster]: 所有聚类列表
        """
        return list(self.clusters.values())

    def analyze_logs(self, query: str, results: List[Tuple[MemoryItem, float]]) -> str:
        """日志分析 - 在log中以数据库名字为文件夹保存每次查询及结果

        Args:
            query: 查询文本
            results: 检索结果

        Returns:
            str: 日志文件路径
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = self.log_path / f"query_{timestamp}.json"

        log_data = {
            'query': query,
            'timestamp': datetime.now().isoformat(),
            'db_name': self.db_name,
            'result_count': len(results),
            'results': [
                {
                    'memory_id': memory.memory_id,
                    'original_text': memory.original_text,
                    'key_content': memory.key_content,
                    'category': memory.category,
                    'speaker': memory.speaker,
                    'timestamp': memory.timestamp,
                    'score': score
                } for memory, score in results
            ]
        }

        with open(log_file, 'w', encoding='utf-8') as f:
            json.dump(log_data, f, ensure_ascii=False, indent=2)

        logger.info(f"Query log saved to {log_file}")
        return str(log_file)

    def get_memory(self, memory_id: str) -> Optional[MemoryItem]:
        """获取指定ID的记忆"""
        return self.memories.get(memory_id)

    def delete_memory(self, memory_id: str) -> bool:
        """删除记忆"""
        if memory_id in self.memories:
            memory = self.memories[memory_id]
            del self.memories[memory_id]

            if memory.cluster_id and memory.cluster_id in self.clusters:
                cluster = self.clusters[memory.cluster_id]
                if memory_id in cluster.member_ids:
                    cluster.member_ids.remove(memory_id)
                    if cluster.member_ids and NUMPY_AVAILABLE:
                        vectors = [self.memories[mid].dense_vector
                                   for mid in cluster.member_ids
                                   if mid in self.memories and self.memories[mid].dense_vector]
                        if vectors:
                            cluster.vector = np.mean(vectors, axis=0).tolist()

            self._save_db()
            self._save_clusters()
            return True
        return False

