"""
记忆系统基类实现

所有基类支持 to_dict() / from_dict() 序列化，可存储到数据库
"""

import time
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any


@dataclass
class MemoryItem:
    """记忆单元基类

    记忆片段和记忆元的父类，定义记忆的基本结构
    """
    memory_id: str
    original_text: str
    key_content: str
    category: str
    speaker: str
    speaker_id: str
    timestamp: float
    sparse_vector: Optional[List[float]] = None
    dense_vector: Optional[List[float]] = None
    keywords: List[str] = field(default_factory=list)
    object_type: str = ""
    cluster_id: Optional[int] = None
    is_cluster_abstract: bool = False
    extra_fields: Dict[str, Any] = field(default_factory=dict)
    turn_id: int = 0
    
    dia_id: List[str] = field(default_factory=list)
    def to_dict(self) -> Dict:
        return asdict(self)
    
    def to_str(self) -> str:
        res = ' '.join([str(self.timestamp), self.key_content])

        return res

    def to_step3(self) -> Dict:
        res = asdict(self)

        res.pop("sparse_vector")
        res.pop("dense_vector")

        return res

    @classmethod
    def from_dict(cls, data: Dict) -> 'MemoryItem':
        extra = data.pop('extra_fields', {})
        obj = cls(**data)
        obj.extra_fields = extra
        return obj


@dataclass
class MemoryFragment(MemoryItem):
    """记忆片段

    从一轮对话中进行信息提取获得的数据，是记忆系统的基础输入
    与记忆元保留关联字段
    """

    session_id: str = ""
    # turn_id: int = 0
    atom_ids: List[str] = field(default_factory=list)
    extra_fields: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        data = super().to_dict()
        data['extra_fields'] = self.extra_fields
        return data


    @classmethod
    def from_dict(cls, data: Dict) -> 'MemoryFragment':
        extra = data.pop('extra_fields', {})
        obj = cls(**data)
        obj.extra_fields = extra
        return obj


@dataclass
class MemoryAtom(MemoryItem):
    """记忆元

    由大模型对记忆片段进行原子事实的切分结果
    与记忆片段保留关联字段
    """
    fragment_id: str = ""
    atom_content: str = ""
    session_id: str = ""
    # turn_id: int = 0
    extra_fields: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        data = super().to_dict()
        data['extra_fields'] = self.extra_fields
        return data

    @classmethod
    def from_dict(cls, data: Dict) -> 'MemoryAtom':
        extra = data.pop('extra_fields', {})
        obj = cls(**data)
        obj.extra_fields = extra
        return obj

@dataclass
class ConversationTurn:
    """一轮对话"""
    turn_id: int
    speaker_id: str
    speaker_name: str
    listener_id: str
    listener_name: str
    messages: List[Dict[str, Any]]
    timestamp: float
    session_id: str = ""
    dia_id: List[str] = field(default_factory=list)

    @property
    def speaker_message(self) -> str:
        # return f"dia_id: {self.messages[0].get('metadata', {}).get('dia_id', '')}" + self.messages[0]['content'] if self.messages else ""
        return f"timestamp: {self.messages[0].get('timestamp', '')}, content: {self.messages[0]['content']}" if self.messages else ""

    @property
    def listener_message(self) -> str:
        content = ''
        for msg in self.messages[1:]:
            # content += f"dia_id: {msg.get('metadata', {}).get('dia_id', '')}" + msg['content'] + "\n"
            content += f"timestamp: {msg.get('timestamp', '')}, content: {msg['content']}" if msg else "" + "\n"
        
        return content

    def to_dict(self) -> Dict:
        return asdict(self)

@dataclass
class TempMemory:
    """临时记忆

    记录用户的原始提问（不加入提示词的提问），记忆对方的回答
    支持向量存储，达到条件可转为永久记忆
    """
    memory_id: str
    speaker: str
    speaker_id: str
    original_query: str
    response: str
    timestamp: float
    dense_vector: Optional[List[float]] = None
    sparse_vector: Optional[List[float]] = None
    keywords: List[str] = field(default_factory=list)
    is_permanent: bool = False

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> 'TempMemory':
        return cls(**data)


@dataclass
class PermanentMemory:
    """永久记忆

    长期保存的记忆数据，独立存储
    """
    content: str
    memory_id: str = ''
    speaker: str = ''
    speaker_id: str = ''
    timestamp: float = 0
    dense_vector: Optional[List[float]] = None
    sparse_vector: Optional[List[float]] = None
    keywords: List[str] = field(default_factory=list)
    source: str = ""
    importance: float = 0.0
    last_accessed: float = field(default_factory=time.time)
    access_count: int = 0
    turn_id: int = -1

    def to_dict(self) -> Dict:
        return asdict(self)


    @classmethod
    def from_dict(cls, data: Dict) -> 'PermanentMemory':
        return cls(**data)


@dataclass
class Cluster:
    """聚类抽象

    统一记忆颗粒（记忆片段和记忆元统一聚类）
    """
    cluster_id: int
    vector: List[float]
    member_ids: List[str]
    member_type: str = ""
    keywords: List[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    is_abstract: bool = False

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> 'Cluster':
        return cls(**data)

