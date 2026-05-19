"""
LoCoMo数据集处理脚本
将LoCoMo原始数据转换为标准格式并保存为JSON
"""
import json
from pathlib import Path
from datetime import datetime, timedelta
from typing import List, Optional
import sys
import os

# 添加项目路径以便导入模块
sys.path.insert(0, str(Path(__file__).parent.parent))

from datetime import datetime


class Message:
    """消息数据模型"""
    def __init__(self, speaker_id: str, speaker_name: str, content: str, 
                 timestamp: datetime, metadata: dict = None):
        self.speaker_id = speaker_id
        self.speaker_name = speaker_name
        self.content = content
        self.timestamp = timestamp
        self.metadata = metadata or {}

    def to_dict(self):
        return {
            "speaker_id": self.speaker_id,
            "speaker_name": self.speaker_name,
            "content": self.content,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "metadata": self.metadata
        }


class Conversation:
    """对话数据模型"""
    def __init__(self, conversation_id: str, messages: List[Message], metadata: dict = None):
        self.conversation_id = conversation_id
        self.messages = messages
        self.metadata = metadata or {}

    def to_dict(self):
        return {
            "conversation_id": self.conversation_id,
            "messages": [msg.to_dict() for msg in self.messages],
            "metadata": self.metadata
        }


class QAPair:
    """问答对数据模型"""
    def __init__(self, question_id: str, question: str, answer: str, 
                 category: str = None, evidence: List[str] = None, metadata: dict = None):
        self.question_id = question_id
        self.question = question
        self.answer = answer
        self.category = category
        self.evidence = evidence or []
        self.metadata = metadata or {}

    def to_dict(self):
        return {
            "question_id": self.question_id,
            "question": self.question,
            "answer": self.answer,
            "category": self.category,
            "evidence": self.evidence,
            "metadata": self.metadata
        }


class Dataset:
    """数据集数据模型"""
    def __init__(self, dataset_name: str, conversations: List[Conversation], 
                 qa_pairs: List[QAPair], metadata: dict = None):
        self.dataset_name = dataset_name
        self.conversations = conversations
        self.qa_pairs = qa_pairs
        self.metadata = metadata or {}

    def to_dict(self):
        return {
            "dataset_name": self.dataset_name,
            "conversations": [conv.to_dict() for conv in self.conversations],
            "qa_pairs": [qa.to_dict() for qa in self.qa_pairs],
            "metadata": self.metadata
        }


def parse_locomo_timestamp(timestamp_str: str) -> Optional[datetime]:
    """
    解析LoCoMo时间戳格式
    输入格式: "1:56 pm on 8 May, 2023"
    """
    if not timestamp_str or timestamp_str.lower() == "unknown":
        return None
    
    timestamp_str = timestamp_str.replace("\\s+", " ").strip()
    
    try:
        return datetime.strptime(timestamp_str, "%I:%M %p on %d %B, %Y")
    except ValueError:
        print(f"Warning: Failed to parse timestamp '{timestamp_str}'")
        return None


def convert_locomo_conversation(conversation_data: dict, conv_id: str, 
                                max_content_length: Optional[int] = None) -> Conversation:
    """转换LoCoMo对话格式"""
    
    # 获取所有session键
    session_keys = sorted(
        [key for key in conversation_data.keys() 
         if key.startswith("session_") and not key.endswith("_date_time")],
        key=lambda x: int(x.split("_")[1])
    )
    
    # 解析session时间
    session_times = []
    base_time = datetime(2024, 1, 1, 0, 0, 0)
    
    for idx, session_key in enumerate(session_keys):
        time_key = f"{session_key}_date_time"
        time_str = conversation_data.get(time_key, "")
        
        session_time = parse_locomo_timestamp(time_str)
        
        if session_time is None:
            # 使用伪造时间
            session_time = base_time + timedelta(hours=idx)
            is_fake = True
        else:
            # 将年份调整为2024（避免时间冲突）
            # session_time = session_time.replace(year=2024)
            is_fake = False
        
        session_times.append({
            "time": session_time,
            "is_fake": is_fake
        })
    
    messages = []
    
    # 处理每个session的消息
    for session_idx, session_key in enumerate(session_keys):
        session_messages = conversation_data.get(session_key, [])
        current_session_time = session_times[session_idx]["time"]
        is_fake_timestamp = session_times[session_idx]["is_fake"]
        
        # 计算消息时间间隔
        num_messages = len(session_messages)
        default_interval = 30
        
        if num_messages > 1:
            required_duration = (num_messages - 1) * default_interval
            
            if session_idx + 1 < len(session_times):
                next_session_time = session_times[session_idx + 1]["time"]
                available_duration = (next_session_time - current_session_time).total_seconds()
                
                if available_duration <= 0:
                    time_interval = default_interval
                elif required_duration > available_duration * 0.9:
                    time_interval = (available_duration * 0.9) / (num_messages - 1)
                else:
                    time_interval = default_interval
            else:
                time_interval = default_interval
        else:
            time_interval = 0
        
        # 转换每条消息
        for msg_idx, msg in enumerate(session_messages):
            # 解析消息时间戳
            if 'time' in msg and msg['time']:
                try:
                    msg_timestamp = datetime.fromisoformat(msg['time'])
                    timestamp_source = "message_level"
                except:
                    msg_timestamp = current_session_time + timedelta(seconds=msg_idx * time_interval)
                    timestamp_source = "fake" if is_fake_timestamp else "session_level"
            else:
                msg_timestamp = current_session_time + timedelta(seconds=msg_idx * time_interval)
                timestamp_source = "fake" if is_fake_timestamp else "session_level"
            
            # 处理图片信息
            content = msg.get('text', '')
            if msg.get("img_url"):
                blip_caption = msg.get("blip_caption", "an image")
                speaker_name = msg.get("speaker", "Unknown")
                content = f"[{speaker_name} shared an image: {blip_caption}] {content}"
            
            # 应用内容长度限制
            if max_content_length and len(content) > max_content_length:
                content = content[:max_content_length]
            
            speaker = msg.get('speaker', 'Unknown')
            
            message = Message(
                speaker_id=f"{speaker.lower().replace(' ', '_')}_{conv_id}",
                speaker_name=speaker,
                content=content,
                timestamp=msg_timestamp,
                metadata={
                    "session": session_key,
                    "dia_id": msg.get("dia_id"),
                    "img_url": msg.get("img_url"),
                    "blip_caption": msg.get("blip_caption"),
                    "query": msg.get("query"),
                    "timestamp_source": timestamp_source
                }
            )
            messages.append(message)
    
    return Conversation(
        conversation_id=conv_id,
        messages=messages,
        metadata={
            "speaker_a": conversation_data.get("speaker_a"),
            "speaker_b": conversation_data.get("speaker_b"),
        }
    )


def convert_locomo_qa_pair(qa_item: dict, conv_id: str, qa_idx: int) -> QAPair:
    """转换LoCoMo QA对"""
    
    metadata = {"conversation_id": conv_id}
    
    if "all_options" in qa_item:
        metadata["all_options"] = qa_item["all_options"]
    
    question_id = qa_item.get("question_id")
    if not question_id:
        question_id = f"{conv_id}_qa{qa_idx}"
    
    category = qa_item.get("category")
    if category is not None:
        category = str(category)
    
    return QAPair(
        question_id=question_id,
        question=qa_item.get("question", ""),
        answer=qa_item.get("answer", ""),
        category=category,
        evidence=qa_item.get("evidence", []),
        metadata=metadata
    )


def load_locomo_dataset(data_path: str, dataset_name: str = "locomo",
                        max_content_length: Optional[int] = None) -> Dataset:
    """加载LoCoMo格式数据集"""
    
    with open(data_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)
    
    conversations = []
    qa_pairs = []
    
    for idx, item in enumerate(raw_data):
        conv_id = f"{dataset_name}_{idx}"
        conversation_data = item.get("conversation", {})
        qa_data = item.get("qa", [])
        
        # 转换对话
        conversation = convert_locomo_conversation(
            conversation_data, conv_id, 
            max_content_length=max_content_length
        )
        conversations.append(conversation)
        
        # 转换QA对
        for qa_idx, qa_item in enumerate(qa_data):
            qa_pair = convert_locomo_qa_pair(qa_item, conv_id, qa_idx)
            qa_pairs.append(qa_pair)
    
    return Dataset(
        dataset_name=dataset_name,
        conversations=conversations,
        qa_pairs=qa_pairs,
        metadata={"total_conversations": len(conversations)}
    )


def main():
    """主函数"""
    # 配置路径
    input_path = "/root/autodl-tmp/Memory/EverMemOS/output/dataset/locomo10.json"
    output_path = "/root/autodl-tmp/Memory/MemMSF-V2/data/locomo10_processed.json"
    
    print(f"Loading LoCoMo dataset from: {input_path}")
    
    # 加载并转换数据
    dataset = load_locomo_dataset(input_path, dataset_name="locomo")
    
    print(f"Loaded {len(dataset.conversations)} conversations")
    print(f"Loaded {len(dataset.qa_pairs)} QA pairs")
    
    # 转换为字典并保存
    output_data = dataset.to_dict()
    
    print(f"Saving to: {output_path}")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    
    print("Done!")
    
    # 打印示例数据
    print("\n=== 示例数据 ===")
    print(f"Conversation ID: {dataset.conversations[0].conversation_id}")
    print(f"Message count: {len(dataset.conversations[0].messages)}")
    print(f"First message: {dataset.conversations[0].messages[0].to_dict()}")
    print(f"\nFirst QA:")
    print(f"  Question: {dataset.qa_pairs[0].question}")
    print(f"  Answer: {dataset.qa_pairs[0].answer}")
    print(f"  Category: {dataset.qa_pairs[0].category}")


if __name__ == "__main__":
    main()
