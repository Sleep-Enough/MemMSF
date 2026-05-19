"""
记忆提取服务实现

从对话数据中提取记忆片段和记忆元
"""

import sys
import json
import time
import uuid
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict, field

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))
from config import get_config
from src.modular.base import MemoryFragment, MemoryAtom, ConversationTurn
from src.modular.llm_client import get_llm_service
from src.modular.database import VectorDatabase

from collections import defaultdict

logger = logging.getLogger(__name__)
_config = get_config()




class MemoryExtractionService:
    """记忆提取服务"""

    def __init__(self, use_llm_response: bool = False, username: str = None):
        self.use_llm_response = use_llm_response
        self.username = username
        self.user_id = username
        self.llm_service = get_llm_service()
        self.extracted_fragments: List[MemoryFragment] = []
        self.extracted_atoms: List[MemoryAtom] = []
        self.unity_service = None

        self.log_result=[]
        self.time_log = defaultdict(list)

    def set_unity_service(self, unity_service):
        self.unity_service = unity_service

    def load_conversations(self, file_path: str) -> List[Dict]:
        """加载对话数据"""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data.get('conversations', [])

    def parse_turns(self, conversation: Dict) -> List[ConversationTurn]:
        """将对话解析为轮次

        以第一个说话者为用户。当用户说话时开始一个新轮次，
        之后其他人的发言都跟在用户发言的轮次里。
        """
        # turns = []

        # for con in conversation.get('conversations', []):
        #     turns.extend(self.parse_turns(con))


        turns = []
        messages = conversation.get('messages', [])

        if not messages:
            return turns

        current_turn = None
        turn_id = 1
        session_id = conversation.get('conversation_id', '')

        for msg in messages:
            speaker_id = msg.get('speaker_id', '')
            speaker_name = msg.get('speaker_name', speaker_id)

            if current_turn is None:
                current_turn = ConversationTurn(
                    turn_id=turn_id,
                    speaker_id=speaker_id,
                    speaker_name=speaker_name,
                    listener_id='',
                    listener_name='',
                    messages=[msg],
                    timestamp=msg.get('timestamp', ''),
                    session_id=msg.get('metadata', {}).get('session', session_id),
                    dia_id=[msg.get('metadata', {}).get('dia_id', '')], 
                )
            elif speaker_id == current_turn.speaker_id:
                turns.append(current_turn)
                turn_id += 1
                current_turn = ConversationTurn(
                    turn_id=turn_id,
                    speaker_id=speaker_id,
                    speaker_name=speaker_name,
                    listener_id='',
                    listener_name='',
                    messages=[msg],
                    timestamp=msg.get('timestamp', ''),
                    session_id=msg.get('metadata', {}).get('session', session_id),
                    dia_id=[msg.get('metadata', {}).get('dia_id', '')], 
                )
            else:
                current_turn.messages.append(msg)
                current_turn.dia_id.append(msg.get('metadata', {}).get('dia_id', ''))
                if not current_turn.listener_id:
                    current_turn.listener_id = speaker_id
                    current_turn.listener_name = speaker_name

        if current_turn is not None:
            turns.append(current_turn)

        return turns



    def extract_from_turn(
        self,
        turn: ConversationTurn,
        unity,
    ) -> Tuple[MemoryFragment, List[MemoryAtom]]:
        """从一轮对话中提取记忆

        Args:
            turn: 一轮对话
            context: 上下文信息（来自记忆提取元），如果为空则自动获取

        Returns:
            (记忆片段, 记忆元列表)
        """
        start_time = time.time()
        content = "speaker_name: " + turn.speaker_name + " - " + turn.speaker_message
        content += "listener_name: " + turn.listener_name + " - " + turn.listener_message
        # print()
        extraction_unit = unity.extract_memories(question=content)
        # print('=========='*10)
        # print(extraction_unit.to_dict())
        context = extraction_unit.get_context_for_extraction()
        # print(context)

        logger.info(f"[{self.user_id}] Processing turn {unity.session_turn_count} 提取元获取 time: {time.time() - start_time}")
        self.time_log['记忆提取元'].append(time.time() - start_time)
        start_time = time.time()

        fragment = self._extract_fragment(turn, context)
        logger.info(f"[{self.user_id}] Processing turn {unity.session_turn_count} 记忆片段 time: {time.time() - start_time}")
        self.time_log['记忆片段'].append(time.time() - start_time)
        start_time = time.time()

        atoms = self._extract_atoms(fragment)
        logger.info(f"[{self.user_id}] Processing turn {unity.session_turn_count} 记忆元 time: {time.time() - start_time}")
        self.time_log['记忆元'].append(time.time() - start_time)


        db = VectorDatabase.get_db()
        start_time = time.time()
        db.insert_memories_item(fragment)

        for atom in atoms:
            db.insert_memories_item(atom)
        
        db._save_db()
        db._save_clusters()
        logger.info(f"[{self.user_id}] Processing turn {unity.session_turn_count} 记忆颗粒入库 time: {time.time() - start_time}")


        result = {
            "turn_id": turn.session_id,
            "turn_timestamp": turn.timestamp,
            "dia_id": turn.dia_id,
            "turn_content": content,
            "extract_unity": context,
            "msg": turn.messages,
            "fragment": fragment.to_dict(),
            "atoms": [m.to_dict() for m in atoms],
        }

        self.log_result.append(result)

        return fragment, atoms

    def _extract_fragment(
        self,
        turn: ConversationTurn,
        context: str = ""
    ) -> MemoryFragment:
        """提取记忆片段

        基于当前一轮会话，形成记忆片段。
        结合提示词（需参考消息的元数据，如时间戳等），让大模型提取重要信息。
        """
        prompt = self._build_fragment_prompt(turn, context)

        messages = [{"role": "user", "content": prompt}]
        response = ""

        for chunk in self.llm_service.stream_chat(messages, module_tag="memory_extraction"):
            response += chunk

        key_content = response.strip()

        fragment = MemoryFragment(
            memory_id=f"frag_{uuid.uuid4().hex[:16]}",
            original_text=f"{turn.speaker_message} | {turn.listener_message}",
            key_content=key_content,
            speaker=turn.speaker_name,
            speaker_id=turn.speaker_id,
            timestamp=turn.timestamp,
            session_id=turn.session_id,
            turn_id=turn.turn_id,
            category="记忆片段",
            dia_id=turn.dia_id,
        )

        return fragment

    def _build_fragment_prompt(self, turn: ConversationTurn, context: str = "") -> str:
        """构建记忆片段提取提示词"""
        speaker = turn.speaker_name
        listener = turn.listener_name
        speaker_msg = turn.speaker_message
        listener_msg = turn.listener_message
        timestamp = turn.messages[0].get('timestamp', 'unknown')

        prompt = f"""你是一个记忆提取专家。请从以下对话中提取重要的记忆信息。

            对话时间: {timestamp}
            说话者: {speaker}
            对话对象: {listener}

            对话内容:
            {speaker}: {speaker_msg}
            {listener}: {listener_msg}
            """

        if context:
            prompt += f"\n上下文信息:\n{context}\n"

        prompt += """
            请提取这段对话中的重要信息，形成一个简洁的中文记忆摘要。
            只返回一个记忆摘要，不要其他解释。

            摘要中，请包含必要的时间信息作为补充，如果存在相对时间，请转换成绝对时间。

            记忆摘要:"""

        return prompt

    def _extract_atoms(self, fragment: MemoryFragment) -> List[MemoryAtom]:
        """提取记忆元

        再次调用大模型，形成若干记忆元
        """
        prompt = self._build_atoms_prompt(fragment)

        messages = [{"role": "user", "content": prompt}]
        response = ""

        for chunk in self.llm_service.stream_chat(messages, module_tag="memory_extraction"):
            response += chunk

        atoms = self._parse_atoms_response(response, fragment)

        return atoms

    def _build_atoms_prompt(self, fragment: MemoryFragment) -> str:
        """构建记忆元提取提示词"""
        prompt = f"""你是一个记忆提取专家。请将以下记忆片段分解为若干原子事实（记忆元）。

            记忆片段: {fragment.key_content}
            原始对话: {fragment.original_text}
            说话者: {fragment.speaker}

            请将记忆片段分解为1-3个原子事实，每个原子事实应该：
            1. 是一个独立的信息点
            2. 可以单独存储和检索
            3. 保留了关键信息
            4. 包含了必要的时间信息作为补充,如果时间不必要就不用包含
            5. 每个原子事实必须是仅仅的一段字符串

            以JSON数组格式返回，示例：
            ["原子事实1", "原子事实2", "原子事实3"]

            只返回JSON数组，不要其他解释。"""

        return prompt

    def _parse_atoms_response(
        self,
        response: str,
        fragment: MemoryFragment
    ) -> List[MemoryAtom]:
        """解析记忆元响应"""
        try:
            response = response.strip()
            if response.startswith("```"):
                lines = response.split('\n')
                response = '\n'.join(lines[1:-1])

            atoms_texts = json.loads(response)
            """
            [
            {
                "timestamp": "2023-08-17T13:51:00",
                "content": "Caroline对Melanie分享的陶艺作品表示赞赏，并表达期待看到更多作品"
            },
            {
                "timestamp": "2023-08-17T13:51:30",
                "content": "Melanie展示了她制作的带有彩色设计的碗，并表示非常自豪，同时提及该作品是她在陶艺工作坊中的成果"
            }
            ]
            """

            atoms = []
            for i, item in enumerate(atoms_texts):
                if isinstance(item, str):
                    atom_text = item
                elif isinstance(item, dict):
                    if not item:
                        continue
                    atom_text = list(item.values())[0]
                    if atom_text is None:
                        atom_text = list(item.keys())[0]
                else:
                    atom_text = str(item)
                atom = MemoryAtom(
                    memory_id=f"atom_{uuid.uuid4().hex[:16]}",
                    original_text=atom_text,
                    key_content=atom_text,
                    speaker=fragment.speaker,
                    speaker_id=fragment.speaker_id,
                    timestamp=fragment.timestamp,
                    fragment_id=fragment.memory_id,
                    atom_content=atom_text,
                    session_id=fragment.session_id,
                    turn_id=fragment.turn_id,
                    category="记忆元",
                    dia_id=fragment.dia_id,
                )
                atoms.append(atom)

            return atoms

        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse atoms response: {e}, response: {response}")
            return []


def main():
    """测试入口"""
    print("=" * 60)
    print("记忆提取模块测试")
    print("=" * 60)

    service = MemoryExtractionService(use_llm_response=False)

    data_path = "/root/autodl-tmp/Memory/MemMSF-V2/data/locomo10_processed.json"
    conversations = service.load_conversations(data_path)

    print(f"\n加载了 {len(conversations)} 个对话")

    if conversations:
        conv = conversations[0]
        print(f"\n处理对话: {conv.get('conversation_id', 'unknown')}")

        turns = service.parse_turns(conv)
        print(f"解析到 {len(turns)} 轮对话")

        if turns:
            turn = turns[0]
            print(f"\n第一轮对话:")
            print(f"  说话者: {turn.speaker_name} ({turn.speaker_id})")
            print(f"  对话对象: {turn.listener_name} ({turn.listener_id})")
            print(f"  说话者消息: {turn.speaker_message[:50]}...")
            print(f"  对话对象消息: {turn.listener_message[:50]}...")

            print("\n正在提取记忆（调用LLM）...")
            fragment, atoms = service.extract_from_turn(turn)

            print(f"\n[记忆片段]")
            print(f"  memory_id: {fragment.memory_id}")
            print(f"  key_content: {fragment.key_content}")
            print(f"  speaker: {fragment.speaker}")

            print(f"\n[记忆元] ({len(atoms)} 个)")
            for i, atom in enumerate(atoms):
                print(f"  {i+1}. {atom.key_content[:50]}...")

            stats = service.llm_service.get_module_stats("memory_extraction")
            if stats:
                print(f"\n[LLM调用统计]")
                print(f"  调用次数: {stats['call_count']}")
                print(f"  输入token: {stats['total_input_tokens']}")
                print(f"  输出token: {stats['total_output_tokens']}")

    print("\n" + "=" * 60)
    print("测试完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
