"""
记忆提取模块测试
"""

import os
import sys
import time
import json
import unittest
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from config import Config
from src.orchestration.memory_extraction import MemoryExtractionService
from src.orchestration.memory_extraction.extractor import ConversationTurn
from src.modular.llm_client import reset_llm_service


class TestConversationTurn(unittest.TestCase):
    """对话轮次解析测试"""

    def setUp(self):
        Config.reset()

    def test_parse_turn_from_messages(self):
        """测试从消息列表解析轮次"""
        messages = [
            {
                "speaker_id": "user_1",
                "speaker_name": "Alice",
                "content": "Hello!",
                "timestamp": "2024-05-08T13:56:00"
            },
            {
                "speaker_id": "user_2",
                "speaker_name": "Bob",
                "content": "Hi there!",
                "timestamp": "2024-05-08T13:56:30"
            }
        ]

        service = MemoryExtractionService()
        conversation = {"messages": messages}
        turns = service.parse_turns(conversation)

        self.assertEqual(len(turns), 1)
        self.assertEqual(turns[0].speaker_id, "user_1")
        self.assertEqual(turns[0].listener_id, "user_2")
        self.assertEqual(turns[0].speaker_message, "Hello!")
        self.assertEqual(turns[0].listener_message, "Hi there!")


class TestMemoryExtractionService(unittest.TestCase):
    """记忆提取服务测试"""

    def setUp(self):
        Config.reset()
        reset_llm_service()
        self.service = MemoryExtractionService()

    def tearDown(self):
        reset_llm_service()

    def test_load_conversations(self):
        """测试加载对话数据"""
        data_path = "/root/autodl-tmp/Memory/MemMSF-V2/data/locomo10_processed.json"

        if not os.path.exists(data_path):
            self.skipTest(f"数据文件不存在: {data_path}")

        conversations = self.service.load_conversations(data_path)

        self.assertIsInstance(conversations, list)
        self.assertGreater(len(conversations), 0)
        print(f"\n  加载了 {len(conversations)} 个对话")

    def test_parse_turns(self):
        """测试解析对话轮次"""
        conversation = {
            "conversation_id": "test_1",
            "messages": [
                {
                    "speaker_id": "caroline",
                    "speaker_name": "Caroline",
                    "content": "Hey! How are you?",
                    "timestamp": "2024-05-08T13:56:00"
                },
                {
                    "speaker_id": "melanie",
                    "speaker_name": "Melanie",
                    "content": "I'm good! What's up?",
                    "timestamp": "2024-05-08T13:56:30"
                }
            ]
        }

        turns = self.service.parse_turns(conversation)

        print(f"\n  解析到 {len(turns)} 轮对话")
        for turn in turns:
            print(f"    轮次{turn.turn_id}: {turn.speaker_name} -> {turn.listener_name}")

        self.assertEqual(len(turns), 1)
        self.assertEqual(turns[0].speaker_name, "Caroline")
        self.assertEqual(turns[0].listener_name, "Melanie")

    def test_extract_from_turn_real_llm(self):
        """测试从轮次提取记忆（真实LLM调用）"""
        turn = ConversationTurn(
            turn_id=0,
            speaker_id="caroline",
            speaker_name="Caroline",
            listener_id="melanie",
            listener_name="Melanie",
            messages=[
                {
                    "speaker_id": "caroline",
                    "speaker_name": "Caroline",
                    "content": "I went to a LGBTQ support group yesterday and it was so powerful.",
                    "timestamp": "2024-05-08T13:57:00",
                    "metadata": {"dia_id": "D1:3", "session": "session_1"}
                },
                {
                    "speaker_id": "melanie",
                    "speaker_name": "Melanie",
                    "content": "Wow, that's cool! What happened?",
                    "timestamp": "2024-05-08T13:57:30",
                    "metadata": {"dia_id": "D1:4", "session": "session_1"}
                }
            ],
            timestamp=time.time()
        )

        print("\n=== 测试从轮次提取记忆（真实LLM调用） ===")
        print(f"  说话者: {turn.speaker_name}")
        print(f"  对话对象: {turn.listener_name}")
        print(f"  消息: {turn.speaker_message[:50]}...")

        print("\n  正在调用LLM提取记忆...")
        fragment, atoms = self.service.extract_from_turn(turn)

        print(f"\n  [MemoryFragment 返回]")
        print(f"    memory_id: {fragment.memory_id}")
        print(f"    key_content: {fragment.key_content}")
        print(f"    speaker: {fragment.speaker_name}")
        print(f"    category: {fragment.category}")

        print(f"\n  [MemoryAtom 返回] ({len(atoms)} 个)")
        for i, atom in enumerate(atoms):
            print(f"    {i+1}. {atom.key_content[:60]}...")

        stats = self.service.llm_service.get_module_stats("memory_extraction")
        if stats:
            print(f"\n  [LLM调用统计]")
            print(f"    调用次数: {stats['call_count']}")
            print(f"    输入token: {stats['total_input_tokens']}")
            print(f"    输出token: {stats['total_output_tokens']}")

        self.assertIsNotNone(fragment.key_content)
        self.assertGreater(len(fragment.key_content), 0)

    def test_process_conversation_real_llm(self):
        """测试处理整个对话（真实LLM调用）"""
        data_path = "/root/autodl-tmp/Memory/MemMSF-V2/data/locomo10_processed.json"

        if not os.path.exists(data_path):
            self.skipTest(f"数据文件不存在: {data_path}")

        conversations = self.service.load_conversations(data_path)

        if not conversations:
            self.skipTest("没有对话数据")

        print("\n=== 测试处理整个对话（真实LLM调用） ===")

        conv = conversations[0]
        conv_id = conv.get('conversation_id', 'unknown')
        print(f"  处理对话: {conv_id}")

        turns = self.service.parse_turns(conv)
        print(f"  解析到 {len(turns)} 轮对话")

        fragments = []
        atoms = []

        for i, turn in enumerate(turns[:3]):
            print(f"\n  处理第 {i+1} 轮对话...")
            fragment, turn_atoms = self.service.extract_from_turn(turn)
            fragments.append(fragment)
            atoms.extend(turn_atoms)
            print(f"    片段: {fragment.key_content[:40]}...")
            print(f"    原子: {len(turn_atoms)} 个")

        print(f"\n  [汇总]")
        print(f"    总记忆片段: {len(fragments)}")
        print(f"    总记忆元: {len(atoms)}")

        stats = self.service.llm_service.get_module_stats("memory_extraction")
        if stats:
            print(f"\n  [LLM调用统计]")
            print(f"    调用次数: {stats['call_count']}")
            print(f"    输入token: {stats['total_input_tokens']}")
            print(f"    输出token: {stats['total_output_tokens']}")


def run_tests():
    print("=" * 60)
    print("记忆提取模块测试")
    print("=" * 60)

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    suite.addTests(loader.loadTestsFromTestCase(TestConversationTurn))
    suite.addTests(loader.loadTestsFromTestCase(TestMemoryExtractionService))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    print("\n" + "=" * 60)
    if result.wasSuccessful():
        print("✓ 所有测试通过!")
    else:
        print("✗ 部分测试失败")
    print("=" * 60)

    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
