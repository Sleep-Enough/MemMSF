"""
MemMFS模块测试
"""

import os
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from config import Config
from src.MemMFS import MemMFSService
from src.modular.base import UserProfile


class TestMemMFSService(unittest.TestCase):
    """MemMFS服务测试"""

    def setUp(self):
        Config.reset()
        self.user_profile = UserProfile(
            user_id="zhangsan",
            name="张三",
            interests=["编程", "Python"]
        )
        self.service = MemMFSService(
            user_id="zhangsan",
            user_profile=self.user_profile
        )

    def test_create_service(self):
        """测试创建服务"""
        print("\n=== 测试创建服务 ===")
        self.assertIsNotNone(self.service)
        self.assertEqual(self.service.user_id, "zhangsan")
        self.assertEqual(self.service.user_profile.name, "张三")
        self.assertIsNotNone(self.service.memory_retrieval)
        self.assertIsNotNone(self.service.memory_extraction)
        self.assertIsNotNone(self.service.memory_update)
        print("  ✓ 通过")

    def test_service_initialization(self):
        """测试服务初始化参数"""
        print("\n=== 测试服务初始化参数 ===")

        print(f"    session_id: {self.service.session_id}")
        print(f"    conversation_turn: {self.service.conversation_turn}")
        print(f"    conversation_count: {len(self.service.conversation_history)}")

        self.assertIsNotNone(self.service.session_id)
        self.assertEqual(self.service.conversation_turn, 0)
        self.assertEqual(len(self.service.conversation_history), 0)
        print("  ✓ 通过")

    def test_get_conversation_history(self):
        """测试获取对话历史"""
        print("\n=== 测试获取对话历史 ===")

        history = self.service.get_conversation_history()
        print(f"    初始历史: {history}")
        self.assertEqual(len(history), 0)

        self.service.conversation_history.append({"role": "user", "content": "你好"})
        history = self.service.get_conversation_history()
        print(f"    添加后历史: {len(history)}条")
        self.assertEqual(len(history), 1)
        print("  ✓ 通过")

    def test_get_service_stats(self):
        """测试获取服务统计"""
        print("\n=== 测试获取服务统计 ===")

        stats = self.service.get_service_stats()
        print(f"    user_id: {stats['user_id']}")
        print(f"    session_id: {stats['session_id']}")
        print(f"    conversation_turn: {stats['conversation_turn']}")
        print(f"    conversation_count: {stats['conversation_count']}")

        self.assertEqual(stats['user_id'], "zhangsan")
        self.assertEqual(stats['conversation_turn'], 0)
        self.assertEqual(stats['conversation_count'], 0)
        print("  ✓ 通过")

    def test_end_session(self):
        """测试结束会话"""
        print("\n=== 测试结束会话 ===")

        self.service.conversation_turn = 5
        self.service.end_session()

        stats = self.service.get_service_stats()
        print(f"    更新后轮次: {stats['conversation_turn']}")
        print(f"    更新状态: {stats['memory_update_status']}")

        self.assertEqual(stats['conversation_turn'], 5)
        print("  ✓ 通过")

    def test_force_deep_update(self):
        """测试强制深度更新"""
        print("\n=== 测试强制深度更新 ===")

        self.service.conversation_turn = 3
        deep_unit = self.service.force_deep_update()

        print(f"    深度更新结果: user_id={deep_unit.user_id}")
        self.assertIsNotNone(deep_unit)
        self.assertEqual(deep_unit.user_id, "zhangsan")
        print("  ✓ 通过")


class TestMemMFSFlow(unittest.TestCase):
    """MemMFS流程测试"""

    def setUp(self):
        Config.reset()
        self.user_profile = UserProfile(
            user_id="zhangsan",
            name="张三",
            interests=["编程", "Python"]
        )

    def test_chat_flow_mock(self):
        """测试对话流程（模拟）"""
        print("\n=== 测试对话流程（模拟） ===")

        service = MemMFSService(
            user_id="zhangsan",
            user_profile=self.user_profile
        )

        print(f"  [初始状态]")
        print(f"    conversation_turn: {service.conversation_turn}")

        service.conversation_turn = 1
        service.conversation_history = [
            {"role": "user", "content": "你好，我想学习Python"},
            {"role": "assistant", "content": "Python是一门很棒的语言"}
        ]

        print(f"  [模拟一轮对话后]")
        print(f"    conversation_turn: {service.conversation_turn}")
        print(f"    conversation_count: {len(service.conversation_history)}")

        service.conversation_history.append({"role": "user", "content": "第二轮对话"})

        print(f"  [记忆提取后]")
        print(f"    conversation_turn: {service.conversation_turn}")

        stats = service.get_service_stats()
        print(f"  [最终统计]")
        print(f"    conversation_turn: {stats['conversation_turn']}")
        print(f"    conversation_count: {stats['conversation_count']}")

        self.assertEqual(service.conversation_turn, 1)
        print("  ✓ 通过")


def run_tests():
    print("=" * 60)
    print("MemMFS模块测试")
    print("=" * 60)

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromTestCase(TestMemMFSService))
    suite.addTests(loader.loadTestsFromTestCase(TestMemMFSFlow))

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