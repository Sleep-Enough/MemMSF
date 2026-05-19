"""
记忆更新模块测试
"""

import os
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from config import Config
from src.orchestration.memory_update import MemoryUpdateService
from src.core.unity import UnityService
from src.modular.base import MemoryItem, UserProfile


class TestMemoryUpdateService(unittest.TestCase):
    """记忆更新服务测试"""

    def setUp(self):
        Config.reset()
        self.service = MemoryUpdateService()

    def test_create_service(self):
        """测试创建服务"""
        print("\n=== 测试创建服务 ===")
        self.assertIsNotNone(self.service)
        self.assertIsNotNone(self.service.unity_service)
        self.assertEqual(self.service.last_update_time, 0)
        self.assertEqual(self.service.last_update_turn, 0)
        print("  ✓ 通过")

    def test_should_deep_update(self):
        """测试判断是否应该深度更新"""
        print("\n=== 测试判断是否应该深度更新 ===")

        self.assertFalse(self.service.should_deep_update(5, interval=10))
        print(f"    turn=5, interval=10: {self.service.should_deep_update(5, interval=10)}")

        self.assertTrue(self.service.should_deep_update(10, interval=10))
        print(f"    turn=10, interval=10: {self.service.should_deep_update(10, interval=10)}")

        self.assertTrue(self.service.should_deep_update(15, interval=10))
        print(f"    turn=15, interval=10: {self.service.should_deep_update(15, interval=10)}")

        self.service.last_update_turn = 10
        self.assertFalse(self.service.should_deep_update(15, interval=10))
        print(f"    after update, turn=15, interval=10: {self.service.should_deep_update(15, interval=10)}")

        print("  ✓ 通过")

    def test_update_on_interval_with_memories(self):
        """测试按间隔更新（传入记忆）"""
        print("\n=== 测试按间隔更新（传入记忆） ===")

        mock_memories = [
            MemoryItem(
                memory_id=f"mem{i}",
                original_text=f"测试记忆{i}",
                key_content=f"测试内容{i}",
                speaker="张三",
                speaker_id="zhangsan",
                timestamp=time.time(),
                cluster_id=i % 3
            )
            for i in range(10)
        ]

        deep_unit = self.service.update_on_interval(
            user_id="zhangsan",
            session_turn_count=10,
            recent_memories=mock_memories,
            interval=10
        )

        print(f"  [返回结果]")
        print(f"    user_id: {deep_unit.user_id}")
        print(f"    session_turns: {deep_unit.session_turns}")
        print(f"    updated_clusters数: {len(deep_unit.updated_clusters)}")
        print(f"    extracted_memories数: {len(deep_unit.extracted_memories)}")

        status = self.service.get_update_status()
        print(f"  [更新状态]")
        print(f"    last_update_turn: {status['last_update_turn']}")
        print(f"    time_since_last_update: {status['time_since_last_update']:.2f}s")

        self.assertIsNotNone(deep_unit)
        self.assertEqual(deep_unit.user_id, "zhangsan")
        print("  ✓ 通过")

    def test_update_on_interval_no_update_needed(self):
        """测试按间隔更新（未达到间隔）"""
        print("\n=== 测试按间隔更新（未达到间隔） ===")

        result = self.service.update_on_interval(
            user_id="zhangsan",
            session_turn_count=5,
            interval=10
        )

        print(f"  [返回结果]: {result}")
        self.assertIsNone(result)
        print("  ✓ 通过")

    def test_update_on_session_end(self):
        """测试会话结束时更新"""
        print("\n=== 测试会话结束时更新 ===")

        mock_memories = [
            MemoryItem(
                memory_id=f"mem{i}",
                original_text=f"会话结束记忆{i}",
                key_content=f"会话结束内容{i}",
                speaker="张三",
                speaker_id="zhangsan",
                timestamp=time.time(),
                cluster_id=i % 2
            )
            for i in range(5)
        ]

        deep_unit = self.service.update_on_session_end(
            user_id="zhangsan",
            session_id="session_001",
            recent_memories=mock_memories
        )

        print(f"  [返回结果]")
        print(f"    user_id: {deep_unit.user_id}")
        print(f"    session_turns: {deep_unit.session_turns}")
        print(f"    extracted_memories数: {len(deep_unit.extracted_memories)}")

        self.assertIsNotNone(deep_unit)
        print("  ✓ 通过")

    def test_force_update(self):
        """测试强制更新"""
        print("\n=== 测试强制更新 ===")

        deep_unit = self.service.force_update(user_id="zhangsan")

        print(f"  [返回结果]")
        print(f"    user_id: {deep_unit.user_id}")
        print(f"    session_turns: {deep_unit.session_turns}")

        self.assertIsNotNone(deep_unit)
        print("  ✓ 通过")

    def test_get_update_status(self):
        """测试获取更新状态"""
        print("\n=== 测试获取更新状态 ===")

        status = self.service.get_update_status()
        print(f"  [初始状态]")
        print(f"    last_update_time: {status['last_update_time']}")
        print(f"    last_update_turn: {status['last_update_turn']}")
        print(f"    time_since_last_update: {status['time_since_last_update']}")

        self.assertEqual(status['last_update_time'], 0)
        self.assertEqual(status['last_update_turn'], 0)

        self.service.force_update(user_id="zhangsan")
        status = self.service.get_update_status()
        print(f"  [更新后状态]")
        print(f"    last_update_time: {status['last_update_time']}")
        print(f"    last_update_turn: {status['last_update_turn']}")
        print(f"    time_since_last_update: {status['time_since_last_update']:.2f}s")

        self.assertGreater(status['last_update_time'], 0)
        print("  ✓ 通过")


def run_tests():
    print("=" * 60)
    print("记忆更新模块测试")
    print("=" * 60)

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromTestCase(TestMemoryUpdateService))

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