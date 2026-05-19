"""
记忆核心元模块测试
"""

import os
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from config import Config
from src.core.unity import (
    UnityService,
    TempSessionSurface,
    PermanentMemorySurface,
    MemoryExtractionUnit,
    DeepUpdateUnit,
    MemoryRetrievalUnit,
    MemoryRecallUnit
)
from src.modular.base import (
    MemoryItem,
    MemoryFragment,
    MemoryAtom,
    UserProfile,
    MemoryTrend
)
from src.modular.llm_client import get_llm_service, reset_llm_service


class TestTempSessionSurface(unittest.TestCase):
    """临时会话面测试"""

    def setUp(self):
        Config.reset()

    def test_create_temp_session(self):
        """测试创建临时会话"""
        session = TempSessionSurface(session_id="session001")
        self.assertEqual(session.session_id, "session001")
        self.assertEqual(len(session.turns), 0)

    def test_add_turn(self):
        """测试添加对话轮次"""
        session = TempSessionSurface(session_id="session001")
        session.add_turn({"turn": 1, "user": "你好", "assistant": "你好"})
        self.assertEqual(len(session.turns), 1)
        self.assertEqual(session.current_turn, 1)

    def test_add_memory_item(self):
        """测试添加记忆单元"""
        session = TempSessionSurface(session_id="session001")
        item = MemoryItem(
            memory_id="mem001",
            original_text="测试",
            key_content="测试内容",
            speaker="张三",
            speaker_id="zhangsan",
            timestamp=time.time()
        )
        session.add_memory_item(item)
        self.assertEqual(len(session.memory_items), 1)


class TestPermanentMemorySurface(unittest.TestCase):
    """永久记忆面测试"""

    def test_create_permanent_memory_surface(self):
        """测试创建永久记忆面"""
        surface = PermanentMemorySurface(memories=[], total_count=0)
        self.assertEqual(surface.total_count, 0)

    def test_get_by_ratio(self):
        """测试按比例返回"""
        from src.modular.base import PermanentMemory
        memories = [
            PermanentMemory(
                memory_id=f"perm{i}",
                speaker="张三",
                speaker_id="zhangsan",
                content=f"记忆{i}",
                timestamp=time.time()
            )
            for i in range(10)
        ]
        surface = PermanentMemorySurface(memories=memories, total_count=10)
        result = surface.get_by_ratio(0.6)
        self.assertEqual(len(result), 6)


class TestMemoryExtractionUnit(unittest.TestCase):
    """记忆提取元测试"""

    def test_create_extraction_unit(self):
        """测试创建记忆提取元"""
        temp_session = TempSessionSurface(session_id="session001")
        perm_surface = PermanentMemorySurface()

        profile = UserProfile(user_id="zhangsan", name="张三")
        trend = MemoryTrend(user_id="zhangsan", topics={"编程": 0.8})

        unit = MemoryExtractionUnit(
            temp_session=temp_session,
            permanent_memory=perm_surface,
            user_profile=profile,
            memory_trend=trend
        )

        self.assertIsNotNone(unit.temp_session)
        self.assertEqual(unit.user_profile.name, "张三")

    def test_get_context_for_extraction(self):
        """测试获取提取上下文"""
        temp_session = TempSessionSurface(session_id="session001")
        temp_session.add_turn({"turn": 1, "content": "测试对话"})

        perm_surface = PermanentMemorySurface()
        profile = UserProfile(user_id="zhangsan", name="张三", interests=["编程"])

        unit = MemoryExtractionUnit(
            temp_session=temp_session,
            permanent_memory=perm_surface,
            user_profile=profile
        )

        context = unit.get_context_for_extraction()
        self.assertIn("临时会话", context)
        self.assertIn("个人属性", context)


class TestDeepUpdateUnit(unittest.TestCase):
    """深度更新元测试"""

    def test_create_deep_update_unit(self):
        """测试创建深度更新元"""
        unit = DeepUpdateUnit(user_id="zhangsan")
        self.assertIsNotNone(unit)
        self.assertEqual(len(unit.updated_clusters), 0)
        self.assertEqual(unit.user_id, "zhangsan")

    def test_get_recent_memories_with_session_id(self):
        """测试按session_id获取最近记忆"""
        print("\n=== 测试按session_id获取最近记忆 ===")
        unit = DeepUpdateUnit(user_id="zhangsan")

        memories = unit.get_recent_memories_from_db(session_id="test_session")
        print(f"  [返回数据]")
        print(f"    获取的记忆数量: {len(memories)}")
        print(f"    使用的session_id: test_session")

        self.assertIsInstance(memories, list)
        print("  ✓ 通过")

    def test_get_recent_memories_without_session_id(self):
        """测试不指定session_id获取最近记忆"""
        print("\n=== 测试不指定session_id获取最近记忆 ===")
        unit = DeepUpdateUnit(user_id="zhangsan")

        memories = unit.get_recent_memories_from_db()
        print(f"  [返回数据]")
        print(f"    获取的记忆数量: {len(memories)}")

        self.assertIsInstance(memories, list)
        print("  ✓ 通过")


class TestMemoryRetrievalUnit(unittest.TestCase):
    """记忆检索元测试"""

    def test_create_retrieval_unit(self):
        """测试创建记忆检索元"""
        temp_session = TempSessionSurface(session_id="session001")
        profile = UserProfile(user_id="zhangsan", name="张三")

        unit = MemoryRetrievalUnit(
            temp_session=temp_session,
            user_profile=profile
        )

        self.assertEqual(unit.user_profile.name, "张三")

    def test_get_context_for_retrieval(self):
        """测试获取检索上下文"""
        temp_session = TempSessionSurface(session_id="session001")
        profile = UserProfile(user_id="zhangsan", name="张三", interests=["编程"])

        unit = MemoryRetrievalUnit(
            temp_session=temp_session,
            user_profile=profile
        )

        context = unit.get_context_for_retrieval()
        self.assertIn("用户信息", context)
        self.assertIn("张三", context)


class TestMemoryRecallUnit(unittest.TestCase):
    """记忆回忆元测试"""

    def test_create_recall_unit(self):
        """测试创建记忆回忆元"""
        temp_session = TempSessionSurface(session_id="session001")
        retrieval_unit = MemoryRetrievalUnit(temp_session=temp_session)

        recall_unit = MemoryRecallUnit(
            user_input="你好",
            retrieval_unit=retrieval_unit
        )

        self.assertEqual(recall_unit.user_input, "你好")
        self.assertFalse(recall_unit.is_complete)

    def test_add_result(self):
        """测试添加回忆结果"""
        temp_session = TempSessionSurface(session_id="session001")
        retrieval_unit = MemoryRetrievalUnit(temp_session=temp_session)
        recall_unit = MemoryRecallUnit(user_input="你好", retrieval_unit=retrieval_unit)

        item = MemoryItem(
            memory_id="mem001",
            original_text="测试",
            key_content="测试内容",
            speaker="张三",
            speaker_id="zhangsan",
            timestamp=time.time()
        )
        recall_unit.add_result(item)

        self.assertEqual(len(recall_unit.recall_results), 1)

    def test_set_complete(self):
        """测试设置完成"""
        temp_session = TempSessionSurface(session_id="session001")
        retrieval_unit = MemoryRetrievalUnit(temp_session=temp_session)
        recall_unit = MemoryRecallUnit(user_input="你好", retrieval_unit=retrieval_unit)

        recall_unit.set_complete("完成响应")

        self.assertTrue(recall_unit.is_complete)
        self.assertEqual(recall_unit.final_response, "完成响应")


class TestUnityService(unittest.TestCase):
    """统一服务测试"""

    def setUp(self):
        Config.reset()
        self.service = UnityService()

    def test_create_temp_session(self):
        """测试创建临时会话"""
        print("\n=== 测试创建临时会话 ===")
        session = self.service.create_temp_session("session001")
        print(f"  [TempSessionSurface 返回]")
        print(f"    session_id: {session.session_id}")
        print(f"    current_turn: {session.current_turn}")
        print(f"    turns数: {len(session.turns)}")
        self.assertEqual(session.session_id, "session001")
        print("  ✓ 通过")

    def test_add_turn_to_session(self):
        """测试添加对话轮次"""
        print("\n=== 测试添加对话轮次 ===")
        self.service.add_turn_to_session({"turn": 1, "content": "测试"})
        self.service.add_turn_to_session({"turn": 2, "content": "第二句"})
        print(f"  [添加后 Session 状态]")
        print(f"    current_turn: {self.service.current_session.current_turn}")
        print(f"    turns数: {len(self.service.current_session.turns)}")
        self.assertEqual(self.service.current_session.current_turn, 2)
        print("  ✓ 通过")

    def test_extract_memories(self):
        """测试记忆提取"""
        print("\n=== 测试记忆提取 ===")
        self.service.add_turn_to_session({"turn": 1, "content": "测试"})
        self.service.add_turn_to_session({"turn": 2, "content": "第二句"})
        profile = UserProfile(user_id="zhangsan", name="张三", interests=["编程"])

        unit = self.service.extract_memories(user_profile=profile)

        print(f"  [MemoryExtractionUnit 返回]")
        print(f"    temp_session.turns数: {len(unit.temp_session.turns)}")
        print(f"    permanent_memory.memories数: {len(unit.permanent_memory.memories)}")
        print(f"    user_profile.name: {unit.user_profile.name}")
        print(f"    memory_trend: {unit.memory_trend}")
        context = unit.get_context_for_extraction()
        print(f"    提取上下文预览:\n{context[:150]}...")
        self.assertIsInstance(unit, MemoryExtractionUnit)
        self.assertEqual(unit.user_profile.name, "张三")
        print("  ✓ 通过")

    def test_should_deep_update(self):
        """测试深度更新判断"""
        print("\n=== 测试深度更新判断 ===")
        for i in range(10):
            self.service.add_turn_to_session({"turn": i, "content": f"测试{i}"})
        print(f"  [当前状态]")
        print(f"    session_turn_count: {self.service.session_turn_count}")
        print(f"    should_deep_update: {self.service.should_deep_update()}")
        self.assertTrue(self.service.should_deep_update())
        print("  ✓ 通过")

    def test_create_retrieval_unit(self):
        """测试创建检索元"""
        print("\n=== 测试创建检索元 ===")
        profile = UserProfile(user_id="zhangsan", name="张三", interests=["编程", "音乐"])
        unit = self.service.create_retrieval_unit(user_profile=profile)

        print(f"  [MemoryRetrievalUnit 返回]")
        print(f"    temp_session.session_id: {unit.temp_session.session_id}")
        print(f"    user_profile.name: {unit.user_profile.name}")
        print(f"    user_profile.interests: {unit.user_profile.interests}")
        retrieval_context = unit.get_context_for_retrieval()
        print(f"    检索上下文预览:\n{retrieval_context[:150]}...")
        self.assertIsInstance(unit, MemoryRetrievalUnit)
        self.assertEqual(unit.user_profile.name, "张三")
        print("  ✓ 通过")

    def test_perform_deep_update_with_session_id(self):
        """测试深度更新（传入session_id）"""
        print("\n=== 测试深度更新（传入session_id） ===")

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

        deep_unit = self.service.perform_deep_update(
            user_id="zhangsan",
            recent_memories=mock_memories,
            session_id="test_session_001"
        )

        print(f"  [DeepUpdateUnit 返回]")
        print(f"    user_id: {deep_unit.user_id}")
        print(f"    session_turns: {deep_unit.session_turns}")
        print(f"    updated_clusters数: {len(deep_unit.updated_clusters)}")
        print(f"    extracted_memories数: {len(deep_unit.extracted_memories)}")
        print(f"    updated_at: {deep_unit.updated_at}")

        self.assertIsInstance(deep_unit, DeepUpdateUnit)
        self.assertEqual(deep_unit.user_id, "zhangsan")
        print("  ✓ 通过")


class TestUnityWithRealLLM(unittest.TestCase):
    """使用真实LLM的统一服务测试"""

    def setUp(self):
        Config.reset()
        self.service = UnityService()

    def tearDown(self):
        reset_llm_service()
        Config.reset()

    def test_recall_memories_with_llm(self):
        """测试记忆回忆（真实LLM调用）"""
        print("\n=== 测试记忆回忆（真实LLM调用） ===")

        self.service.add_turn_to_session({
            "turn": 1,
            "user": "我想学习Python",
            "assistant": "Python是一门很棒的编程语言"
        })

        profile = UserProfile(
            user_id="zhangsan",
            name="张三",
            interests=["编程", "Python"]
        )

        retrieval_unit = self.service.create_retrieval_unit(user_profile=profile)
        print(f"\n  [MemoryRetrievalUnit 返回]")
        print(f"    temp_session.session_id: {retrieval_unit.temp_session.session_id}")
        print(f"    user_profile.name: {retrieval_unit.user_profile.name}")
        retrieval_context = retrieval_unit.get_context_for_retrieval()
        print(f"    检索上下文:\n{retrieval_context[:200]}...")

        mock_search_results = [
            MemoryItem(
                memory_id="mem001",
                original_text="用户对Python编程感兴趣",
                key_content="学习Python",
                speaker="张三",
                speaker_id="zhangsan",
                timestamp=time.time()
            )
        ]

        recall_unit = self.service.recall_memories(
            user_input="我想学习Python",
            retrieval_unit=retrieval_unit,
            search_func=lambda q: mock_search_results
        )

        print(f"\n  [MemoryRecallUnit 返回]")
        print(f"    user_input: {recall_unit.user_input}")
        print(f"    iterations: {recall_unit.iterations}")
        print(f"    recall_results数量: {len(recall_unit.recall_results)}")
        print(f"    is_complete: {recall_unit.is_complete}")
        print(f"    final_response: {recall_unit.final_response[:150]}...")

        self.assertTrue(recall_unit.is_complete)
        self.assertIsNotNone(recall_unit.final_response)

        stats = self.service.llm_service.get_module_stats("unity_recall")
        if stats:
            print(f"\n  [LLM调用统计]")
            print(f"    模块标签: unity_recall")
            print(f"    调用次数: {stats['call_count']}")
            print(f"    输入token: {stats['total_input_tokens']}")
            print(f"    输出token: {stats['total_output_tokens']}")

        print("  ✓ 真实LLM调用测试通过")

    def test_generate_refined_query(self):
        """测试生成细化查询（真实LLM调用）"""
        print("\n=== 测试生成细化查询（真实LLM调用） ===")

        self.service.add_turn_to_session({
            "turn": 1,
            "content": "测试对话"
        })

        profile = UserProfile(user_id="zhangsan", name="张三", interests=["编程"])
        retrieval_unit = self.service.create_retrieval_unit(user_profile=profile)

        existing_results = [
            MemoryItem(
                memory_id="mem001",
                original_text="测试",
                key_content="测试内容",
                speaker="张三",
                speaker_id="zhangsan",
                timestamp=time.time()
            )
        ]

        print(f"\n  [输入]")
        print(f"    原始查询: 我想学习编程")
        print(f"    已检索结果数: {len(existing_results)}")

        refined_query = self.service._generate_refined_query(
            "我想学习编程",
            retrieval_unit,
            existing_results
        )

        print(f"\n  [细化查询返回]")
        print(f"    refined_query: {refined_query[:200]}...")

        self.assertIsNotNone(refined_query)
        self.assertGreater(len(refined_query), 0)

        stats = self.service.llm_service.get_module_stats("unity_recall")
        if stats:
            print(f"\n  [LLM调用统计]")
            print(f"    模块标签: unity_recall")
            print(f"    调用次数: {stats['call_count']}")
            print(f"    输入token: {stats['total_input_tokens']}")
            print(f"    输出token: {stats['total_output_tokens']}")

        print("  ✓ 生成细化查询测试通过")


def run_tests():
    print("=" * 60)
    print("记忆核心元模块测试")
    print("=" * 60)

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    suite.addTests(loader.loadTestsFromTestCase(TestTempSessionSurface))
    suite.addTests(loader.loadTestsFromTestCase(TestPermanentMemorySurface))
    suite.addTests(loader.loadTestsFromTestCase(TestMemoryExtractionUnit))
    suite.addTests(loader.loadTestsFromTestCase(TestDeepUpdateUnit))
    suite.addTests(loader.loadTestsFromTestCase(TestMemoryRetrievalUnit))
    suite.addTests(loader.loadTestsFromTestCase(TestMemoryRecallUnit))
    suite.addTests(loader.loadTestsFromTestCase(TestUnityService))
    suite.addTests(loader.loadTestsFromTestCase(TestUnityWithRealLLM))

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
