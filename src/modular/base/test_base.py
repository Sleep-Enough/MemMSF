"""
记忆系统基类模块测试
"""

import os
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.modular.base import (
    MemoryItem,
    MemoryFragment,
    MemoryAtom,
    TempMemory,
    PermanentMemory,
    UserProfile,
    MemoryTrend,
    Cluster,
    DatabaseStorage
)


class TestMemoryItem(unittest.TestCase):
    """记忆单元基类测试"""

    def test_create_memory_item(self):
        """测试创建记忆单元"""
        item = MemoryItem(
            memory_id="mem001",
            original_text="今天天气真好",
            key_content="天气好",
            speaker="张三",
            speaker_id="zhangsan",
            timestamp=time.time(),
            keywords=["天气", "好"]
        )

        self.assertEqual(item.memory_id, "mem001")
        self.assertEqual(item.original_text, "今天天气真好")
        self.assertEqual(item.keywords, ["天气", "好"])

    def test_to_dict_from_dict(self):
        """测试序列化/反序列化"""
        item = MemoryItem(
            memory_id="mem001",
            original_text="今天天气真好",
            key_content="天气好",
            speaker="张三",
            speaker_id="zhangsan",
            timestamp=time.time()
        )

        data = item.to_dict()
        restored = MemoryItem.from_dict(data)

        self.assertEqual(restored.memory_id, item.memory_id)
        self.assertEqual(restored.original_text, item.original_text)


class TestMemoryFragment(unittest.TestCase):
    """记忆片段测试"""

    def test_create_fragment(self):
        """测试创建记忆片段"""
        fragment = MemoryFragment(
            memory_id="frag001",
            original_text="我今天学会了Python编程",
            key_content="学习Python编程",
            speaker="张三",
            speaker_id="zhangsan",
            timestamp=time.time(),
            dia_id="dia001",
            session="session001",
            atom_ids=["atom001", "atom002"]
        )

        self.assertEqual(fragment.dia_id, "dia001")
        self.assertEqual(fragment.session, "session001")
        self.assertEqual(len(fragment.atom_ids), 2)

    def test_extra_fields(self):
        """测试扩展字段"""
        fragment = MemoryFragment(
            memory_id="frag001",
            original_text="测试",
            key_content="测试",
            speaker="张三",
            speaker_id="zhangsan",
            timestamp=time.time()
        )
        fragment.extra_fields = {"custom_field": "custom_value"}

        data = fragment.to_dict()
        restored = MemoryFragment.from_dict(data)

        self.assertEqual(restored.extra_fields.get("custom_field"), "custom_value")


class TestMemoryAtom(unittest.TestCase):
    """记忆元测试"""

    def test_create_atom(self):
        """测试创建记忆元"""
        atom = MemoryAtom(
            memory_id="atom001",
            original_text="我今天学会了Python编程",
            key_content="学习Python",
            speaker="张三",
            speaker_id="zhangsan",
            timestamp=time.time(),
            fragment_id="frag001",
            atom_content="学会了Python编程"
        )

        self.assertEqual(atom.fragment_id, "frag001")
        self.assertEqual(atom.atom_content, "学会了Python编程")


class TestTempMemory(unittest.TestCase):
    """临时记忆测试"""

    def test_create_temp_memory(self):
        """测试创建临时记忆"""
        temp = TempMemory(
            memory_id="temp001",
            speaker="张三",
            speaker_id="zhangsan",
            original_query="Python怎么学",
            response="多写代码多实践",
            timestamp=time.time()
        )

        self.assertEqual(temp.original_query, "Python怎么学")
        self.assertEqual(temp.response, "多写代码多实践")
        self.assertFalse(temp.is_permanent)

    def test_mark_permanent(self):
        """测试标记为永久记忆"""
        temp = TempMemory(
            memory_id="temp001",
            speaker="张三",
            speaker_id="zhangsan",
            original_query="Python怎么学",
            response="多写代码多实践",
            timestamp=time.time()
        )

        temp.is_permanent = True
        self.assertTrue(temp.is_permanent)


class TestPermanentMemory(unittest.TestCase):
    """永久记忆测试"""

    def test_create_permanent_memory(self):
        """测试创建永久记忆"""
        perm = PermanentMemory(
            memory_id="perm001",
            speaker="张三",
            speaker_id="zhangsan",
            content="用户喜欢Python编程",
            timestamp=time.time(),
            source="对话提取",
            importance=0.8
        )

        self.assertEqual(perm.content, "用户喜欢Python编程")
        self.assertEqual(perm.importance, 0.8)
        self.assertEqual(perm.access_count, 0)

    def test_update_access(self):
        """测试更新访问记录"""
        perm = PermanentMemory(
            memory_id="perm001",
            speaker="张三",
            speaker_id="zhangsan",
            content="测试内容",
            timestamp=time.time()
        )

        perm.access_count += 1
        perm.last_accessed = time.time()

        self.assertEqual(perm.access_count, 1)


class TestUserProfile(unittest.TestCase):
    """个人属性测试"""

    def test_create_user_profile(self):
        """测试创建用户画像"""
        profile = UserProfile(
            user_id="zhangsan",
            name="张三",
            age=25,
            gender="男",
            occupation="程序员",
            interests=["编程", "阅读"],
            preferences={"tone": "友好", "style": "简洁"}
        )

        self.assertEqual(profile.name, "张三")
        self.assertIn("编程", profile.interests)
        self.assertEqual(profile.preferences.get("tone"), "友好")

    def test_dynamic_update(self):
        """测试动态更新"""
        profile = UserProfile(
            user_id="zhangsan",
            name="张三"
        )

        old_time = profile.last_updated
        time.sleep(0.01)

        profile.update(name="李四", age=30)

        self.assertEqual(profile.name, "李四")
        self.assertEqual(profile.age, 30)
        self.assertGreater(profile.last_updated, old_time)


class TestMemoryTrend(unittest.TestCase):
    """记忆趋势测试"""

    def test_create_memory_trend(self):
        """测试创建记忆趋势"""
        trend = MemoryTrend(
            user_id="zhangsan",
            topics={"编程": 0.8, "音乐": 0.6},
            interaction_patterns=["技术讨论", "闲聊"],
            key_entities={"人名": ["张三", "李四"], "技术": ["Python"]}
        )

        self.assertEqual(len(trend.topics), 2)
        self.assertIn("技术讨论", trend.interaction_patterns)

    def test_update_topics(self):
        """测试更新话题"""
        trend = MemoryTrend(
            user_id="zhangsan",
            topics={"编程": 0.8}
        )

        trend.update_topics({"编程": 0.9, "音乐": 0.5})

        self.assertAlmostEqual(trend.topics["编程"], 0.85)
        self.assertEqual(trend.topics["音乐"], 0.5)
        self.assertEqual(trend.version, 2)


class TestCluster(unittest.TestCase):
    """聚类抽象测试"""

    def test_create_cluster(self):
        """测试创建聚类"""
        cluster = Cluster(
            cluster_id=1,
            vector=[0.1, 0.2, 0.3],
            member_ids=["mem001", "mem002"],
            keywords=["学习", "编程"]
        )

        self.assertEqual(cluster.cluster_id, 1)
        self.assertEqual(len(cluster.member_ids), 2)
        self.assertFalse(cluster.is_abstract)


class TestDatabaseStorage(unittest.TestCase):
    """数据库存储抽象测试"""

    def test_create_storage(self):
        """测试创建存储抽象"""
        storage = DatabaseStorage(
            storage_id="storage001",
            storage_type="vector",
            data_path="./data/vectors",
            metadata={"version": "1.0"}
        )

        self.assertEqual(storage.storage_type, "vector")
        self.assertEqual(storage.metadata.get("version"), "1.0")


def run_tests():
    print("=" * 60)
    print("记忆系统基类模块测试")
    print("=" * 60)

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    suite.addTests(loader.loadTestsFromTestCase(TestMemoryItem))
    suite.addTests(loader.loadTestsFromTestCase(TestMemoryFragment))
    suite.addTests(loader.loadTestsFromTestCase(TestMemoryAtom))
    suite.addTests(loader.loadTestsFromTestCase(TestTempMemory))
    suite.addTests(loader.loadTestsFromTestCase(TestPermanentMemory))
    suite.addTests(loader.loadTestsFromTestCase(TestUserProfile))
    suite.addTests(loader.loadTestsFromTestCase(TestMemoryTrend))
    suite.addTests(loader.loadTestsFromTestCase(TestCluster))
    suite.addTests(loader.loadTestsFromTestCase(TestDatabaseStorage))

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
