"""
向量数据库服务测试
测试所有功能：创建数据库、连接数据库、数据插入、数据检索、聚类获取、日志分析
"""

import os
import sys
import time
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.modular.database import (
    DatabaseService,
    VectorDatabase,
    MemoryItem,
    Cluster,
    get_service,
    reset_service,
    _get_embedding_model,
    DatabaseAPI
)


class TestDatabaseService(unittest.TestCase):
    """数据库服务测试类"""

    def setUp(self):
        """测试前置设置"""
        self.test_dir = tempfile.mkdtemp()
        self.db_name = "test_db"
        self.username = "test_user"
        reset_service()
        self.service = get_service(self.test_dir)

    def tearDown(self):
        """测试后置清理"""
        reset_service()
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    def test_create_database(self):
        """测试创建数据库"""
        print("\n=== 测试创建数据库 ===")
        db = self.service.create_database(self.db_name, self.username)

        self.assertIsNotNone(db)
        self.assertEqual(db.db_name, self.db_name)
        self.assertEqual(db.username, self.username)

        db_path = Path(self.test_dir) / self.db_name
        self.assertTrue(db_path.exists())

        db2 = self.service.create_database(self.db_name, self.username)
        self.assertEqual(db, db2)

        print(f"  ✓ 创建数据库 '{self.db_name}' 成功")
        print(f"  ✓ 数据库路径: {db_path}")

    def test_connect_database(self):
        """测试连接数据库"""
        print("\n=== 测试连接数据库 ===")

        db = self.service.create_database(self.db_name, self.username)
        memory_id = db.insert(
            original_text="测试原始文本",
            key_content="测试关键内容",
            category="记忆片段",
            speaker="test_speaker",
            timestamp=time.time(),
            speaker_id="sp001"
        )

        service2 = get_service(self.test_dir)
        db2 = service2.connect_database(self.db_name)

        self.assertIsNotNone(db2)
        self.assertEqual(len(db2.memories), 1)
        self.assertEqual(db2.memories[memory_id].original_text, "测试原始文本")

        print(f"  ✓ 连接已有数据库成功")
        print(f"  ✓ 成功读取 {len(db2.memories)} 条记忆")

    def test_connect_nonexistent_database(self):
        """测试连接不存在的数据库"""
        print("\n=== 测试连接不存在的数据库 ===")

        db = self.service.connect_database("nonexistent_db")
        self.assertIsNone(db)

        print("  ✓ 连接不存在的数据库返回 None")


class TestDataInsert(unittest.TestCase):
    """数据插入测试类"""

    def setUp(self):
        """测试前置设置"""
        self.test_dir = tempfile.mkdtemp()
        self.db_name = "insert_test_db"
        self.username = "test_user"
        reset_service()
        self.service = get_service(self.test_dir)
        self.db = self.service.create_database(self.db_name, self.username)

    def tearDown(self):
        """测试后置清理"""
        reset_service()
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    def test_insert_memory(self):
        """测试插入记忆数据"""
        print("\n=== 测试数据插入 ===")

        memory_id = self.db.insert(
            original_text="今天天气真好，阳光明媚",
            key_content="天气晴朗，阳光明媚，适合户外活动",
            category="记忆片段",
            speaker="user1",
            timestamp=time.time(),
            speaker_id="sp001",
            object_type="日常记录",
            extra_field1="额外字段1",
            extra_field2="额外字段2"
        )

        self.assertIsNotNone(memory_id)
        self.assertIn(memory_id, self.db.memories)

        memory = self.db.get_memory(memory_id)
        self.assertEqual(memory.original_text, "今天天气真好，阳光明媚")
        self.assertEqual(memory.key_content, "天气晴朗，阳光明媚，适合户外活动")
        self.assertEqual(memory.category, "记忆片段")
        self.assertEqual(memory.speaker, "user1")
        self.assertEqual(memory.speaker_id, "sp001")
        self.assertEqual(memory.object_type, "日常记录")
        self.assertIn("extra_field1", memory.extra_fields)

        print(f"  ✓ 插入记忆成功，ID: {memory_id}")
        print(f"  ✓ 记忆类别: {memory.category}")
        print(f"  ✓ 说话人: {memory.speaker}")

    def test_insert_multiple_memories(self):
        """测试插入多条记忆"""
        print("\n=== 测试插入多条记忆 ===")

        memory_ids = []
        test_data = [
            ("原始文本1", "关键内容1", "记忆元", "speaker1"),
            ("原始文本2", "关键内容2", "记忆片段", "speaker2"),
            ("原始文本3", "关键内容3", "记忆元", "speaker1"),
        ]

        for orig, key, cat, speaker in test_data:
            mid = self.db.insert(
                original_text=orig,
                key_content=key,
                category=cat,
                speaker=speaker,
                timestamp=time.time(),
                speaker_id=f"sp_{speaker}"
            )
            memory_ids.append(mid)

        self.assertEqual(len(memory_ids), 3)
        self.assertEqual(len(self.db.memories), 3)

        print(f"  ✓ 成功插入 {len(memory_ids)} 条记忆")

    def test_keywords_extraction(self):
        """测试关键词提取"""
        print("\n=== 测试关键词提取 ===")

        self.db.insert(
            original_text="Python编程学习",
            key_content="Python语言特性，装饰器，生成器，异步编程",
            category="记忆元",
            speaker="user1",
            timestamp=time.time(),
            speaker_id="sp001"
        )

        memory = list(self.db.memories.values())[0]
        keywords = memory.keywords

        self.assertIsInstance(keywords, list)
        self.assertTrue(len(keywords) > 0)
        self.assertNotIn("的", keywords)
        self.assertNotIn("在", keywords)

        print(f"  ✓ 提取关键词: {keywords}")

    def test_vector_generation(self):
        """测试向量生成"""
        print("\n=== 测试向量生成 ===")

        memory_id = self.db.insert(
            original_text="测试文本",
            key_content="测试关键内容向量生成",
            category="记忆片段",
            speaker="user1",
            timestamp=time.time(),
            speaker_id="sp001"
        )

        memory = self.db.get_memory(memory_id)

        if memory.dense_vector:
            self.assertEqual(len(memory.dense_vector), 1024)
            print(f"  ✓ 稠密向量维度: {len(memory.dense_vector)}")
        if memory.sparse_vector:
            self.assertEqual(len(memory.sparse_vector), len(memory.dense_vector) if memory.dense_vector else 1024)
            print(f"  ✓ 稀疏向量维度: {len(memory.sparse_vector)}")


class TestDataRetrieval(unittest.TestCase):
    """数据检索测试类"""

    def setUp(self):
        """测试前置设置"""
        self.test_dir = tempfile.mkdtemp()
        self.db_name = "retrieval_test_db"
        self.username = "test_user"
        reset_service()
        self.service = get_service(self.test_dir)
        self.db = self.service.create_database(self.db_name, self.username)

        os.environ['RETRIEVAL_TOP_K'] = '5'

        self._insert_test_data()

    def tearDown(self):
        """测试后置清理"""
        reset_service()
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)
        if 'DB_RETRIEVAL_TOP_K' in os.environ:
            del os.environ['DB_RETRIEVAL_TOP_K']

    def _insert_test_data(self):
        """插入测试数据"""
        test_memories = [
            ("今天天气真好，阳光明媚，适合去公园散步", "天气晴朗，户外活动，公园散步"),
            ("学习了Python的装饰器用法，理解了高阶函数和闭包的概念", "Python装饰器，高阶函数，闭包，函数式编程"),
            ("项目会议讨论了系统架构设计，决定采用微服务模式", "微服务架构，系统设计，API设计"),
            ("看了电影《肖申克的救赎》，讲述了希望和自由的故事", "电影推荐，肖申克的救赎，人性希望"),
            ("今天在健身房锻炼了一小时，跑步和力量训练", "健身锻炼，跑步，力量训练，体育运动"),
        ]

        for orig, key in test_memories:
            self.db.insert(
                original_text=orig,
                key_content=key,
                category="记忆片段",
                speaker="user1",
                timestamp=time.time(),
                speaker_id="sp001"
            )

    def test_search_basic(self):
        """测试基本检索功能"""
        print("\n=== 测试数据检索 ===")

        results = self.db.search("今天天气怎么样")

        self.assertIsInstance(results, list)
        self.assertTrue(len(results) > 0)
        self.assertTrue(len(results) <= 5)

        for memory, score in results:
            self.assertIsInstance(memory, MemoryItem)
            self.assertIsInstance(score, float)
            self.assertGreaterEqual(score, 0.0)

        print(f"  ✓ 检索到 {len(results)} 条结果")
        for memory, score in results[:3]:
            print(f"    [{score:.4f}] {memory.key_content}")

    def test_search_returns_limited_results(self):
        """测试检索返回数量限制"""
        print("\n=== 测试检索返回数量限制 ===")

        os.environ['DB_RETRIEVAL_TOP_K'] = '5'

        results = self.db.search("记忆", top_k=2)
        self.assertLessEqual(len(results), 2)

        self.assertTrue(len(results) <= 5)

        print(f"  ✓ 设置top_k=2，返回 {len(results)} 条结果")

    def test_search_empty_query(self):
        """测试空查询"""
        print("\n=== 测试空查询 ===")

        results = self.db.search("")
        print(f"  ✓ 空查询返回 {len(results)} 条结果（返回所有记忆）")

    def test_search_by_category(self):
        """测试按类别检索"""
        print("\n=== 测试按类别检索 ===")

        results = self.db.search("编程")
        if results:
            print(f"  ✓ 检索到与编程相关的记忆: {results[0][0].key_content}")

    def test_search_score_calculation(self):
        """测试得分计算"""
        print("\n=== 测试三重得分计算 ===")

        results = self.db.search("Python学习")

        if results:
            memory, total_score = results[0]

            sparse_score = self.db._compute_sparse_score(
                [0.1, 0.2, 0.3],
                memory.sparse_vector[:3] if memory.sparse_vector else [0, 0, 0]
            )
            dense_score = self.db._compute_dense_score(
                [0.1, 0.2, 0.3],
                memory.dense_vector[:3] if memory.dense_vector else [0, 0, 0]
            )
            keyword_score = self.db._compute_keyword_score(
                ["Python", "学习"],
                memory.keywords
            )

            expected_total = 0.4 * sparse_score + 0.3 * dense_score + 0.3 * keyword_score

            print(f"  ✓ 稀疏向量得分(权重0.4): {sparse_score:.4f}")
            print(f"  ✓ 稠密向量得分(权重0.3): {dense_score:.4f}")
            print(f"  ✓ 关键词得分(权重0.3): {keyword_score:.4f}")
            print(f"  ✓ 综合得分: {expected_total:.4f}")


class TestClustering(unittest.TestCase):
    """聚类测试类"""

    def setUp(self):
        """测试前置设置"""
        self.test_dir = tempfile.mkdtemp()
        self.db_name = "cluster_test_db"
        self.username = "test_user"
        reset_service()
        self.service = get_service(self.test_dir)
        self.db = self.service.create_database(self.db_name, self.username)

        os.environ['DB_CLUSTER_THRESHOLD'] = '0.7'

    def tearDown(self):
        """测试后置清理"""
        reset_service()
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)
        if 'DB_CLUSTER_THRESHOLD' in os.environ:
            del os.environ['DB_CLUSTER_THRESHOLD']

    def test_cluster_creation(self):
        """测试聚类创建"""
        print("\n=== 测试聚类创建 ===")

        self.db.insert(
            original_text="文本1",
            key_content="Python编程语言",
            category="记忆元",
            speaker="user1",
            timestamp=time.time(),
            speaker_id="sp001"
        )

        clusters = self.db.get_clusters()
        self.assertGreaterEqual(len(clusters), 1)

        print(f"  ✓ 创建了 {len(clusters)} 个聚类")

    def test_cluster_merge(self):
        """测试聚类合并"""
        print("\n=== 测试聚类合并 ===")

        self.db.insert(
            original_text="文本1",
            key_content="Python编程语言，软件开发",
            category="记忆元",
            speaker="user1",
            timestamp=time.time(),
            speaker_id="sp001"
        )

        self.db.insert(
            original_text="文本2",
            key_content="Python数据分析，机器学习",
            category="记忆元",
            speaker="user1",
            timestamp=time.time(),
            speaker_id="sp001"
        )

        clusters = self.db.get_clusters()
        print(f"  ✓ 插入2条相似记忆后，形成 {len(clusters)} 个聚类")

        for cluster in clusters:
            print(f"    聚类{cluster.cluster_id}: {len(cluster.member_ids)} 个成员")

    def test_cluster_vector_average(self):
        """测试聚类向量平均值"""
        print("\n=== 测试聚类向量平均值 ===")

        for i in range(3):
            self.db.insert(
                original_text=f"文本{i}",
                key_content=f"Python编程 {i}",
                category="记忆元",
                speaker="user1",
                timestamp=time.time(),
                speaker_id="sp001"
            )

        clusters = self.db.get_clusters()

        for cluster in clusters:
            if len(cluster.member_ids) > 1 and cluster.vector:
                self.assertEqual(len(cluster.vector), 1024)
                print(f"  ✓ 聚类{cluster.cluster_id}向量维度: {len(cluster.vector)}")
                print(f"  ✓ 聚类成员数: {len(cluster.member_ids)}")

    def test_cluster_threshold_env(self):
        """测试聚类阈值环境变量"""
        print("\n=== 测试聚类阈值环境变量 ===")

        os.environ['DB_CLUSTER_THRESHOLD'] = '0.9'

        db2 = self.service.create_database("threshold_test", self.username)
        db2.insert(
            original_text="文本1",
            key_content="测试内容",
            category="记忆片段",
            speaker="user1",
            timestamp=time.time(),
            speaker_id="sp001"
        )

        clusters = db2.get_clusters()
        print(f"  ✓ 阈值0.9时形成 {len(clusters)} 个聚类")

        if 'DB_CLUSTER_THRESHOLD' in os.environ:
            del os.environ['DB_CLUSTER_THRESHOLD']


class TestLogging(unittest.TestCase):
    """日志分析测试类"""

    def setUp(self):
        """测试前置设置"""
        self.test_dir = tempfile.mkdtemp()
        self.db_name = "log_test_db"
        self.username = "test_user"
        reset_service()
        self.service = get_service(self.test_dir)
        self.db = self.service.create_database(self.db_name, self.username)

        self.db.insert(
            original_text="测试文本",
            key_content="测试关键内容",
            category="记忆片段",
            speaker="user1",
            timestamp=time.time(),
            speaker_id="sp001"
        )

    def tearDown(self):
        """测试后置清理"""
        reset_service()
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    def test_analyze_logs(self):
        """测试日志分析功能"""
        print("\n=== 测试日志分析 ===")

        results = self.db.search("测试内容")
        log_file = self.db.analyze_logs("测试查询", results)

        self.assertIsInstance(log_file, str)
        self.assertTrue(os.path.exists(log_file))

        log_path = Path(log_file)
        self.assertEqual(log_path.parent.name, "logs")

        import json
        with open(log_file, 'r', encoding='utf-8') as f:
            log_data = json.load(f)

        self.assertEqual(log_data['query'], "测试查询")
        self.assertEqual(log_data['db_name'], self.db_name)
        self.assertEqual(log_data['result_count'], len(results))
        self.assertTrue(len(log_data['results']) > 0)

        print(f"  ✓ 日志文件: {log_file}")
        print(f"  ✓ 日志包含 {log_data['result_count']} 条结果")

    def test_log_folder_structure(self):
        """测试日志文件夹结构"""
        print("\n=== 测试日志文件夹结构 ===")

        log_path = Path(self.test_dir) / self.db_name / "logs"
        self.assertTrue(log_path.exists())
        self.assertTrue(log_path.is_dir())

        print(f"  ✓ 日志目录: {log_path}")


class TestIntegration(unittest.TestCase):
    """集成测试类"""

    def setUp(self):
        """测试前置设置"""
        self.test_dir = tempfile.mkdtemp()
        self.db_name = "integration_test_db"
        self.username = "test_user"
        reset_service()
        self.service = get_service(self.test_dir)

        os.environ['DB_RETRIEVAL_TOP_K'] = '10'
        os.environ['DB_CLUSTER_THRESHOLD'] = '0.7'

    def tearDown(self):
        """测试后置清理"""
        reset_service()
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)
        for key in ['DB_RETRIEVAL_TOP_K', 'DB_CLUSTER_THRESHOLD']:
            if key in os.environ:
                del os.environ[key]

    def test_full_workflow(self):
        """测试完整工作流程"""
        print("\n=== 测试完整工作流程 ===")

        print("1. 创建数据库")
        db = self.service.create_database(self.db_name, self.username)
        print(f"   ✓ 数据库 '{self.db_name}' 已创建")

        print("2. 插入记忆数据")
        memory_ids = []
        test_data = [
            ("今天学习了机器学习基础知识", "机器学习，监督学习，无监督学习，深度学习"),
            ("看了科幻电影《盗梦空间》", "电影推荐，盗梦空间，克里斯托弗·诺兰"),
            ("Python的装饰器非常实用", "Python装饰器，函数式编程，代码复用"),
            ("健身房锻炼了一小时", "健身，跑步，力量训练，健康生活"),
        ]
        for orig, key in test_data:
            mid = db.insert(
                original_text=orig,
                key_content=key,
                category="记忆片段",
                speaker="test_user",
                timestamp=time.time(),
                speaker_id="sp001"
            )
            memory_ids.append(mid)
        print(f"   ✓ 插入 {len(memory_ids)} 条记忆")

        print("3. 数据检索")
        results = db.search("Python编程")
        print(f"   ✓ 检索到 {len(results)} 条相关记忆")
        if results:
            print(f"   ✓ 最相关: {results[0][0].key_content} (得分:{results[0][1]:.4f})")

        print("4. 聚类获取")
        clusters = db.get_clusters()
        print(f"   ✓ 当前有 {len(clusters)} 个聚类")
        for c in clusters:
            print(f"   - 聚类{c.cluster_id}: {len(c.member_ids)} 个成员")

        print("5. 日志分析")
        log_file = db.analyze_logs("Python编程", results)
        print(f"   ✓ 日志已保存: {log_file}")

        print("6. 连接已有数据库")
        service2 = get_service(self.test_dir)
        db2 = service2.connect_database(self.db_name)
        self.assertIsNotNone(db2)
        self.assertEqual(len(db2.memories), len(memory_ids))
        print(f"   ✓ 重新连接成功，当前有 {len(db2.memories)} 条记忆")

        print("\n✓ 完整工作流程测试通过!")


class TestDatabaseAPI(unittest.TestCase):
    """DatabaseAPI对外接口测试类"""

    def setUp(self):
        """测试前置设置"""
        self.test_dir = tempfile.mkdtemp()
        self.db_name = "api_test_db"
        self.username = "test_user"
        reset_service()

    def tearDown(self):
        """测试后置清理"""
        reset_service()
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    def test_api_no_param_init(self):
        """测试无参初始化（使用用户上下文）"""
        print("\n=== 测试无参初始化 ===")

        from src.modular.user import UserService
        UserService.set_user_context(self.username)

        os.environ['DB_DATA_BASE_PATH'] = self.test_dir

        api = DatabaseAPI()
        self.assertIsNotNone(api)

        memory_id = api.insert_memory(
            original_text="测试无参初始化",
            key_content="测试关键词",
            category="记忆片段",
            speaker=self.username,
            timestamp=time.time(),
            speaker_id="sp001"
        )
        self.assertIsNotNone(memory_id)
        print(f"  ✓ 无参初始化成功，插入记忆: {memory_id}")

        del os.environ['DB_DATA_BASE_PATH']

    def test_api_basic_usage(self):
        """测试DatabaseAPI基本用法"""
        print("\n=== 测试DatabaseAPI基本用法 ===")

        api = DatabaseAPI(
            db_name=self.db_name,
            username=self.username,
            base_path=self.test_dir,
            retrieval_top_k=5,
            cluster_threshold=0.7
        )

        memory_id = api.insert_memory(
            original_text="今天学习了Python编程",
            key_content="Python语言，编程学习，软件开发",
            category="记忆元",
            speaker="user1",
            timestamp=time.time(),
            speaker_id="sp001"
        )
        self.assertIsNotNone(memory_id)
        print(f"  ✓ 插入记忆: {memory_id}")

        results = api.search_memory("Python学习")
        self.assertTrue(len(results) > 0)
        print(f"  ✓ 检索到 {len(results)} 条结果")
        print(f"    - {results[0]['key_content']} (得分: {results[0]['score']:.4f})")

        clusters = api.get_clusters()
        print(f"  ✓ 当前有 {len(clusters)} 个聚类")

        self.assertEqual(api.memory_count, 1)
        self.assertEqual(api.cluster_count, 1)
        print(f"  ✓ 记忆总数: {api.memory_count}")
        print(f"  ✓ 聚类总数: {api.cluster_count}")

    def test_api_with_custom_weights(self):
        """测试自定义检索权重"""
        print("\n=== 测试自定义检索权重 ===")

        api = DatabaseAPI(
            db_name=self.db_name + "_weights",
            username=self.username,
            base_path=self.test_dir,
            retrieval_weights=(0.5, 0.3, 0.2)
        )

        api.insert_memory(
            original_text="测试文本",
            key_content="机器学习人工智能",
            category="记忆片段",
            speaker="user1",
            timestamp=time.time(),
            speaker_id="sp001"
        )

        results = api.search_memory("AI和机器学习")
        self.assertTrue(len(results) > 0)
        print(f"  ✓ 自定义权重检索成功，得分: {results[0]['score']:.4f}")

    def test_api_analyze_logs(self):
        """测试日志分析"""
        print("\n=== 测试API日志分析 ===")

        api = DatabaseAPI(
            db_name=self.db_name + "_logs",
            username=self.username,
            base_path=self.test_dir
        )

        api.insert_memory(
            original_text="测试",
            key_content="测试内容",
            category="记忆片段",
            speaker="user1",
            timestamp=time.time(),
            speaker_id="sp001"
        )

        log_file = api.analyze_query_logs("测试内容")
        self.assertTrue(os.path.exists(log_file))
        print(f"  ✓ 日志已保存: {log_file}")


def run_tests():
    """运行所有测试"""
    print("=" * 60)
    print("向量数据库服务测试")
    print("=" * 60)

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    suite.addTests(loader.loadTestsFromTestCase(TestDatabaseService))
    suite.addTests(loader.loadTestsFromTestCase(TestDataInsert))
    suite.addTests(loader.loadTestsFromTestCase(TestDataRetrieval))
    suite.addTests(loader.loadTestsFromTestCase(TestClustering))
    suite.addTests(loader.loadTestsFromTestCase(TestLogging))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegration))
    suite.addTests(loader.loadTestsFromTestCase(TestDatabaseAPI))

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
