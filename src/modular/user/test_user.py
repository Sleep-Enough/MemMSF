"""
用户模块测试
"""

import os
import sys
import time
import shutil
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config import Config
from src.modular.user import UserService
from src.modular.database import DatabaseAPI, reset_service


class TestUserService(unittest.TestCase):
    """用户服务测试类"""

    @classmethod
    def setUpClass(cls):
        cls.test_dir = tempfile.mkdtemp(prefix="user_test_")
        os.environ['USER_DATA_BASE_PATH'] = cls.test_dir
        os.environ['DEFAULT_USER_DATABASE_NAME'] = 'test_memory'
        Config.reset()
        UserService._user_data_path = None
        reset_service()

    @classmethod
    def tearDownClass(cls):
        Config.reset()
        UserService._user_data_path = None
        UserService.reset()
        reset_service()
        if os.path.exists(cls.test_dir):
            shutil.rmtree(cls.test_dir)
        for key in ['USER_DATA_BASE_PATH', 'DEFAULT_USER_DATABASE_NAME']:
            if key in os.environ:
                del os.environ[key]

    def setUp(self):
        Config.reset()
        UserService._user_data_path = None
        UserService.reset()
        reset_service()

    def tearDown(self):
        Config.reset()
        UserService._user_data_path = None
        UserService.reset()
        reset_service()

    def _unique_name(self, prefix="user"):
        import uuid
        return f"{prefix}_{uuid.uuid4().hex[:8]}"

    def test_set_user_context(self):
        """测试设置用户上下文"""
        print("\n=== 测试设置用户上下文 ===")

        username = self._unique_name("ctx")
        user_id = UserService.set_user_context(username)

        self.assertIsNotNone(user_id)
        self.assertEqual(UserService.get_current_username(), username)
        self.assertEqual(UserService.get_current_user_id(), user_id)
        print(f"  ✓ 设置上下文: {username}, id: {user_id}")

    def test_auto_user_isolation(self):
        """测试自动用户隔离"""
        print("\n=== 测试自动用户隔离 ===")

        username1 = self._unique_name("iso1")
        username2 = self._unique_name("iso2")

        UserService.set_user_context(username1)
        db1 = DatabaseAPI()

        UserService.set_user_context(username2)
        db2 = DatabaseAPI()

        mem1_id = db1.insert_memory(
            original_text="用户1的特殊记忆XYZ",
            key_content="用户1特殊关键词XYZ",
            category="记忆片段",
            speaker=username1,
            timestamp=time.time(),
            speaker_id="sp001"
        )

        mem2_id = db2.insert_memory(
            original_text="用户2的特殊记忆ABC",
            key_content="用户2特殊关键词ABC",
            category="记忆片段",
            speaker=username2,
            timestamp=time.time(),
            speaker_id="sp002"
        )

        results1 = db1.search_memory("XYZ")
        results2 = db2.search_memory("XYZ")

        print(f"  ✓ {username1} 搜索'XYZ'找到 {len(results1)} 条结果")
        print(f"  ✓ {username2} 搜索'XYZ'找到 {len(results2)} 条结果")

        self.assertEqual(len(results1), 1, f"{username1} 应该能找到自己的记忆")
        self.assertEqual(results1[0]['speaker'], username1, f"结果应该是{username1}的")

        self.assertEqual(len(results2), 1, f"{username2} 搜索任何内容都会返回自己的数据（得分高低）")
        self.assertEqual(results2[0]['speaker'], username2, f"结果应该是{username2}的，不是{username1}的")

        results3 = db1.search_memory("ABC")
        results4 = db2.search_memory("ABC")

        self.assertEqual(len(results3), 1, f"{username1} 搜索任何内容都会返回自己的数据")
        self.assertEqual(results3[0]['speaker'], username1, f"结果应该是{username1}的")

        self.assertEqual(len(results4), 1, f"{username2} 应该能找到自己的记忆")
        self.assertEqual(results4[0]['speaker'], username2, f"结果应该是{username2}的")

        print("  ✓ 用户隔离验证通过！")

    def test_list_users(self):
        """测试列出用户"""
        print("\n=== 测试列出用户 ===")

        user1 = self._unique_name("list1")
        user2 = self._unique_name("list2")

        UserService.set_user_context(user1)
        DatabaseAPI()

        UserService.set_user_context(user2)
        DatabaseAPI()

        users = UserService.list_users()
        usernames = [u['username'] for u in users]
        self.assertIn(user1, usernames)
        self.assertIn(user2, usernames)
        print(f"  ✓ 列出用户: {[u for u in usernames if u.startswith('list')]}")

    def test_delete_user(self):
        """测试删除用户"""
        print("\n=== 测试删除用户 ===")

        username = self._unique_name("del")
        UserService.set_user_context(username)
        DatabaseAPI()

        user_path = Path(self.test_dir) / username
        self.assertTrue(user_path.exists())

        result = UserService.delete_user(username)
        self.assertTrue(result)
        self.assertFalse(user_path.exists())
        print(f"  ✓ 删除用户: {username}")

    def test_get_user_info(self):
        """测试获取用户信息"""
        print("\n=== 测试获取用户信息 ===")

        username = self._unique_name("info")
        UserService.set_user_context(username)
        DatabaseAPI()

        info = UserService.get_user_info(username)
        self.assertIsNotNone(info)
        self.assertEqual(info['username'], username)
        self.assertGreater(info['created_at'], 0)
        print(f"  ✓ 用户信息: {info}")


def run_tests():
    print("=" * 60)
    print("用户模块测试")
    print("=" * 60)

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromTestCase(TestUserService))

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
