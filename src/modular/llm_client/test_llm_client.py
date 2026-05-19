"""
LLM客户端服务测试
"""

import os
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config import Config
from src.modular.llm_client import (
    LLMClientService,
    CallLog,
    ModuleStats,
    get_llm_service,
    reset_llm_service
)


class TestLLMClientService(unittest.TestCase):
    """LLM客户端服务测试类"""

    def setUp(self):
        """测试前置设置"""
        Config.reset()
        reset_llm_service()
        os.environ['LLM_API_KEY'] = 'test_api_key'
        os.environ['LLM_BASE_URL'] = 'https://api.test.com/v1'
        os.environ['LLM_MODEL_NAME'] = 'test_model'

    def tearDown(self):
        """测试后置清理"""
        reset_llm_service()
        Config.reset()
        for key in ['LLM_API_KEY', 'LLM_BASE_URL', 'LLM_MODEL_NAME']:
            if key in os.environ:
                del os.environ[key]

    def test_service_singleton(self):
        """测试服务单例"""
        print("\n=== 测试服务单例 ===")

        service1 = get_llm_service()
        service2 = get_llm_service()

        self.assertIs(service1, service2)
        print("  ✓ 服务单例正确")

    def test_config_from_env(self):
        """测试从环境变量获取配置"""
        print("\n=== 测试环境变量配置 ===")

        service = get_llm_service()

        self.assertEqual(service.api_key, 'test_api_key')
        self.assertEqual(service.base_url, 'https://api.test.com/v1')
        self.assertEqual(service.model_name, 'test_model')
        print(f"  ✓ API_KEY: {service.api_key}")
        print(f"  ✓ BASE_URL: {service.base_url}")
        print(f"  ✓ MODEL_NAME: {service.model_name}")

    def test_record_call(self):
        """测试调用记录"""
        print("\n=== 测试调用记录 ===")

        service = get_llm_service()

        service._record_call(
            module_tag="test_module",
            input_tokens=100,
            output_tokens=200,
            first_token_time=0.5,
            tokens_per_second=50.0,
            total_time=4.0
        )

        stats = service.get_module_stats("test_module")
        self.assertIsNotNone(stats)
        self.assertEqual(stats['call_count'], 1)
        self.assertEqual(stats['total_input_tokens'], 100)
        self.assertEqual(stats['total_output_tokens'], 200)
        print(f"  ✓ 调用记录正确: {stats}")

    def test_multiple_calls_stats(self):
        """测试多次调用统计"""
        print("\n=== 测试多次调用统计 ===")

        service = get_llm_service()

        for i in range(3):
            service._record_call(
                module_tag="counter_module",
                input_tokens=100 + i * 10,
                output_tokens=200 + i * 20,
                first_token_time=0.5 + i * 0.1,
                tokens_per_second=50.0 + i * 5,
                total_time=4.0 + i * 0.5
            )

        stats = service.get_module_stats("counter_module")
        self.assertEqual(stats['call_count'], 3)
        self.assertEqual(stats['total_input_tokens'], 330)
        self.assertEqual(stats['total_output_tokens'], 660)
        print(f"  ✓ 多次调用统计正确: call_count={stats['call_count']}")

    def test_all_stats(self):
        """测试所有模块统计"""
        print("\n=== 测试所有模块统计 ===")

        service = get_llm_service()

        service._record_call(
            module_tag="module_a",
            input_tokens=100,
            output_tokens=200,
            first_token_time=0.5,
            tokens_per_second=50.0,
            total_time=4.0
        )

        service._record_call(
            module_tag="module_b",
            input_tokens=150,
            output_tokens=250,
            first_token_time=0.6,
            tokens_per_second=60.0,
            total_time=5.0
        )

        all_stats = service.get_all_stats()

        self.assertIn('module_a', all_stats['modules'])
        self.assertIn('module_b', all_stats['modules'])
        self.assertEqual(all_stats['total']['total_call_count'], 2)
        self.assertEqual(all_stats['total']['total_input_tokens'], 250)
        print(f"  ✓ 所有模块统计: {all_stats['total']}")

    def test_reset_stats(self):
        """测试重置统计"""
        print("\n=== 测试重置统计 ===")

        service = get_llm_service()

        service._record_call(
            module_tag="reset_module",
            input_tokens=100,
            output_tokens=200,
            first_token_time=0.5,
            tokens_per_second=50.0,
            total_time=4.0
        )

        service.reset_stats("reset_module")
        self.assertIsNone(service.get_module_stats("reset_module"))
        print("  ✓ 指定模块统计已重置")

        service.reset_stats()
        self.assertEqual(len(service.get_all_stats()['modules']), 0)
        print("  ✓ 所有统计已重置")

    def test_module_tag_isolation(self):
        """测试不同模块标签的统计隔离"""
        print("\n=== 测试模块标签隔离 ===")

        service = get_llm_service()

        service._record_call(
            module_tag="user_module",
            input_tokens=100,
            output_tokens=200,
            first_token_time=0.5,
            tokens_per_second=50.0,
            total_time=4.0
        )

        service._record_call(
            module_tag="db_module",
            input_tokens=50,
            output_tokens=100,
            first_token_time=0.3,
            tokens_per_second=30.0,
            total_time=2.0
        )

        user_stats = service.get_module_stats("user_module")
        db_stats = service.get_module_stats("db_module")

        self.assertEqual(user_stats['call_count'], 1)
        self.assertEqual(db_stats['call_count'], 1)
        self.assertNotEqual(user_stats['total_input_tokens'], db_stats['total_input_tokens'])
        print(f"  ✓ user_module: {user_stats['call_count']} calls")
        print(f"  ✓ db_module: {db_stats['call_count']} calls")


class TestLLMClientMocked(unittest.TestCase):
    """LLM客户端Mock测试"""

    def setUp(self):
        Config.reset()
        reset_llm_service()
        os.environ['LLM_API_KEY'] = 'test_key'
        os.environ['LLM_BASE_URL'] = 'https://api.test.com/v1'
        os.environ['LLM_MODEL_NAME'] = 'test_model'

    def tearDown(self):
        Config.reset()
        reset_llm_service()
        for key in ['LLM_API_KEY', 'LLM_BASE_URL', 'LLM_MODEL_NAME']:
            if key in os.environ:
                del os.environ[key]

    def test_stream_chat_mock(self):
        """测试流式对话（Mock）"""
        print("\n=== 测试流式对话（Mock）===")

        service = get_llm_service()

        mock_chunk = MagicMock()
        mock_chunk.choices = [MagicMock()]
        mock_chunk.choices[0].delta.content = "Hello"

        mock_response = MagicMock()
        mock_response.__iter__ = lambda self: iter([mock_chunk])

        with patch.object(service, '_get_client') as mock_get_client:
            mock_client = MagicMock()
            mock_client.chat.completions.create.return_value = mock_response
            mock_get_client.return_value = mock_client

            messages = [{"role": "user", "content": "Hi"}]
            chunks = list(service.stream_chat(messages, module_tag="test_chat"))

            self.assertEqual(len(chunks), 1)
            self.assertEqual(chunks[0], "Hello")
            print("  ✓ 流式对话正常工作")

        stats = service.get_module_stats("test_chat")
        self.assertIsNotNone(stats)
        self.assertEqual(stats['call_count'], 1)
        print(f"  ✓ 调用统计已记录: {stats['call_count']} calls")


class TestLLMClientReal(unittest.TestCase):
    """LLM客户端真实API测试"""

    def setUp(self):
        reset_llm_service()

    def tearDown(self):
        reset_llm_service()

    def test_real_stream_chat(self):
        """测试真实流式对话"""
        print("\n=== 测试真实流式对话 ===")

        service = get_llm_service()

        messages = [{"role": "user", "content": "你好"}]
        full_response = ""

        try:
            for chunk in service.stream_chat(messages, module_tag="real_test"):
                full_response += chunk
                print(chunk, end="")

            print(f"\n  ✓ 收到完整响应")

            stats = service.get_module_stats("real_test")
            self.assertIsNotNone(stats)
            self.assertEqual(stats['call_count'], 1)
            self.assertGreater(stats['avg_call_time'], 0)
            print(f"  ✓ 调用统计: call_count={stats['call_count']}, avg_time={stats['avg_call_time']:.2f}s")

        except Exception as e:
            print(f"  ✗ 真实调用失败: {e}")
            self.skipTest(f"LLM API不可用: {e}")

    def test_multi_tag_real_calls(self):
        """测试多标签真实调用场景"""
        print("\n=== 测试多标签真实调用场景 ===")

        service = get_llm_service()

        messages = [{"role": "user", "content": "你好"}]

        print("  [user_module] 第1次调用...")
        for chunk in service.stream_chat(messages, module_tag="user_module"):
            print(chunk, end="")

        print("\n  [user_module] 第2次调用...")
        for chunk in service.stream_chat(messages, module_tag="user_module"):
            print(chunk, end="")

        print("\n  [db_module] 第1次调用...")
        for chunk in service.stream_chat(messages, module_tag="db_module"):
            print(chunk, end="")

        print("\n  [search_module] 第1次调用...")
        for chunk in service.stream_chat(messages, module_tag="search_module"):
            print(chunk, end="")

        print("\n  [search_module] 第2次调用...")
        for chunk in service.stream_chat(messages, module_tag="search_module"):
            print(chunk, end="")

        report = service.parse_call_logs()

        print(f"\n  === 调用解析报告 ===")
        print(f"  总调用次数: {report['summary']['total_calls']}")
        print(f"  总输入token: {report['summary']['total_input_tokens']}")
        print(f"  总输出token: {report['summary']['total_output_tokens']}")
        print(f"  平均输入token: {report['summary']['avg_input_tokens']:.2f}")
        print(f"  平均输出token: {report['summary']['avg_output_tokens']:.2f}")
        print(f"  平均首token时间: {report['summary']['avg_first_token_time']:.3f}s")
        print(f"  平均token速度: {report['summary']['avg_token_speed']:.2f} tokens/s")
        print(f"  平均调用时间: {report['summary']['avg_call_time']:.3f}s")
        print(f"  总调用时间: {report['summary']['total_call_time']:.3f}s")

        print(f"\n  === 各模块统计 ===")
        for tag, stats in report['modules'].items():
            print(f"\n  [{tag}]")
            print(f"    调用次数: {stats['call_count']}")
            print(f"    总输入token: {stats['total_input_tokens']}")
            print(f"    总输出token: {stats['total_output_tokens']}")
            print(f"    平均输入token: {stats['avg_input_tokens']:.2f}")
            print(f"    平均输出token: {stats['avg_output_tokens']:.2f}")
            print(f"    平均首token时间: {stats['avg_first_token_time']:.3f}s")
            print(f"    平均token速度: {stats['avg_token_speed']:.2f} tokens/s")
            print(f"    平均调用时间: {stats['avg_call_time']:.3f}s")
            print(f"    总调用时间: {stats['total_call_time']:.3f}s")
            print(f"    详细调用记录:")
            for i, call in enumerate(stats['calls'], 1):
                print(f"      第{i}次: 输入={call['input_tokens']}, 输出={call['output_tokens']}, "
                      f"首token={call['first_token_time']:.3f}s, 速度={call['tokens_per_second']:.2f} tokens/s, "
                      f"总时间={call['total_time']:.3f}s")

        self.assertEqual(report['summary']['total_calls'], 5)
        self.assertEqual(report['modules']['user_module']['call_count'], 2)
        self.assertEqual(report['modules']['db_module']['call_count'], 1)
        self.assertEqual(report['modules']['search_module']['call_count'], 2)
        print("\n  ✓ 多标签真实调用测试通过")


def run_tests():
    print("=" * 60)
    print("LLM客户端服务测试")
    print("=" * 60)

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromTestCase(TestLLMClientService))
    suite.addTests(loader.loadTestsFromTestCase(TestLLMClientMocked))
    suite.addTests(loader.loadTestsFromTestCase(TestLLMClientReal))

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
