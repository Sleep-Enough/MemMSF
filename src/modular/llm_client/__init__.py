"""
大模型推理服务模块

提供流式推理和调用日志统计功能
"""

import os
import sys
import time
import json
import threading
import logging
from pathlib import Path
from typing import Optional, Iterator, Dict, Any, List
from dataclasses import dataclass, field
from datetime import datetime

logger = logging.getLogger(__name__)

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import get_config


@dataclass
class CallLog:
    """单次调用日志"""
    module_tag: str
    input_tokens: int
    output_tokens: int
    first_token_time: float
    tokens_per_second: float
    total_time: float
    timestamp: float = field(default_factory=time.time)


@dataclass
class ModuleStats:
    """模块统计信息"""
    module_tag: str
    call_count: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_first_token_time: float = 0.0
    total_token_speed_time: float = 0.0
    total_call_time: float = 0.0

    @property
    def avg_input_tokens(self) -> float:
        return self.total_input_tokens / self.call_count if self.call_count > 0 else 0.0

    @property
    def avg_output_tokens(self) -> float:
        return self.total_output_tokens / self.call_count if self.call_count > 0 else 0.0

    @property
    def avg_first_token_time(self) -> float:
        return self.total_first_token_time / self.call_count if self.call_count > 0 else 0.0

    @property
    def avg_token_speed(self) -> float:
        return self.total_token_speed_time / self.call_count if self.call_count > 0 else 0.0

    @property
    def avg_call_time(self) -> float:
        return self.total_call_time / self.call_count if self.call_count > 0 else 0.0


class LLMClientService:
    """大模型推理服务"""

    _instance: Optional['LLMClientService'] = None
    _lock = threading.Lock()

    def __init__(self):
        config = get_config()
        self.api_key = config.llm_api_key
        self.base_url = config.llm_base_url
        self.model_name = config.llm_model_name

        self._call_logs: List[CallLog] = []
        self._module_stats: Dict[str, ModuleStats] = {}
        self._client = None

    @classmethod
    def get_instance(cls) -> 'LLMClientService':
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def _get_client(self):
        if self._client is None:
            try:
                from openai import OpenAI
                self._client = OpenAI(
                    api_key=self.api_key,
                    base_url=self.base_url
                )
            except ImportError:
                raise ImportError("请安装 openai 库: pip install openai")
        return self._client

    def stream_chat(
        self,
        messages: List[Dict[str, str]],
        module_tag: str = "default"
    ) -> Iterator[str]:
        """流式对话

        Args:
            messages: 消息列表 [{"role": "user", "content": "..."}]
            module_tag: 模块调用标签

        Yields:
            str: 生成的文本片段
        """
        start_time = time.time()
        first_token_time = None
        total_input_tokens = 0
        total_output_tokens = 0
        first_token_received = False

        try:
            client = self._get_client()

            input_str = json.dumps(messages, ensure_ascii=False, indent=2)
            logger.debug(f"[LLM Input] module={module_tag} - {input_str[:500]}...")

            response = client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                stream=True,
                stream_options={"include_usage": True},
                extra_body={
                    "enable_thinking": False,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
            )

            full_content = ""
            for chunk in response:
                if hasattr(chunk, 'usage') and chunk.usage:
                    total_input_tokens = chunk.usage.prompt_tokens or 0
                    total_output_tokens = chunk.usage.completion_tokens or 0

                if chunk.choices and chunk.choices[0].delta.content:
                    content = chunk.choices[0].delta.content
                    full_content += content

                    if not first_token_received:
                        first_token_time = time.time() - start_time
                        first_token_received = True

                    yield content
    
            logger.debug(f"[LLM Output] module={module_tag}\n{full_content[:500]}")

            total_time = time.time() - start_time
            tokens_per_second = total_output_tokens / total_time if total_time > 0 else 0.0

            if total_output_tokens == 0:
                total_output_tokens = len(full_content) // 4
            
            logger.debug(f"[LLM Analysis] - all_time={total_time:.2f} - first_token_time={first_token_time:.2f}" \
                f"- tokens_per_second={tokens_per_second:.2f} - input_tokens={total_input_tokens} - output_tokens={total_output_tokens}")  


            self._record_call(
                module_tag=module_tag,
                input_tokens=total_input_tokens,
                output_tokens=total_output_tokens,
                first_token_time=first_token_time or total_time,
                tokens_per_second=tokens_per_second,
                total_time=total_time
            )

        except Exception as e:
            raise RuntimeError(f"LLM调用失败: {e}")

    def _record_call(
        self,
        module_tag: str,
        input_tokens: int,
        output_tokens: int,
        first_token_time: float,
        tokens_per_second: float,
        total_time: float
    ):
        log = CallLog(
            module_tag=module_tag,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            first_token_time=first_token_time,
            tokens_per_second=tokens_per_second,
            total_time=total_time
        )
        self._call_logs.append(log)

        if module_tag not in self._module_stats:
            self._module_stats[module_tag] = ModuleStats(module_tag=module_tag)

        stats = self._module_stats[module_tag]
        stats.call_count += 1
        stats.total_input_tokens += input_tokens
        stats.total_output_tokens += output_tokens
        stats.total_first_token_time += first_token_time
        stats.total_token_speed_time += tokens_per_second
        stats.total_call_time += total_time

    def get_module_stats(self, module_tag: str) -> Optional[Dict[str, Any]]:
        """获取指定模块的统计信息"""
        if module_tag not in self._module_stats:
            return None

        stats = self._module_stats[module_tag]
        return {
            "module_tag": stats.module_tag,
            "call_count": stats.call_count,
            "total_input_tokens": stats.total_input_tokens,
            "total_output_tokens": stats.total_output_tokens,
            "avg_input_tokens": stats.avg_input_tokens,
            "avg_output_tokens": stats.avg_output_tokens,
            "avg_first_token_time": stats.avg_first_token_time,
            "avg_token_speed": stats.avg_token_speed,
            "avg_call_time": stats.avg_call_time
        }

    def get_all_stats(self) -> Dict[str, Any]:
        """获取所有模块的统计信息"""
        module_stats = {}
        total_calls = 0
        total_input = 0
        total_output = 0
        total_first_token = 0.0
        total_token_speed = 0.0
        total_call_time = 0.0

        for tag, stats in self._module_stats.items():
            module_stats[tag] = self.get_module_stats(tag)
            total_calls += stats.call_count
            total_input += stats.total_input_tokens
            total_output += stats.total_output_tokens
            total_first_token += stats.total_first_token_time
            total_token_speed += stats.total_token_speed_time
            total_call_time += stats.total_call_time

        return {
            "modules": module_stats,
            "total": {
                "total_call_count": total_calls,
                "total_input_tokens": total_input,
                "total_output_tokens": total_output,
                "avg_input_tokens": total_input / total_calls if total_calls > 0 else 0.0,
                "avg_output_tokens": total_output / total_calls if total_calls > 0 else 0.0,
                "avg_first_token_time": total_first_token / total_calls if total_calls > 0 else 0.0,
                "avg_token_speed": total_token_speed / total_calls if total_calls > 0 else 0.0,
                "avg_call_time": total_call_time / total_calls if total_calls > 0 else 0.0
            }
        }

    def parse_call_logs(self) -> Dict[str, Any]:
        """解析所有调用日志，返回详细统计报告

        Returns:
            Dict: 包含所有模块调用次数、输入输出token、首token时间、token速度、调用总时间的详细报告
        """
        if not self._call_logs:
            return {
                "summary": "无调用记录",
                "total_calls": 0
            }

        total_calls = len(self._call_logs)
        total_input_tokens = sum(log.input_tokens for log in self._call_logs)
        total_output_tokens = sum(log.output_tokens for log in self._call_logs)
        total_first_token_time = sum(log.first_token_time for log in self._call_logs)
        total_token_speed_time = sum(log.tokens_per_second for log in self._call_logs)
        total_call_time = sum(log.total_time for log in self._call_logs)

        module_tags = set(log.module_tag for log in self._call_logs)
        module_report = {}

        for tag in module_tags:
            tag_logs = [log for log in self._call_logs if log.module_tag == tag]
            calls_detail = []
            for log in tag_logs:
                calls_detail.append({
                    "input_tokens": log.input_tokens,
                    "output_tokens": log.output_tokens,
                    "first_token_time": log.first_token_time,
                    "tokens_per_second": log.tokens_per_second,
                    "total_time": log.total_time,
                    "timestamp": log.timestamp
                })

            module_report[tag] = {
                "call_count": len(tag_logs),
                "total_input_tokens": sum(log.input_tokens for log in tag_logs),
                "total_output_tokens": sum(log.output_tokens for log in tag_logs),
                "avg_input_tokens": sum(log.input_tokens for log in tag_logs) / len(tag_logs),
                "avg_output_tokens": sum(log.output_tokens for log in tag_logs) / len(tag_logs),
                "avg_first_token_time": sum(log.first_token_time for log in tag_logs) / len(tag_logs),
                "avg_token_speed": sum(log.tokens_per_second for log in tag_logs) / len(tag_logs),
                "avg_call_time": sum(log.total_time for log in tag_logs) / len(tag_logs),
                "total_call_time": sum(log.total_time for log in tag_logs),
                "calls": calls_detail
            }

        return {
            "summary": {
                "total_calls": total_calls,
                "total_input_tokens": total_input_tokens,
                "total_output_tokens": total_output_tokens,
                "avg_input_tokens": total_input_tokens / total_calls,
                "avg_output_tokens": total_output_tokens / total_calls,
                "avg_first_token_time": total_first_token_time / total_calls,
                "avg_token_speed": total_token_speed_time / total_calls,
                "avg_call_time": total_call_time / total_calls,
                "total_call_time": total_call_time
            },
            "modules": module_report
        }

    def reset_stats(self, module_tag: str = None):
        """重置统计信息"""
        if module_tag:
            if module_tag in self._module_stats:
                del self._module_stats[module_tag]
            self._call_logs = [log for log in self._call_logs if log.module_tag != module_tag]
        else:
            self._module_stats.clear()
            self._call_logs.clear()


def get_llm_service() -> LLMClientService:
    return LLMClientService.get_instance()


def reset_llm_service():
    """重置LLM服务单例（用于测试）"""
    LLMClientService._instance = None
