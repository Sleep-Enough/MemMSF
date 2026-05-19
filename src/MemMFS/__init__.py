"""
MemMFS模块

Multi-Level Scene Focusing Memory System for Large Models

封装整个记忆系统，形成MemMFS的openai接口，支持openai的非流式输出
"""

from .memmsf import MemMFSService

__all__ = ['MemMFSService']