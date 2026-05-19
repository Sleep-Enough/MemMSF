"""
Step 1: 记忆提取

对locomo数据集中的对话进行记忆提取，过程中按间隔进行深度更新

输入: data/locomo10_processed.json
输出: eval_results/step1_extraction/ (保存关键步骤的输入输出)
"""

import os
import sys
import json
import time
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config import get_config
from src.orchestration.memory_extraction import MemoryExtractionService
from src.core.unity import UnityService
from src.modular.base import MemoryItem
from src.modular.user import UserService
from src.modular.llm_client import get_llm_service

_config = get_config()
LOG_DIR = "eval_results/step1_extraction/logs"

def setup_logging():
    Path(LOG_DIR).mkdir(parents=True, exist_ok=True)
    log_file = Path(LOG_DIR) / "step1.log"
    log_file.write_text("")
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    logging.getLogger("src.modular.llm_client").setLevel(logging.DEBUG)
    return log_file

log_file = setup_logging()
logger = logging.getLogger(__name__)

DATA_PATH = "data/locomo10_processed.json"
OUTPUT_DIR = "eval_results/step1_extraction"
BATCH_SIZE = 0


class UserExtractionService:
    """用户独立的记忆提取服务"""

    def __init__(self, user_id: str, user_name: str):
        self.user_id = user_id
        self.user_name = user_name
        self.extraction_service = MemoryExtractionService(username=self.user_id)
        self.conversation_turn = 0

    def process_conversation(self, conversation: Dict):
        """处理一个对话（包含多轮）"""
        messages = conversation.get("messages", [])
        conversation_id = conversation.get("conversation_id", f"{self.user_id}_conv_{self.conversation_turn}")
        print("=" * 50)
        logger.info(f"[{self.user_id}] Processing conversation {self.conversation_turn}, messages: {len(messages)}\n")

        turns = self.extraction_service.parse_turns(conversation)

        unity = UnityService()

        for turn in turns:
            start_time = time.time()
            unity.session_turn_count += 1
            print("=" * 50)
            logger.info(f"[{self.user_id}] Processing turn {unity.session_turn_count}/{len(turns)}\n")

            fragments, atoms = self.extraction_service.extract_from_turn(turn, unity)

            if unity.should_deep_update():
                start = time.time()
                unity.perform_deep_update(self.user_id)
                self.extraction_service.time_log['深度更新'].append(time.time() - start)
            logger.info(f"[{self.user_id}] Processing turn {unity.session_turn_count} total time: {time.time() - start_time}\n")
            self.extraction_service.time_log['一轮对话'].append(time.time() - start_time)


        log_path = os.getenv("LOG")
        with open(log_path + f'/{self.user_id}extract_1_result_log.json', 'w', encoding='utf-8') as f:
            json.dump(self.extraction_service.log_result, f, ensure_ascii=False, indent=2)
        
        with open(log_path + f'/{self.user_id}extract_1_time_log.json', 'w', encoding='utf-8') as f:
            json.dump(self.extraction_service.time_log, f, ensure_ascii=False, indent=2)


        return self.extraction_service.log_result, self.extraction_service.time_log


def load_dataset(data_path: str) -> Dict:
    """加载数据集"""
    logger.info(f"Loading dataset from {data_path}")
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    logger.info(f"Dataset loaded: {data.get('dataset_name')}, {len(data.get('conversations', []))} conversations")
    return data


def parse_conversations_by_user(data: Dict) -> Dict[str, List[Dict]]:
    """解析数据集中每个用户的对话

    按speaker_id索引，返回每个用户的原始对话列表

    Returns:
        Dict[speaker_id, List[Dict]] - 每个用户的对话列表
    """
    user_conversations = defaultdict(list)

    for conv in data.get("conversations", []):
        messages = conv.get("messages", [])
        if not messages:
            continue

        first_speaker_id = messages[0].get("speaker_id", "")
        if first_speaker_id:
            user_conversations[first_speaker_id].append({
                "conversation_id": conv.get("conversation_id", ""),
                "messages": messages
            })

    return dict(user_conversations)


def run_step1(batch_size: int = BATCH_SIZE, max_conversations: int = None):
    """运行Step 1: 记忆提取

    Args:
        batch_size: 每批处理的对话数（用于测试）
        max_conversations: 最大处理的对话数（None使用环境变量默认值）
    """
    logger.info("=" * 60)
    logger.info("Step 1: 记忆提取")
    logger.info("=" * 60)

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = load_dataset(DATA_PATH)

    user_conversations = parse_conversations_by_user(data)

    json.dump(user_conversations, open(output_dir / "user_conversations.json", "w", encoding="utf-8"), ensure_ascii=False, indent=4)
    # exit(0)

    if max_conversations is None:
        max_conversations = get_config().me_max_conversations

    accumulate = get_config().me_accumulate_memories
    if not accumulate:
        logger.info("Clearing existing memories before extraction (ME_ACCUMULATE_MEMORIES=false)...")
        for user_id in user_conversations.keys():
            user_data_path = Path(f"{os.getenv('DB_DATA_BASE_PATH')}/{user_id}")
            if user_data_path.exists():
                for file in user_data_path.iterdir():
                    if file.is_file():
                        file.unlink()
                    elif file.is_dir():
                        for sub_file in file.rglob("*"):
                            if sub_file.is_file():
                                sub_file.unlink()
                logger.info(f"  Cleared: {user_data_path}")

    all_results = {}

    all_time = defaultdict(list)

    for idx, (user_id, conversations) in enumerate(user_conversations.items()):
        if max_conversations and idx >= max_conversations:
            break
        UserService.set_user_context(user_id)

        uid = UserService.get_current_user_id()
        print(f"userid: {user_id}, uid: {uid}")
        # exit(0)

        logger.info(f"\n{'='*40}")
        logger.info(f"Processing user: {user_id} ({idx+1}/{len(user_conversations)})")
        logger.info(f"Total conversations: {len(conversations)}")

        first_conv = conversations[0] if conversations else {}
        user_name = first_conv.get("messages", [{}])[0].get("speaker_name", "User") if first_conv.get("messages") else "User"
        # print(f"first_conv: {first_conv}, user_name: {user_name}")
        json.dump(conversations, open(output_dir / f"{user_id}_conversations_.json", "w", encoding="utf-8"), ensure_ascii=False, indent=4)
        # exit(0)
        user_service = UserExtractionService(user_id, user_name)



        # process_convs = conversations[:batch_size] if batch_size else conversations
        process_convs = conversations
        process_convs[0]["messages"] = process_convs[0]["messages"][:batch_size] if batch_size else process_convs[0]["messages"]


        for conv_idx, conversation in enumerate(process_convs):
            logger.info(f"  Conversation {conv_idx + 1}/{len(process_convs)}")

            con_result, con_time_log = user_service.process_conversation(conversation)

            for k, v in con_time_log.items():
                all_time[k].extend(con_time_log[k])

    save_path = os.getenv("MIDDLE_PATH")
    print(f"save_path: {save_path}")

    with open(os.path.join(save_path, "step1_time.json"), 'w', encoding='utf-8') as f:
        json.dump(all_time, f, ensure_ascii=False, indent=4)

    llm_service = get_llm_service()
    status = llm_service.parse_call_logs()
    with open(os.path.join(save_path, "step1_llm.json"), 'w', encoding='utf-8') as f:
        json.dump(status, f, ensure_ascii=False, indent=4)

    status = json.dumps(status, ensure_ascii=False, indent=4)
    print('='*20 + "LLM CALL" + '='*20)
    print(status)

    logger.info("\n" + "=" * 60)
    logger.info("Step 1 Completed!")
    logger.info("=" * 60)

    return all_results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Step 1: Memory Extraction")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE, help="Number of conversations to process")
    args = parser.parse_args()

    run_step1(batch_size=args.batch_size)