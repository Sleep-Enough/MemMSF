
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
from src.core.unity import UnityService
from src.modular.base import  MemoryItem
from src.modular.user import UserService

from collections import defaultdict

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
BATCH_SIZE = 100000


def load_dataset(data_path: str) -> Dict:
    """加载数据集"""
    logger.info(f"Loading dataset from {data_path}")
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    data_qa = data['qa_pairs']

    data_all = []

    max_conversations = get_config().me_max_conversations
    for d in data_qa:
        con_id = int(d["metadata"]["conversation_id"].split('_')[1])

        if con_id >= max_conversations:
            continue

        data_all.append(d)

    return data_all




def run_step2(batch_size: int = BATCH_SIZE, max_conversations: int = None):
    """运行Step 1: 记忆提取

    Args:
        batch_size: 每批处理的对话数（用于测试）
        max_conversations: 最大处理的对话数（None使用环境变量默认值）
    """
    logger.info("=" * 60)
    logger.info("Step 2: 记忆检索")
    logger.info("=" * 60)

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = load_dataset(DATA_PATH)

    data = data[:batch_size]


    all_result = []
    all_time = defaultdict(list)
    # 遍历qa
    for idx, data_qa in enumerate(data):
        """
        
            {
            "question_id": "locomo_0_qa0",
            "question": "When did Caroline go to the LGBTQ support group?",
            "answer": "7 May 2023",
            "category": "2",
            "evidence": [
                "D1:3"
            ],
            "metadata": {
                "conversation_id": "locomo_0"
            }
            },
        """

        question = data_qa["question"]
        answer = data_qa["answer"]
        category = data_qa["category"]
        conversation_id = data_qa["metadata"]["conversation_id"]

        logger.info(f"\n{'='*40}")
        logger.info(f"Processing user: {conversation_id} ({idx+1}/{len(data)})")
        
        user_list = os.listdir(os.getenv("DB_DATA_BASE_PATH"))
        user_id = ''
        user_name = ''
        for i in user_list:
            if i.endswith(conversation_id):
                user_id = i
                # user_name = i.split('_')[0]
        if not user_id:
            raise ValueError("user_id not find")
            
        UserService.set_user_context(user_id)

        logger.info(f"Processing user: {user_id}")

        unity = UnityService()

        result = unity.recall_memories(question)

        data_qa["retrieve"] = result.to_dict()

        tmp_time = unity.retrieve_time
        for k, v in tmp_time.items():
            all_time[k].extend(tmp_time[k])

        all_result.append(data_qa)
    save_path = os.getenv("MIDDLE_PATH")
    print(f"save_path: {save_path}")
    with open(os.path.join(save_path, "step2.json"), 'w', encoding='utf-8') as f:
        json.dump(all_result, f, ensure_ascii=False, indent=4)
    
    with open(os.path.join(save_path, "step2_time.json"), 'w', encoding='utf-8') as f:
        json.dump(all_time, f, ensure_ascii=False, indent=4)
    
    llm_service = get_llm_service()
    status = llm_service.parse_call_logs()
    with open(os.path.join(save_path, "step2_llm.json"), 'w', encoding='utf-8') as f:
        json.dump(status, f, ensure_ascii=False, indent=4)
        
    
    
    logger.info(f"Processing Over Safely")



    return all_result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Step 1: Memory Extraction")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE, help="Number of conversations to process")
    args = parser.parse_args()

    run_step2(batch_size=args.batch_size)