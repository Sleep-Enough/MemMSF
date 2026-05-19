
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
from src.modular.base import MemoryItem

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

err = []

def get_rate(e, al):

    s = 0
    for i in e:
        if i in al:
            s += 1

    
    s /= len(e)
    if s > 1:
        err.append(e)
        err.append(al)

    return s

def get_score_by_evidence(evidence, result):

    all_evidence = []
    score = []
    for _iter in result.keys():
        for it in result[_iter]:
            all_evidence.extend(it['dia_id'])
        
        s = get_rate(evidence, set(all_evidence))
        score.append(s)
    
    return score

BATCH_SIZE = 3

all_category = defaultdict(list)

def run_step3(batch_size: int = BATCH_SIZE, max_conversations: int = None):
    """运行Step 1: 记忆提取

    Args:
        batch_size: 每批处理的对话数（用于测试）
        max_conversations: 最大处理的对话数（None使用环境变量默认值）
    """
    logger.info("=" * 60)
    logger.info("Step 3: 记忆测评")
    logger.info("=" * 60)

    data_path = os.getenv("MIDDLE_PATH")
    with open(os.path.join(data_path, "step2.json"), 'r', encoding='utf-8') as f:
        datas = json.load(f)

    all_result = []
    just_score = []
    # 遍历qa
    for idx, data_qa in enumerate(datas):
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
        evidence = data_qa['evidence']

        logger.info(f"\n{'='*40}")
        logger.info(f"Processing user: {conversation_id} ({idx+1}/{len(data_qa)})")

        result = data_qa["retrieve"]["results_by_iteration"]
        # print(evidence[0][:200])
        print(f"{evidence}, \n{len(result)}")
        print(data_qa['question_id'])
        if not evidence:
            continue
        # exit(0)
        score = get_score_by_evidence(evidence, result)
        data_qa['score'] = score
        data_qa['retrieve'] = ''

        all_category[category].append(score)

        all_result.append(data_qa)

        just_score.append(score)
        logger.info(f"Processing score: {score})")

    with open(os.getenv("MIDDLE_PATH") + "/step3.json", 'w', encoding='utf-8') as f:
        json.dump(all_result, f, ensure_ascii=False, indent=4)
    t = 0
    for i in just_score:
        
        if i[0]!=i[-1]:
            t += 1
    print(f"diffent: {t/len(just_score)}")

    scores = [0] * int(os.getenv("UT_MAX_RECALL_ITERATIONS"))
    for i in just_score:
        for k in range(int(os.getenv("UT_MAX_RECALL_ITERATIONS"))):
            scores[k] += i[k] if k<len(i) else i[-1]
    
    scores = [s/len(just_score) for s in scores]
    print('score========')
    print(scores)

    save_category = {}

    for idt, category_res in all_category.items():
        print(f"keys: {all_category.keys()}")

        scores_2 = [0] * int(os.getenv("UT_MAX_RECALL_ITERATIONS"))

        for i in category_res:
            for k in range(int(os.getenv("UT_MAX_RECALL_ITERATIONS"))):
                scores_2[k] += i[k] if k<len(i) else i[-1]
        
        scores_2 = [s/len(category_res) for s in scores_2]

        save_category[idt] = scores_2
        save_category[str(idt) + "_len"] = len(category_res)

        print('===================')
        print(f"k: {idt} len: {len(category_res)}\n{scores_2}")
        print(f"example: {category_res[0]}")

    with open(os.getenv("MIDDLE_PATH") + "/step3_just_score_category.json", 'w', encoding='utf-8') as f:
        json.dump(save_category, f, ensure_ascii=False, indent=4)




    # for i in range(1, len(scores)):
    #     scores[i] += scores[i-1]
    just_score.insert(0, scores)
    with open(os.getenv("MIDDLE_PATH") + "/step3_just_score.json", 'w', encoding='utf-8') as f:
        json.dump(just_score, f, ensure_ascii=False, indent=4)
    
    for i, s in enumerate(scores):
        print(f"回忆次数：{i+1}， 召回率：{s:.2%}")
        
    
    
    logger.info(f"Processing Over Safely")
    print(err)



    return all_result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Step 1: Memory Extraction")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE, help="Number of conversations to process")
    args = parser.parse_args()

    run_step3(batch_size=args.batch_size)