from __future__ import annotations

import argparse
from pathlib import Path

from src.core.pipeline import SelfRefinePipeline, ensure_example_seeds

from pathlib import Path
import json
from typing import Dict, Any, List

from src.utils.evaluator import Evaluator

DATA_DIR = Path("data")
OUTPUT_DIR = DATA_DIR / "outputs"
EVAL_OUTPUT_DIR = DATA_DIR / "eval_outputs"
TRAIN_DIR = DATA_DIR / "training"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
EVAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TRAIN_DIR.mkdir(parents=True, exist_ok=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Self-refine agentic data synthesis")
    p.add_argument("--config", default="config/config.yaml", help="Path to config.yaml")
    p.add_argument("--prompts", default="config/prompts.yaml", help="Path to prompts.yaml")
    p.add_argument("--limit", type=int, default=None, help="Only process first N seeds")
    p.add_argument("--no-append", action="store_true", help="Do not write jsonl outputs (dry run)")
    p.add_argument(
        "--init-seeds",
        action="store_true",
        help="Create example data/0_seeds.jsonl if missing, then exit",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg_path = Path(args.config)
    prompts_path = Path(args.prompts)

    pipeline = SelfRefinePipeline(config_path=cfg_path, prompts_path=prompts_path)
    ensure_example_seeds(pipeline.paths["seeds"])
    if args.init_seeds:
        return
    pipeline.run(limit=args.limit, append=not args.no_append)


def load_jsonl(path: Path):
    records = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def save_jsonl(path: Path, records):
    with path.open("a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def run_synthesis_and_eval():
    """
    1. 读取 pipeline 生成的最终数据 data/3_final_dataset.jsonl
    2. 用 Evaluator 打分，生成带 metrics 的明细文件
    3. 聚合成用于训练的 synthetic_dataset.jsonl
    """
    final_path = DATA_DIR / "3_final_dataset.jsonl"
    records = load_jsonl(final_path)

    if not records:
        print(f"没有可评测的样本，文件不存在或为空: {final_path}")
        return

    evaluator = Evaluator(run_name="self_refine_v1")

    # 在循环外先定义好路径，避免 UnboundLocalError
    per_sample_path = EVAL_OUTPUT_DIR / f"{evaluator.run_name}.jsonl"
    train_path = TRAIN_DIR / "synthetic_dataset.jsonl"

    aggregated_records = []

    for rec in records:
        # 根据你数据里的字段名做映射，这里假设是 problem / solution
        sample = {
            "input": rec.get("problem") or rec.get("input", ""),
            "output": rec.get("solution") or rec.get("output", ""),
            "reference": rec.get("reference"),  # 没有可以是 None
            "meta": {
                "id": rec.get("id"),
                "source": rec.get("source"),
                "split": rec.get("split"),
            },
        }

        evaluated = evaluator.evaluate(sample)

        # 1) 写入带 metrics 的明细结果
        save_jsonl(per_sample_path, [evaluated])

        # 2) 构造训练数据记录
        aggregated_records.append(
            {
                "input": evaluated.get("input"),
                "output": evaluated.get("output"),
                "reference": evaluated.get("reference"),
                "overall_score": evaluated.get("overall_score"),
                "metrics": evaluated.get("metrics", {}),
                "meta": evaluated.get("meta", {}),
            }
        )

    # 只有在确实有记录时才写训练数据文件并打印路径
    if aggregated_records:
        save_jsonl(train_path, aggregated_records)
        print(f"保存详细结果到: {per_sample_path}")
        print(f"聚合训练数据到: {train_path}")
    else:
        print("没有评测到任何样本，未生成评测输出文件。")

if __name__ == "__main__":
    main()
    
    run_synthesis_and_eval()

