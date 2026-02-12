# src/utils/evaluator.py

from typing import Dict, Any
from datetime import datetime

from .eval_metrics import evaluate_sample_metrics


class Evaluator:
    def __init__(self, run_name: str = "default_run"):
        self.run_name = run_name

    def evaluate(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """
        输入一条样本，返回包含 metrics 的扩展样本。
        """
        metrics = evaluate_sample_metrics(sample)
        enriched = {
            **sample,
            "metrics": metrics,
            "overall_score": metrics["overall_score"],
            "eval_run_name": self.run_name,
            "eval_timestamp": datetime.utcnow().isoformat(),
        }
        return enriched