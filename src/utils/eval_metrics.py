# src/utils/eval_metrics.py

import math
from typing import Dict, Any, Optional
from collections import Counter


def _safe_len(text: Optional[str]) -> int:
    if text is None:
        return 0
    return len(text.strip())


def _tokenize(text: str):
    # 简单按空格切词，你可以替换为更专业的 tokenizer
    return text.strip().split()


def length_score(output: str, min_len: int = 10, max_len: int = 400) -> float:
    """
    根据长度给一个 [0, 1] 分数：太短或太长都会扣分。
    """
    n = _safe_len(output)
    if n == 0:
        return 0.0
    if n <= min_len or n >= max_len:
        return 0.2  # 给一个较低分
    # 简单线性从 0.2 ~ 1.0 过渡
    mid = (min_len + max_len) / 2
    return 1.0 - abs(n - mid) / (max_len - min_len) * 0.8


def diversity_score(output: str) -> float:
    """
    简单的多样性指标：独特 token 比例。
    """
    tokens = _tokenize(output)
    if not tokens:
        return 0.0
    unique = len(set(tokens))
    ratio = unique / len(tokens)
    # 限制在 [0, 1]
    return max(0.0, min(1.0, ratio))


def repetition_penalty(output: str, top_k: int = 3) -> float:
    """
    惩罚高频重复 token，返回 [0, 1]，越高越好（重复越少）。
    """
    tokens = _tokenize(output)
    if not tokens:
        return 0.0
    counts = Counter(tokens)
    most_common = counts.most_common(top_k)
    if not most_common:
        return 1.0
    max_freq = most_common[0][1] / len(tokens)
    # 如果最频繁 token 占比 > 0.3 就开始降分
    penalty = max(0.0, 1.0 - max(0.0, max_freq - 0.3) * 2)
    return penalty


def reference_similarity(output: str, reference: Optional[str]) -> float:
    """
    非常粗糙的参考相似度，你可以换成 BLEU/ROUGE/BERTScore/LLM 评分。
    若没有 reference，则返回 0.5（中性分）。
    """
    if not reference:
        return 0.5

    out_tokens = set(_tokenize(output))
    ref_tokens = set(_tokenize(reference))
    if not out_tokens or not ref_tokens:
        return 0.0
    inter = len(out_tokens & ref_tokens)
    union = len(out_tokens | ref_tokens)
    jaccard = inter / union
    return max(0.0, min(1.0, jaccard))


def aggregate_score(metrics: Dict[str, float], weights: Optional[Dict[str, float]] = None) -> float:
    """
    把多个子指标加权求和，得到一个总分 [0, 1]。
    """
    if weights is None:
        weights = {
            "length_score": 0.2,
            "diversity_score": 0.3,
            "repetition_penalty": 0.2,
            "reference_similarity": 0.3,
        }
    total_weight = sum(weights.get(k, 0.0) for k in metrics.keys())
    if total_weight <= 0:
        return 0.0

    score = 0.0
    for name, value in metrics.items():
        w = weights.get(name, 0.0)
        score += w * value

    return max(0.0, min(1.0, score / total_weight))


def evaluate_sample_metrics(sample: Dict[str, Any]) -> Dict[str, float]:
    """
    针对单个样本，返回各个子指标 + 总分。
    """
    output = sample.get("output", "") or ""
    reference = sample.get("reference")

    m = {
        "length_score": length_score(output),
        "diversity_score": diversity_score(output),
        "repetition_penalty": repetition_penalty(output),
        "reference_similarity": reference_similarity(output, reference),
    }
    m["overall_score"] = aggregate_score(m)

    return m