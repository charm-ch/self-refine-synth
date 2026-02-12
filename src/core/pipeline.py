from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from dotenv import load_dotenv
from tqdm import tqdm

from ..roles.critic import Critic
from ..roles.solver import Solver
from ..utils.data_handler import append_jsonl, load_or_seed_jsonl, read_jsonl
from ..utils.logger import setup_logger
from .llm_engine import LLMConfig, LLMEngine, expand_env_vars


@dataclass(frozen=True)
class IOConfig:
    """输入/输出文件配置。

    Attributes:
        data_dir: 包含所有数据文件的目录。
        seeds_file: 种子问题文件名（输入）。
        drafts_file: 初始求解器草稿文件名。
        critiques_file: 批评者反馈记录文件名。
        final_file: 最终精炼数据集文件名。
    """

    data_dir: str
    seeds_file: str
    drafts_file: str
    critiques_file: str
    final_file: str


@dataclass(frozen=True)
class LoopConfig:
    """精炼循环配置。

    Attributes:
        max_rounds: 初始草稿后的批评-精炼迭代次数。
    """

    max_rounds: int


@dataclass(frozen=True)
class AppConfig:
    """完整的应用程序配置。

    Attributes:
        llm: LLM 引擎配置。
        io: 输入/输出文件路径。
        loop: 精炼循环设置。
        log_dir: 日志文件目录。
        log_level: 日志级别（例如："INFO"、"DEBUG"）。
    """

    llm: LLMConfig
    io: IOConfig
    loop: LoopConfig
    log_dir: str
    log_level: str


def load_yaml(path: str | Path) -> Dict[str, Any]:
    """加载并解析 YAML 配置文件。

    Args:
        path: YAML 文件路径。

    Returns:
        解析后的 YAML 内容（字典格式）。如果文件为空或无效，返回空字典。
    """
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_app_config(config_path: str | Path) -> AppConfig:
    """从 YAML 文件加载应用程序配置。

    展开环境变量并为缺失的键应用默认值。

    Args:
        config_path: config.yaml 文件路径。

    Returns:
        加载了所有设置的 AppConfig 实例。
    """
    raw = expand_env_vars(load_yaml(config_path))

    llm = LLMConfig(
        provider=str(raw.get("provider", "openai_compatible")),
        model=str(raw.get("model", "gpt-4o-mini")),
        temperature=float(raw.get("temperature", 0.2)),
        max_tokens=int(raw.get("max_tokens", 1200)),
        max_retries=int(raw.get("max_retries", 3)),
        base_url=(raw.get("base_url") or None),
    )
    io = IOConfig(
        data_dir=str(raw.get("data_dir", "data")),
        seeds_file=str(raw.get("seeds_file", "0_seeds.jsonl")),
        drafts_file=str(raw.get("drafts_file", "1_drafts.jsonl")),
        critiques_file=str(raw.get("critiques_file", "2_critiques.jsonl")),
        final_file=str(raw.get("final_file", "3_final_dataset.jsonl")),
    )
    loop = LoopConfig(max_rounds=int(raw.get("max_rounds", 2)))
    return AppConfig(
        llm=llm,
        io=io,
        loop=loop,
        log_dir=str(raw.get("log_dir", "logs")),
        log_level=str(raw.get("log_level", "INFO")),
    )


def load_prompts(prompts_path: str | Path) -> Dict[str, str]:
    """从 YAML 文件加载提示词模板。

    Args:
        prompts_path: prompts.yaml 文件路径。

    Returns:
        包含以下键的字典："solver_draft"、"solver_refine"、"critic_critique"。
    """
    raw = load_yaml(prompts_path)
    return {
        "solver_draft": raw["solver"]["draft"],
        "solver_refine": raw["solver"]["refine"],
        "critic_critique": raw["critic"]["critique"],
    }


def now_iso() -> str:
    """获取当前 UTC 时间的 ISO 8601 格式（带 'Z' 后缀）。

    Returns:
        ISO 8601 格式的时间戳字符串（例如："2026-02-03T12:00:00Z"）。
    """
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


class SelfRefinePipeline:
    """编排自我精炼合成过程的主流水线。

    为每个种子问题实现 生成 -> 批评 -> 精炼 循环。
    """

    def __init__(self, *, config_path: str | Path, prompts_path: str | Path):
        """使用配置和提示词初始化流水线。

        Args:
            config_path: config.yaml 文件路径。
            prompts_path: prompts.yaml 文件路径。
        """
        load_dotenv(override=False)
        self.cfg = load_app_config(config_path)
        self.prompts = load_prompts(prompts_path)
        self.logger = setup_logger("self_refine_synth", self.cfg.log_dir, self.cfg.log_level)

        self.engine = LLMEngine(self.cfg.llm)
        self.solver = Solver(
            engine=self.engine,
            prompt_draft=self.prompts["solver_draft"],
            prompt_refine=self.prompts["solver_refine"],
        )
        self.critic = Critic(engine=self.engine, prompt_critique=self.prompts["critic_critique"])

        self.data_dir = Path(self.cfg.io.data_dir)
        self.paths = {
            "seeds": self.data_dir / self.cfg.io.seeds_file,
            "drafts": self.data_dir / self.cfg.io.drafts_file,
            "critiques": self.data_dir / self.cfg.io.critiques_file,
            "final": self.data_dir / self.cfg.io.final_file,
        }

    def run(self, *, limit: Optional[int] = None, append: bool = True) -> None:
        """在种子问题上执行自我精炼流水线。

        对每个种子：
        1. 使用 Solver 生成初始草稿。
        2. 运行最多 max_rounds 轮 批评 -> 精炼 迭代。
        3. 写入中间结果（草稿、批评）和最终数据集。

        Args:
            limit: 可选的处理种子数量限制（用于测试）。
            append: 如果为 True，追加到现有输出文件；否则覆盖。

        Raises:
            FileNotFoundError: 如果种子文件缺失或为空。
        """
        self.data_dir.mkdir(parents=True, exist_ok=True)

        seeds = list(read_jsonl(self.paths["seeds"]))
        if not seeds:
            raise FileNotFoundError(f"No seeds found. Please create: {self.paths['seeds']}")

        if limit is not None:
            seeds = seeds[:limit]

        self.logger.info("Loaded %d seeds from %s", len(seeds), self.paths["seeds"])
        self.logger.info("Writing outputs into %s", self.data_dir.resolve())

        for seed in tqdm(seeds, desc="self-refine"):
            sid = str(seed.get("id") or uuid.uuid4())
            problem = str(seed.get("input") or seed.get("prompt") or "").strip()
            if not problem:
                self.logger.warning("Skipping empty seed id=%s", sid)
                continue

            meta = {
                "id": sid,
                "ts": now_iso(),
                "model": self.cfg.llm.model,
                "temperature": self.cfg.llm.temperature,
                "max_rounds": self.cfg.loop.max_rounds,
            }

            draft_text, draft_rationale, draft_output = self.solver.draft(problem)
            if not (draft_text or draft_output):
                self.logger.warning("Empty draft from solver; skipping seed id=%s", sid)
                continue
            draft_row = {
                **meta,
                "input": problem,
                "draft_text": draft_text,
                "draft_rationale": draft_rationale,
                "draft_output": draft_output,
            }
            append_jsonl(self.paths["drafts"], draft_row) if append else None

            current_text = draft_text
            current_rationale = draft_rationale
            current_output = draft_output

            for r in range(1, self.cfg.loop.max_rounds + 1):
                critic_text = self.critic.critique(problem, current_text)
                if not critic_text:
                    self.logger.warning(
                        "Empty critic response at round %s for id=%s; stopping further refinement",
                        r,
                        sid,
                    )
                    break
                critique_row = {
                    **meta,
                    "round": r,
                    "input": problem,
                    "draft_text": current_text,
                    "critic_text": critic_text,
                }
                append_jsonl(self.paths["critiques"], critique_row) if append else None

                refined_text, refined_rationale, refined_output = self.solver.refine(
                    problem, current_text, critic_text
                )
                # 防止提供商偶尔返回空内容：保留最后一个非空答案，而不是用空白覆盖。
                if not (refined_text or refined_output or refined_rationale):
                    self.logger.warning(
                        "Empty refine response at round %s for id=%s; keeping previous answer",
                        r,
                        sid,
                    )
                    continue

                current_text = refined_text
                current_rationale = refined_rationale or current_rationale
                current_output = refined_output or current_output

            final_row = {
                **meta,
                "input": problem,
                # 注意：用户要求格式为 {Input, Rational(思考过程), Output}
                "rationale": current_rationale,
                "output": current_output,
            }
            append_jsonl(self.paths["final"], final_row) if append else None

        self.logger.info("Done. drafts=%s critiques=%s final=%s", self.paths["drafts"], self.paths["critiques"], self.paths["final"])


def ensure_example_seeds(seeds_path: str | Path) -> None:
    """如果种子文件不存在，创建示例种子问题。

    Args:
        seeds_path: 应创建种子文件的路径。
    """
    seeds_path = Path(seeds_path)
    if seeds_path.exists():
        return
    example = [
        {"id": "math-001", "input": "Compute the value of (1+2+...+100). Provide the final number."},
        {
            "id": "logic-001",
            "input": "If all bloops are razzies and some razzies are lazzies, can we conclude some bloops are lazzies? Explain.",
        },
        {
            "id": "code-001",
            "input": "Write a Python function that checks if a string is a palindrome (ignore case and non-alphanumeric).",
        },
    ]
    load_or_seed_jsonl(seeds_path, example)

