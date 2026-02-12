from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from ..core.llm_engine import LLMEngine


def _parse_solver_text(text: str) -> Tuple[str, str]:
    """Parse solver response text into rationale and output.

    Expected format:
        Rationale: <reasoning>
        Output: <final answer>

    Args:
        text: Raw solver response text.

    Returns:
        Tuple of (rationale, output). If "Output:" is missing, returns ("", text).
        If "Rationale:" is missing, rationale will be empty string.
    """
    rationale = ""
    output = text.strip()
    if "Output:" in text:
        before, after = text.split("Output:", 1)
        output = after.strip()
        if "Rationale:" in before:
            rationale = before.split("Rationale:", 1)[1].strip()
    return rationale, output


@dataclass
class Solver:
    """Agent responsible for solving problems and refining solutions based on feedback.

    Attributes:
        engine: LLM engine for API calls.
        prompt_draft: Prompt template for initial problem solving.
        prompt_refine: Prompt template for refining solutions after critique.
        system: Optional system message for LLM context.
    """

    engine: LLMEngine
    prompt_draft: str
    prompt_refine: str
    system: Optional[str] = None

    def draft(self, problem: str) -> Tuple[str, str, str]:
        """Generate an initial solution draft for a problem.

        Args:
            problem: The problem statement to solve.

        Returns:
            Tuple of (full_text, rationale, output) parsed from LLM response.
        """
        text = self.engine.chat(system=self.system, user=f"{self.prompt_draft}\n\nUser problem:\n{problem}")
        rationale, output = _parse_solver_text(text)
        return text, rationale, output

    def refine(self, problem: str, prev_draft: str, critic_text: str) -> Tuple[str, str, str]:
        """Refine a previous draft based on critic feedback.

        Args:
            problem: Original problem statement.
            prev_draft: Previous solution draft text.
            critic_text: Feedback from the critic agent.

        Returns:
            Tuple of (full_text, rationale, output) for the refined solution.
        """
        user = (
            f"{self.prompt_refine}\n\n"
            f"User problem:\n{problem}\n\n"
            f"Previous draft:\n{prev_draft}\n\n"
            f"Critic feedback:\n{critic_text}"
        )
        text = self.engine.chat(system=self.system, user=user)
        rationale, output = _parse_solver_text(text)
        return text, rationale, output

