from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..core.llm_engine import LLMEngine


@dataclass
class Critic:
    """Agent responsible for reviewing and critiquing solver drafts.

    Attributes:
        engine: LLM engine for API calls.
        prompt_critique: Prompt template for critique generation.
        system: Optional system message for LLM context.
    """

    engine: LLMEngine
    prompt_critique: str
    system: Optional[str] = None

    def critique(self, problem: str, draft_text: str) -> str:
        """Generate critique feedback for a solver draft.

        Args:
            problem: Original problem statement.
            draft_text: The solver's draft solution to review.

        Returns:
            Critique text containing identified issues and suggestions.
        """
        user = (
            f"{self.prompt_critique}\n\n"
            f"User problem:\n{problem}\n\n"
            f"Solver draft:\n{draft_text}"
        )
        return self.engine.chat(system=self.system, user=user)

