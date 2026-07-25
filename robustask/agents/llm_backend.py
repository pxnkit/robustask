"""Optional language model boundary.

The controller remains authoritative even when a model proposes wording.
"""

from __future__ import annotations

from dataclasses import dataclass

from robustask.actions import Action


@dataclass(slots=True)
class LLMBackend:
    model_name: str

    def render_action(self, action: Action) -> str:
        """Render an action with optional Transformers support."""

        try:
            import transformers  # noqa: F401
        except ImportError as error:
            raise RuntimeError(
                "LLM support is optional. Install robustask[llm] to enable it."
            ) from error
        return str(action)
