"""LLM persona user simulator package for SAPIENT (evaluation-time only).

This package replaces SAPIENT's deterministic oracle user simulator with an
LLM-driven persona simulator. The LLM judges accept/reject/uncertain from a
persona card + conversation history + rendered option cards, and is *never*
shown the hidden target item id/name or its attribute set.

Nothing here is imported by the training pipeline; it is only wired in by the
new ``evaluate_persona.py`` entry point.
"""

from .card_renderer import RENDERER_REGISTRY, get_renderer
from .llm_persona_simulator import LLMPersonaSimulator

__all__ = ["RENDERER_REGISTRY", "get_renderer", "LLMPersonaSimulator"]
