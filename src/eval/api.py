"""LLM API extractor backed by litellm."""

from dataclasses import dataclass, field
from typing import Any

from src.eval.base import Extractor, ExtractionResult
from src.prompt import PromptVariant, build_messages
from src.type import Graph
from src.util import extract_json


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """A pinned litellm model id plus per-model completion kwargs."""

    model: str
    completion_kwargs: dict[str, Any] = field(default_factory=dict)


# Aliases are the stable CLI interface; specs carry the per-provider knobs
# that keep the comparison with the local baselines fair (reasoning dialed to
# the provider's minimum, deterministic decoding where the model accepts it).
MODEL_REGISTRY: dict[str, ModelSpec] = {
    # Thinking is off by default on flash-lite; no override needed.
    "gemini-2.5-flash-lite": ModelSpec(
        model="gemini/gemini-2.5-flash-lite",
        completion_kwargs={"temperature": 0.0},
    ),
    # Reasoning-first model: "minimal" effort approximates no reasoning.
    # gpt-5 models reject non-default temperature, so none is set.
    "gpt-5-nano": ModelSpec(
        model="openai/gpt-5-nano",
        completion_kwargs={"reasoning_effort": "minimal"},
    ),
    "claude-haiku-4.5": ModelSpec(
        model="anthropic/claude-haiku-4-5",
        completion_kwargs={"temperature": 0.0},
    ),
}


class APIExtractor(Extractor):
    """Extractor calling a hosted chat model through litellm.

    Credentials come from provider env vars only (GEMINI_API_KEY,
    OPENAI_API_KEY, ANTHROPIC_API_KEY, ...); a missing key fails at
    construction rather than mid-run. A request that still fails after
    retries yields a sentinel parse-failure result instead of raising, so
    one flaky call cannot kill a paid inference pass.
    """

    def __init__(
        self,
        model: str,
        prompt_variant: PromptVariant = "schema_examples",
        max_tokens: int = 512,
        num_retries: int = 3,
    ):
        try:
            self.spec = MODEL_REGISTRY[model]
        except KeyError:
            raise ValueError(
                f"Unknown API model {model!r}; available: {sorted(MODEL_REGISTRY)}"
            ) from None
        self.prompt_variant = prompt_variant
        self.max_tokens = max_tokens
        self.num_retries = num_retries
        self._validate_environment()

    def _validate_environment(self) -> None:
        import litellm

        check = litellm.validate_environment(self.spec.model)
        if not check["keys_in_environment"]:
            # missing_keys lists alternatives; any one of them suffices.
            raise RuntimeError(
                f"No credentials for {self.spec.model}; "
                f"set one of: {check['missing_keys']}"
            )

    def _complete(self, text: str) -> str:
        import litellm

        # content_as_list is a Qwen chat-template quirk; API chat models
        # take plain string content.
        response = litellm.completion(
            model=self.spec.model,
            messages=build_messages(
                text,
                content_as_list=False,
                prompt_variant=self.prompt_variant,
            ),
            max_tokens=self.max_tokens,
            num_retries=self.num_retries,
            **self.spec.completion_kwargs,
        )
        return response.choices[0].message.content or ""

    def extract_batch(self, texts: list[str]) -> list[ExtractionResult]:
        results: list[ExtractionResult] = []
        for text in texts:
            try:
                raw = self._complete(text)
            except Exception as exc:  # noqa: BLE001 - any provider error becomes a sentinel
                results.append(
                    ExtractionResult(graph=None, raw_output=f"<api_error> {exc}")
                )
                continue
            results.append(
                ExtractionResult(graph=Graph.from_json(extract_json(raw)), raw_output=raw)
            )
        return results
