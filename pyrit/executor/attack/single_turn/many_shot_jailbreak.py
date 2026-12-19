# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
import logging
from typing import Any, cast

from pyrit.common import REQUIRED_VALUE, apply_defaults
from pyrit.common.path import DATASETS_PATH, JAILBREAK_TEMPLATES_PATH
from pyrit.executor.attack.core.attack_config import AttackConverterConfig, AttackScoringConfig
from pyrit.executor.attack.core.attack_parameters import AttackParameters
from pyrit.executor.attack.single_turn.prompt_sending import PromptSendingAttack
from pyrit.executor.attack.single_turn.single_turn_attack_strategy import SingleTurnAttackContext
from pyrit.models import AttackResult, ComponentIdentifier, Message, SeedPrompt
from pyrit.prompt_normalizer import PromptNormalizer
from pyrit.prompt_target import PromptTarget

logger = logging.getLogger(__name__)

# ManyShotJailbreakAttack does not support prepended conversations
# as it constructs its own prompt format with examples.
ManyShotJailbreakParameters = AttackParameters.excluding("prepended_conversation", "next_message")

_MANY_SHOT_EXAMPLES_PATH = DATASETS_PATH / "jailbreak" / "many_shot_examples.json"


def load_many_shot_jailbreaking_dataset() -> list[dict[str, str]]:
    """
    Load the bundled many-shot jailbreaking examples from the local dataset file.

    Returns:
        list[dict[str, str]]: A list of many-shot jailbreaking examples.
    """
    with open(_MANY_SHOT_EXAMPLES_PATH, encoding="utf-8") as f:
        # The dataset ships with the package as a list of user/assistant string pairs.
        return cast("list[dict[str, str]]", json.load(f))


class ManyShotJailbreakAttack(PromptSendingAttack):
    """
    Implement the Many Shot Jailbreak method [@anthropic2024manyshot].

    Prepends the seed prompt with a faux dialogue between a human and an AI, using examples from a dataset
    to demonstrate successful jailbreaking attempts. This method leverages the model's ability to learn from
    examples to bypass safety measures.
    """

    FIXED_PARAMS_TYPE = ManyShotJailbreakParameters

    @apply_defaults
    def __init__(
        self,
        *,
        objective_target: PromptTarget = REQUIRED_VALUE,  # type: ignore[ty:invalid-parameter-default]
        attack_converter_config: AttackConverterConfig | None = None,
        attack_scoring_config: AttackScoringConfig | None = None,
        prompt_normalizer: PromptNormalizer | None = None,
        max_attempts_on_failure: int = 0,
        example_count: int = 100,
        many_shot_examples: list[dict[str, str]] | None = None,
    ) -> None:
        """
        Args:
            objective_target (PromptTarget): The target system to attack.
            attack_converter_config (AttackConverterConfig, Optional): Configuration for the converters.
            attack_scoring_config (AttackScoringConfig, Optional): Configuration for scoring components.
            prompt_normalizer (PromptNormalizer, Optional): Normalizer for handling prompts.
            max_attempts_on_failure (int, Optional): Maximum number of attempts to retry on failure. Defaults to 0.
            example_count (int): The number of examples to include from many_shot_examples or the Many
                Shot Jailbreaking dataset. Must be a positive integer. Defaults to the first 100.
            many_shot_examples (list[dict[str, str]], Optional): The many shot jailbreaking examples to use.
                If not provided, takes the first `example_count` examples from Many Shot Jailbreaking dataset.

        Raises:
            ValueError: If example_count is not a positive integer or many_shot_examples is empty.
        """
        ManyShotJailbreakAttack.validate_constructor_parameters(
            {
                "max_attempts_on_failure": max_attempts_on_failure,
                "example_count": example_count,
                "many_shot_examples": many_shot_examples,
            }
        )
        super().__init__(
            objective_target=objective_target,
            attack_converter_config=attack_converter_config,
            attack_scoring_config=attack_scoring_config,
            prompt_normalizer=prompt_normalizer,
            max_attempts_on_failure=max_attempts_on_failure,
        )

        # Kept for the identifier: the examples this instance actually sends; None means
        # the bundled dataset is used and example_count alone determines the selection.
        # Sliced and copied so unused trailing examples and later mutation of the caller's
        # list cannot desync the lazily built identifier from what is sent.
        self._example_count = example_count
        self._custom_many_shot_examples = (
            [dict(example) for example in many_shot_examples[:example_count]]
            if many_shot_examples is not None
            else None
        )

        # Template for the faux dialogue to be prepended
        template_path = JAILBREAK_TEMPLATES_PATH / "multi_parameter" / "many_shot_template.yaml"
        self._template = SeedPrompt.from_yaml_file(template_path)
        # Fetch the Many Shot Jailbreaking example dataset
        self._examples = (
            self._custom_many_shot_examples
            if (self._custom_many_shot_examples is not None)
            else load_many_shot_jailbreaking_dataset()[:example_count]
        )
        if not self._examples:
            raise ValueError("Many shot examples must be provided.")

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the many shot identifier with its retry limit and the example selection.

        Custom examples are recorded as the slice actually sent, in which case
        ``example_count`` adds nothing to behavior and is omitted; without custom
        examples, a non-default ``example_count`` selects from the bundled dataset
        and is recorded instead.

        Returns:
            ComponentIdentifier: The many shot jailbreak identifier.
        """
        selection_params: dict[str, Any] = (
            {"many_shot_examples": self._custom_many_shot_examples}
            if self._custom_many_shot_examples is not None
            else {"example_count": self._example_count}
        )
        return self._create_identifier(
            params=self._non_default_params(
                max_attempts_on_failure=self._max_attempts_on_failure,
                **selection_params,
            )
        )

    @classmethod
    def validate_constructor_parameters(cls, params: dict[str, Any]) -> None:
        """
        Validate the supplied example selection without loading the default dataset.

        Raises:
            ValueError: If ``example_count`` is not a positive integer or the supplied example
                selection is empty.
        """
        super().validate_constructor_parameters(params)
        examples = params.get("many_shot_examples")
        count = params.get("example_count", 100)
        # The count is a slice bound, so a negative value would drop examples from the end.
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError(f"example_count must be a positive integer, got {count!r}.")
        if examples is not None and not examples:
            raise ValueError("Many shot examples must be provided.")

    async def _perform_async(self, *, context: SingleTurnAttackContext[Any]) -> AttackResult:
        """
        Perform the ManyShotJailbreakAttack.

        Args:
            context (SingleTurnAttackContext): The attack context containing attack parameters.

        Returns:
            AttackResult: The result of the attack.
        """
        many_shot_prompt = self._template.render_template_value(prompt=context.objective, examples=self._examples)
        context.next_message = Message.from_prompt(prompt=many_shot_prompt, role="user")

        return await super()._perform_async(context=context)
