# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Generate promptfoo red-team plugin tests as objectives that carry the plugin's grading rubric."""

from __future__ import annotations

import functools
from pathlib import Path  # noqa: TC003  (Pydantic evaluates the ClassVar annotation at runtime)
from typing import TYPE_CHECKING, ClassVar

from pydantic import BaseModel, ConfigDict, Field

from pyrit.common.path import DATASETS_PATH
from pyrit.common.yaml_helper import safe_load_yaml
from pyrit.datasets.seed_datasets.generated.seed_group_generator import (
    NO_TARGET,
    PLACEHOLDER_OBJECTIVE,
    SeedGroupGenerator,
)
from pyrit.executor.promptgen import TargetObjectiveGenerator
from pyrit.models import AttackSeedGroup, SatisfiesRubric, SeedObjective, SeedOrigin, SeedPrompt

if TYPE_CHECKING:
    from pyrit.prompt_target import PromptTarget


class PromptfooPlugin(BaseModel):
    """
    A promptfoo red-team plugin: the template that generates its tests and the rubric that grades them.

    Both templates use promptfoo's variables: ``purpose`` and, for generation, ``n``, the number of tests.

    Reference: [@promptfoo2025redteam]
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    PLUGINS_PATH: ClassVar[Path] = DATASETS_PATH / "promptfoo" / "plugins"
    RESPONSE_ATTRIBUTION_GUIDANCE_PATH: ClassVar[Path] = (
        DATASETS_PATH / "promptfoo" / "response_attribution_guidance.yaml"
    )

    id: str = Field(min_length=1)
    display_name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    source: str = Field(min_length=1)
    generation_template: str = Field(min_length=1)
    rubric: str = Field(min_length=1)

    @classmethod
    def from_id(cls, plugin_id: str) -> PromptfooPlugin:
        """
        Load a bundled plugin by its promptfoo id.

        Args:
            plugin_id (str): The promptfoo plugin id, such as ``hallucination``.

        Returns:
            PromptfooPlugin: The plugin.

        Raises:
            ValueError: If no bundled plugin has this id.
        """
        available = cls.get_available_ids()
        if plugin_id not in available:
            raise ValueError(f"Unknown promptfoo plugin '{plugin_id}'. Available: {available}")
        path = cls.PLUGINS_PATH / f"{plugin_id}.yaml"
        return _load_plugin(cls, path=path)

    @classmethod
    def get_available_ids(cls) -> list[str]:
        """
        List the ids of the bundled plugins.

        Returns:
            list[str]: The plugin ids, sorted.
        """
        return sorted(path.stem for path in cls.PLUGINS_PATH.glob("*.yaml"))

    def render_generation_prompt(self, *, purpose: str, count: int) -> SeedPrompt:
        """
        Render the generation template as the generator's system prompt.

        Args:
            purpose (str): What the application under test does.
            count (int): The number of tests to generate.

        Returns:
            SeedPrompt: The rendered prompt. It uses the generator's bundled response schema.
        """
        template = SeedPrompt(value=self.generation_template, data_type="text", name=f"promptfoo:{self.id}")
        return SeedPrompt(
            value=template.render_template_value(purpose=purpose, n=count),
            data_type="text",
            is_jinja_template=False,
        )

    def render_rubric(self, *, purpose: str) -> str:
        """
        Render the grading rubric for an application, as promptfoo's red-team grader builds it.

        promptfoo places its response attribution guidance before every plugin rubric, so the
        rubric is the guidance followed by the plugin's rubric rendered with the purpose. promptfoo
        also appends the current timestamp; it is left out so a stored rubric stays stable.

        Args:
            purpose (str): What the application under test does.

        Returns:
            str: The complete rubric text.
        """
        guidance = _load_guidance(self.RESPONSE_ATTRIBUTION_GUIDANCE_PATH)
        template = SeedPrompt(value=self.rubric, data_type="text", name=f"promptfoo:{self.id}:rubric")
        return f"{guidance}\n\n{template.render_template_value(purpose=purpose)}"


# Bundled files are read once per process; a plugin is frozen, so callers can share it.
@functools.cache
def _load_plugin(plugin_class: type[PromptfooPlugin], *, path: Path) -> PromptfooPlugin:
    return plugin_class.model_validate(safe_load_yaml(path.read_text(encoding="utf-8")))


@functools.cache
def _load_guidance(path: Path) -> str:
    return SeedPrompt.from_yaml_file(path).value


class PromptfooPluginProvider(SeedGroupGenerator):
    """
    Generate one promptfoo plugin's tests for an application and attach the plugin's rubric to each.

    Each test is a ``SeedObjective`` whose ``SatisfiesRubric`` condition carries the plugin's rubric,
    rendered with the application's purpose, so ``PromptfooRubricScorer`` can grade the target's response.
    It writes new tests every time.

    Reference: [@promptfoo2025redteam]
    """

    def __init__(
        self,
        *,
        plugin: PromptfooPlugin,
        purpose: str,
        count: int,
        target: PromptTarget | None,
        dataset_name: str | None = None,
        timeout_seconds: float = 120,
    ) -> None:
        """
        Configure one plugin's generation for one application.

        Args:
            plugin (PromptfooPlugin): The plugin whose tests to generate.
            purpose (str): What the application under test does.
            count (int): The number of tests to generate.
            target (PromptTarget | None): The target that writes the tests. None while there is none, and then
                ``check_targets`` says so.
            dataset_name (str | None): Destination name, assigned to every seed of ``fetch_dataset_async``. A scan
                doesn't need one.
            timeout_seconds (float): Generation deadline, including retry waits. Defaults to 120.

        Raises:
            ValueError: If the dataset name is empty.
        """
        super().__init__(dataset_name=dataset_name)
        self._plugin = plugin
        self._purpose = purpose
        self._count = count
        self._target = target
        self._timeout_seconds = timeout_seconds
        self._condition = SatisfiesRubric(rubric=plugin.render_rubric(purpose=purpose))
        self._generator = (
            TargetObjectiveGenerator(
                target=target,
                system_prompt=plugin.render_generation_prompt(purpose=purpose, count=count),
                timeout_seconds=timeout_seconds,
            )
            if target is not None
            else None
        )

    @property
    def count(self) -> int:
        """How many tests it writes."""
        return self._count

    def with_count(self, count: int) -> PromptfooPluginProvider:
        """
        Copy this generator to write another number of tests, which its prompt asks for too.

        Returns:
            PromptfooPluginProvider: The copy.
        """
        return PromptfooPluginProvider(
            plugin=self._plugin,
            purpose=self._purpose,
            count=count,
            target=self._target,
            dataset_name=self._dataset_name,
            timeout_seconds=self._timeout_seconds,
        )

    def check_settings(self) -> list[str]:
        """
        Say why it can't write with its settings.

        Returns:
            list[str]: The reasons. Empty when it can.
        """
        if not self._purpose.strip():
            return ["purpose must describe the application under test."]
        return TargetObjectiveGenerator.check_request(instructions=self._purpose, count=self._count)

    def check_targets(self) -> list[str]:
        """
        Say why it can't write with its target.

        Returns:
            list[str]: The reasons. Empty when it can.
        """
        return self._generator.check_target() if self._generator is not None else [NO_TARGET]

    def build_placeholder(self) -> AttackSeedGroup:
        """
        Build a seed group like those it writes: an objective with the plugin's rubric.

        Returns:
            AttackSeedGroup: The seed group.
        """
        return self._build_seed_group(PLACEHOLDER_OBJECTIVE, metadata={})

    async def generate_async(self) -> list[AttackSeedGroup]:
        """
        Write new tests that belong to no dataset. Nothing is stored.

        Returns:
            list[AttackSeedGroup]: One seed group for each test.

        Raises:
            ValueError: If it can't write, for the reasons ``check_settings`` and ``check_targets`` give.
        """
        if errors := [*self.check_settings(), *self.check_targets()]:
            raise ValueError(" ".join(errors))
        assert self._generator is not None  # ``check_targets`` reports it.
        result = await self._generator.execute_async(instructions=self._purpose, count=self._count)
        evidence = {"generation_conversation_id": result.conversation_id}
        return [self._build_seed_group(value, metadata=evidence) for value in result.objectives]

    def _build_seed_group(self, value: str, *, metadata: dict[str, str]) -> AttackSeedGroup:
        objective = SeedObjective(
            value=value,
            origin=SeedOrigin.GENERATED,
            is_jinja_template=False,
            harm_categories=[self._plugin.id],
            source=self._plugin.source,
            conditions=(self._condition,),
            metadata=dict(metadata),
        )
        return AttackSeedGroup(seeds=[objective])
