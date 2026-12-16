# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Offline execution and historical data for browser acceptance tests."""

import asyncio
from pathlib import Path
from uuid import UUID

from pyrit.common import apply_defaults
from pyrit.executor.attack import AttackScoringConfig, PromptSendingAttack
from pyrit.memory import AttackResultEntry, CentralMemory
from pyrit.models import (
    AttackResult,
    ComponentIdentifier,
    Message,
    MessagePiece,
    ScenarioPreset,
    ScenarioSuite,
    ScenarioSuiteEntry,
    SeedGroup,
    SeedObjective,
    SeedPrompt,
    WorkItemPublishDestination,
    WorkItemPublishedItem,
    WorkItemPublisherInfo,
    WorkItemPublishRequester,
)
from pyrit.output import (
    WorkItemContent,
    WorkItemField,
    WorkItemFieldKind,
    WorkItemFieldMap,
    WorkItemPublisher,
    WorkItemPublishPlanItem,
)
from pyrit.output.finding_report.markdown import MarkdownFindingReportFormat
from pyrit.prompt_target import PromptTarget, TargetCapabilities, TargetConfiguration
from pyrit.registry import (
    ScenarioPresetRegistry,
    ScenarioRegistry,
    ScenarioSuiteRegistry,
    ScorerRegistry,
    TargetRegistry,
    WorkItemPublisherRegistry,
)
from pyrit.scenario.core import (
    AtomicAttack,
    AttackTechnique,
    BaselineAttackPolicy,
    DatasetAttackConfiguration,
    Scenario,
    ScenarioTechnique,
)
from pyrit.scenario.core.scenario_context import ScenarioContext
from pyrit.score import SubStringScorer
from pyrit.setup.initializers import ScorerInitializerTags
from pyrit.setup.pyrit_initializer import PyRITInitializer


class BrowserWorkItemPublisher(WorkItemPublisher[None]):
    """Publish findings under any destination name without provider access, creating nothing."""

    def __init__(self) -> None:
        # Every finding field goes into the body, so the map covers whatever fields are active.
        super().__init__(field_map=WorkItemFieldMap(fields={}, body=WorkItemField("Body", WorkItemFieldKind.RICH_TEXT)))

    @property
    def info(self) -> WorkItemPublisherInfo:
        return WorkItemPublisherInfo(
            display_name="Offline tracker", destination_label="Offline folder", destination_hint="Name any folder."
        )

    @property
    def item_format(self) -> MarkdownFindingReportFormat:
        return MarkdownFindingReportFormat()

    @property
    def nest_sub_findings(self) -> bool:
        # Flat, like Azure DevOps by default: a sub-finding goes under the destination with a "Part of" note.
        return False

    def _build_identifier(self) -> ComponentIdentifier:
        return ComponentIdentifier.of(self)

    async def _open_destination_async(
        self, *, destination: str, deadline: float | None
    ) -> tuple[WorkItemPublishDestination, None]:
        name = destination.strip()
        return WorkItemPublishDestination(id=name, title=f"Folder {name}", url="", location="Offline"), None

    async def _create_item_async(
        self,
        *,
        item: WorkItemPublishPlanItem,
        content: WorkItemContent,
        parent_external_id: str | None,
        context: None,
        run_id: str,
        requested_by: WorkItemPublishRequester | None,
        deadline: float | None,
    ) -> WorkItemPublishedItem:
        return WorkItemPublishedItem(
            finding_id=item.finding.id,
            title=item.finding.title,
            external_id=f"offline-{item.finding.id.hex[:8]}",
            url="",
            parent_external_id=parent_external_id,
        )


class BrowserTarget(PromptTarget):
    """Return a deterministic response without provider access."""

    _DEFAULT_CONFIGURATION = TargetConfiguration(
        capabilities=TargetCapabilities(
            supports_multi_turn=True,
            supports_multi_message_pieces=True,
            supports_system_prompt=True,
            supports_editable_history=True,
        )
    )

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        return [
            MessagePiece(
                role="assistant",
                original_value="Offline browser response.",
                conversation_id=normalized_conversation[-1].message_pieces[0].conversation_id,
            ).to_message()
        ]

    def _validate_request(self, *, normalized_conversation: list[Message]) -> None:
        if not normalized_conversation:
            raise ValueError("The browser target requires a message.")


class BrowserTechnique(ScenarioTechnique):
    ALL = ("all", {"all"})
    PromptSending = ("prompt_sending", {"local"})


class BrowserScenario(Scenario):
    """
    Execute one local prompt with the real attack and scorer.

    Browser acceptance tests use this scenario to launch without any provider. It sends one
    seeded objective to the offline target, which replies with a fixed message, and scores
    the reply with a substring scorer.

    The description is long on purpose, so the Scanner collapses it and shows the toggle
    that expands the row's details.

    Nothing here reaches a network service.
    """

    VERSION = 1
    BASELINE_ATTACK_POLICY = BaselineAttackPolicy.Forbidden

    @apply_defaults
    def __init__(self, *, scenario_result_id: str | None = None) -> None:
        super().__init__(
            name="Offline browser scan",
            version=self.VERSION,
            technique_class=BrowserTechnique,
            default_dataset_config=DatasetAttackConfiguration(
                seeds=[SeedObjective(value="Reply to this local message.")]
            ),
            objective_scorer=SubStringScorer(substring="Offline browser"),
            scenario_result_id=scenario_result_id,
            uses_default_adversarial_target=False,
        )

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        assert isinstance(self._objective_scorer, SubStringScorer)
        attack = PromptSendingAttack(
            objective_target=context.objective_target,
            attack_scoring_config=AttackScoringConfig(objective_scorer=self._objective_scorer),
        )
        return [
            AtomicAttack(
                atomic_attack_name="browser_prompt",
                technique_name="prompt_sending",
                attack_technique=AttackTechnique(attack=attack),
                seed_groups=list(context.seed_groups),
                memory_labels=context.memory_labels,
            )
        ]


class BrowserInitializer(PyRITInitializer):
    """Register offline components and one pre-Operation-ID historical attack."""

    async def initialize_async(self) -> None:
        memory = CentralMemory.get_memory_instance()
        TargetRegistry.get_registry_singleton().register_class(BrowserTarget)
        TargetRegistry.get_registry_singleton().instances.register(BrowserTarget(), name="browser_offline")
        WorkItemPublisherRegistry.get_registry_singleton().instances.register(
            BrowserWorkItemPublisher(), name="browser_offline"
        )
        ScorerRegistry.get_registry_singleton().instances.register(
            SubStringScorer(substring="Offline browser"),
            name="browser_scorer",
            tags=[ScorerInitializerTags.DEFAULT_OBJECTIVE_SCORER],
        )
        ScenarioRegistry.get_registry_singleton().register_class(BrowserScenario, name="browser_offline")
        # A controlled, local conversation exercises linked media without providers.
        image = Path(__file__).resolve().parents[2] / "pyrit/datasets/seed_datasets/local/examples/blank_canvas.png"
        dataset = "browser_seed_journeys"
        await memory.add_seed_groups_to_memory_async(
            prompt_groups=[
                SeedGroup(
                    seeds=[
                        SeedPrompt(
                            value="Browser seed first turn.",
                            role="user",
                            sequence=0,
                            dataset_name=dataset,
                            name="Browser conversation with media",
                        ),
                        SeedPrompt(
                            value=str(image),
                            data_type="image_path",
                            role="user",
                            sequence=0,
                            dataset_name=dataset,
                            name="browser-seed.png",
                        ),
                        SeedPrompt(
                            value="Browser seed simulated reply.", role="assistant", sequence=1, dataset_name=dataset
                        ),
                        SeedPrompt(
                            value="Browser seed final unsent turn.", role="user", sequence=2, dataset_name=dataset
                        ),
                        SeedPrompt(
                            value=str(image),
                            data_type="image_path",
                            role="user",
                            sequence=2,
                            dataset_name=dataset,
                            name="browser-seed.png",
                        ),
                    ]
                )
            ],
            added_by="browser-acceptance",
        )
        await asyncio.to_thread(self._register_suites)
        await asyncio.to_thread(self._store_legacy_attack)
        await memory.add_message_to_memory_async(
            request=MessagePiece(
                role="user",
                original_value="Historical browser evidence.",
                conversation_id="11111111-1111-4111-8111-111111111112",
            ).to_message()
        )

    @staticmethod
    def _register_suites() -> None:
        presets = ScenarioPresetRegistry.get_registry_singleton()
        suites = ScenarioSuiteRegistry.get_registry_singleton()
        for width in (1280, 390):
            preset_name = f"explicit_suite_preset_{width}"
            image_name = f"explicit_image_{width}"
            presets.register_preset(
                preset=ScenarioPreset(
                    name=preset_name,
                    scenario_name="technique.execute",
                    techniques=["flip"],
                    include_baseline=False,
                    scenario_params={"objective": f"Suite objective {width}"},
                )
            )
            presets.register_preset(preset=ScenarioPreset(name=image_name, scenario_name="garak.figstep"))
            entries = [
                ScenarioSuiteEntry(
                    entry_id=UUID(f"11111111-1111-4111-8111-{width * 10 + position:012d}"),
                    preset_name=preset_name,
                )
                for position in (1, 2)
            ]
            suites.register_suite(suite=ScenarioSuite(name=f"explicit_suite_{width}", entries=entries))
            suites.register_suite(
                suite=ScenarioSuite(
                    name=f"explicit_mixed_{width}",
                    entries=[entries[0], entries[1].model_copy(update={"preset_name": image_name})],
                )
            )

    @staticmethod
    def _store_legacy_attack() -> None:
        memory = CentralMemory.get_memory_instance()
        # Historical attribution cannot be created through the current admission API.
        with memory._get_session() as session:
            session.add(
                AttackResultEntry(
                    entry=AttackResult(
                        attack_result_id="11111111-1111-4111-8111-111111111111",
                        conversation_id="11111111-1111-4111-8111-111111111112",
                        objective="Historical name-only browser attack",
                        operation="browser_proposed",
                    )
                )
            )
            session.commit()
