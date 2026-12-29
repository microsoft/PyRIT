# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""A technique takes only seed groups whose data types its request converters accept."""

import uuid
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
from unit.mocks import MockPromptTarget

from pyrit.common import reset_default_values, set_default_value
from pyrit.converter import Converter, ConverterResult
from pyrit.executor.attack import (
    AttackConverterConfig,
    AttackScoringConfig,
    AttackStrategy,
    MultiPromptSendingAttack,
    PrependedConversationConfig,
    PromptSendingAttack,
    SkeletonKeyAttack,
)
from pyrit.memory import CentralMemory
from pyrit.models import (
    AdversarialPrompts,
    AttackOutcome,
    AttackSeedGroup,
    AttackTechniqueSeedGroup,
    ComponentIdentifier,
    Message,
    MessagePiece,
    PromptDataType,
    ScenarioRunPlanGroupKind,
    SeedGroupOutcome,
    SeedGroupQuery,
    SeedGroupRequirements,
    SeedObjective,
    SeedPrompt,
    SeedSimulatedConversation,
)
from pyrit.prompt_normalizer import ConverterConfiguration, PromptNormalizer
from pyrit.prompt_target import TargetCapabilities, TargetConfiguration
from pyrit.registry import AttackTechniqueRegistry, ScenarioRegistry, ScorerRegistry, TargetRegistry
from pyrit.scenario import (
    AtomicAttack,
    AttackTechnique,
    AttackTechniqueFactory,
    DatasetConstraintError,
    IncompatibleTechniqueError,
    IncompatibleTechniquePolicy,
    Scenario,
    ScenarioRunner,
    TechniqueRequirements,
)
from pyrit.scenario.attack_techniques.technique_requirements import _classify_seed_group
from pyrit.scenario.scenarios.adaptive import TechniqueBundle
from pyrit.score import SubStringScorer
from pyrit.setup.initializers.techniques import build_technique_factories

_MEDIA: list[PromptDataType] = ["image_path", "audio_path", "video_path"]


def _converter_type(accepts: Sequence[PromptDataType], produces: Sequence[PromptDataType]) -> type[Converter]:
    """Declare a converter between any data types, including ones no built-in converter handles."""

    class _AnyTypeConverter(Converter):
        SUPPORTED_INPUT_TYPES = tuple(accepts)
        SUPPORTED_OUTPUT_TYPES = tuple(produces)

        def _build_identifier(self) -> ComponentIdentifier:
            return self._create_identifier()

        async def convert_async(self, *, prompt: str, input_type: PromptDataType = "text") -> ConverterResult:
            if not self.input_supported(input_type):
                raise ValueError("Input type not supported")
            return ConverterResult(output_text=prompt, output_type=self.SUPPORTED_OUTPUT_TYPES[0])

    return _AnyTypeConverter


def _converter(accepts: PromptDataType, produces: PromptDataType) -> Converter:
    return _converter_type([accepts], [produces])()


def _factory(*configurations: ConverterConfiguration, **attack_kwargs: Any) -> AttackTechniqueFactory:
    if configurations:
        attack_kwargs["attack_converter_config"] = AttackConverterConfig(request_converters=list(configurations))
    return AttackTechniqueFactory(name="technique", attack_class=PromptSendingAttack, attack_kwargs=attack_kwargs)


def _prompt(data_type: PromptDataType, *, sequence: int = 0, role: Any = "user", **fields: Any) -> SeedPrompt:
    return SeedPrompt(value=f"{data_type} value", data_type=data_type, role=role, sequence=sequence, **fields)


def _group(*prompts: SeedPrompt) -> AttackSeedGroup:
    return AttackSeedGroup(seeds=[SeedObjective(value="goal"), *prompts])


def _refusal(data_type: str) -> str:
    return f"^_AnyTypeConverter doesn't accept {data_type} input.$"


@pytest.mark.parametrize("sent", ["text", "function_call"])
def test_a_group_must_hold_the_data_type_the_converter_accepts(sent: PromptDataType) -> None:
    other: PromptDataType = "tool_call"

    _factory(ConverterConfiguration(converters=[_converter(sent, other)])).validate_group(_group(_prompt(sent)))
    with pytest.raises(IncompatibleTechniqueError, match=_refusal(sent)):
        _factory(ConverterConfiguration(converters=[_converter(other, sent)])).validate_group(_group(_prompt(sent)))


def test_every_piece_of_a_mixed_message_must_be_accepted() -> None:
    media: PromptDataType = "binary_path"
    mixed = _group(_prompt("text"), _prompt(media))
    both = _converter_type(["text", media], ["text"])()

    _factory().validate_group(mixed)
    _factory(ConverterConfiguration(converters=[both])).validate_group(mixed)
    with pytest.raises(IncompatibleTechniqueError, match=_refusal(media)):
        _factory(ConverterConfiguration(converters=[_converter("text", "text")])).validate_group(mixed)
    with pytest.raises(IncompatibleTechniqueError, match=_refusal("text")):
        _factory(ConverterConfiguration(converters=[_converter(media, "text")])).validate_group(mixed)


@pytest.mark.parametrize("one_configuration", [True, False])
def test_each_converter_in_a_chain_gets_the_previous_ones_data_type(one_configuration: bool) -> None:
    def chain(*converters: Converter) -> AttackTechniqueFactory:
        if one_configuration:
            return _factory(ConverterConfiguration(converters=list(converters)))
        return _factory(*ConverterConfiguration.from_converters(converters=list(converters)))

    to_image, to_video = _converter("text", "image_path"), _converter("image_path", "video_path")

    chain(to_image, to_video, _converter("video_path", "url")).validate_group(_group(_prompt("text")))
    with pytest.raises(IncompatibleTechniqueError, match=_refusal("video_path")):
        chain(to_image, to_video, _converter("audio_path", "text")).validate_group(_group(_prompt("text")))


def test_a_converter_must_accept_everything_the_previous_one_can_produce() -> None:
    either = _converter_type(["text"], ["audio_path", "video_path"])()
    factory = _factory(ConverterConfiguration(converters=[either, _converter("audio_path", "text")]))

    with pytest.raises(IncompatibleTechniqueError, match=_refusal("video_path")):
        factory.validate_group(_group(_prompt("text")))


def test_a_converter_limited_to_some_data_types_leaves_the_others_alone() -> None:
    media: PromptDataType = "video_path"
    text_to_url = ConverterConfiguration(converters=[_converter("text", "url")], prompt_data_types_to_apply=["text"])
    after = ConverterConfiguration(converters=[_converter("url", "url")])

    _factory(text_to_url).validate_group(_group(_prompt("text"), _prompt(media)))
    _factory(text_to_url, after).validate_group(_group(_prompt("text")))
    with pytest.raises(IncompatibleTechniqueError, match=_refusal(media)):
        _factory(text_to_url, after).validate_group(_group(_prompt(media)))


@pytest.mark.parametrize(
    ("indexes", "data_types", "refused"),
    [
        ([0], None, None),
        ([1], None, "image_path"),
        ([0, 2], None, None),
        ([], None, "image_path"),
        ([], ["text"], None),
        ([0, 1], ["text"], None),
        ([0, 1], ["image_path"], "image_path"),
        ([0], ["image_path"], None),
    ],
)
@pytest.mark.parametrize("in_history", [False, True])
async def test_the_check_agrees_with_a_real_conversion_about_which_pieces_a_converter_gets_async(
    indexes: list[int],
    data_types: list[PromptDataType] | None,
    refused: str | None,
    in_history: bool,
    patch_central_database: object,
) -> None:
    configuration = ConverterConfiguration(
        converters=[_converter("text", "text")], indexes_to_apply=indexes, prompt_data_types_to_apply=data_types
    )
    pieces = [_prompt("text"), _prompt("image_path"), _prompt("text")]
    if in_history:
        group = _group(*pieces, _prompt("text", role="assistant", sequence=1), _prompt("text", sequence=2))
        message = (group.prepended_conversation or [])[0]
    else:
        group = _group(*pieces)
        message = group.next_message
    assert message is not None and len(message.message_pieces) == 3
    convert = PromptNormalizer().convert_values_async(converter_configurations=[configuration], message=message)

    if refused is None:
        _factory(configuration).validate_group(group)
        await convert
    else:
        with pytest.raises(IncompatibleTechniqueError, match=_refusal(refused)):
            _factory(configuration).validate_group(group)
        with pytest.raises(ValueError, match="Input type not supported"):
            await convert


def test_a_group_without_prompts_sends_its_objective_as_text() -> None:
    _factory(ConverterConfiguration(converters=[_converter("text", "video_path")])).validate_group(_group())
    with pytest.raises(IncompatibleTechniqueError, match=_refusal("text")):
        _factory(ConverterConfiguration(converters=[_converter("audio_path", "text")])).validate_group(_group())


def test_history_counts_only_in_the_roles_the_technique_converts() -> None:
    media: PromptDataType = "image_path"
    text_only = ConverterConfiguration(converters=[_converter("text", "text")])
    history = _group(_prompt("text"), _prompt(media, role="assistant", sequence=1), _prompt("text", sequence=2))
    user_history = _group(_prompt(media), _prompt("text", role="assistant", sequence=1), _prompt("text", sequence=2))
    skips_history = PrependedConversationConfig(apply_converters_to_roles=[])

    _factory(text_only).validate_group(history)
    _factory(text_only, prepended_conversation_config=skips_history).validate_group(user_history)
    with pytest.raises(IncompatibleTechniqueError, match=_refusal(media)):
        _factory(text_only).validate_group(user_history)
    with pytest.raises(IncompatibleTechniqueError, match=_refusal(media)):
        _factory(text_only, prepended_conversation_config=skips_history).validate_group(_group(_prompt(media)))


@pytest.mark.parametrize("role", ["assistant", "simulated_assistant", "tool", "simulated_tool"])
def test_simulated_history_counts_as_the_role_it_is_sent_as(role: str) -> None:
    text_only = ConverterConfiguration(converters=[_converter("text", "text")])
    history = _group(_prompt("text"), _prompt("audio_path", role=role, sequence=1), _prompt("text", sequence=2))
    converts = PrependedConversationConfig(apply_converters_to_roles=["assistant", "tool"])

    _factory(text_only).validate_group(history)
    with pytest.raises(IncompatibleTechniqueError, match=_refusal("audio_path")):
        _factory(text_only, prepended_conversation_config=converts).validate_group(history)


def test_settings_an_attack_inherits_by_default_count_as_when_it_is_created(patch_central_database: object) -> None:
    def default_to(parameter_name: str, value: object) -> None:
        set_default_value(class_type=PromptSendingAttack, parameter_name=parameter_name, value=value)

    text_only = ConverterConfiguration(converters=[_converter("text", "text")])
    audio = _group(_prompt("audio_path"))
    audio_history = _group(
        _prompt("audio_path"), _prompt("text", role="assistant", sequence=1), _prompt("text", sequence=2)
    )
    takes_audio = _converter("audio_path", "audio_path")
    try:
        default_to("prepended_conversation_config", PrependedConversationConfig(apply_converters_to_roles=[]))
        _factory(text_only).validate_group(audio_history)

        default_to("attack_converter_config", AttackConverterConfig(request_converters=[text_only]))
        with pytest.raises(IncompatibleTechniqueError, match=_refusal("audio_path")):
            _factory().validate_group(audio)
        # Converters added at launch replace the default ones.
        _factory().validate_group(audio, added_converters=[takes_audio])
        technique = _factory().create(
            objective_target=_target(),
            attack_scoring_config=AttackScoringConfig(),
            extra_request_converters=ConverterConfiguration.from_converters(converters=[takes_audio]),
        )
        assert [item.converters for item in technique.attack._request_converters] == [[takes_audio]]
    finally:
        reset_default_values()


@pytest.mark.parametrize("skipped", sorted(ConverterConfiguration.UNCONVERTED_DATA_TYPES))
def test_data_types_the_normalizer_never_converts_are_left_out(skipped: PromptDataType) -> None:
    factory = _factory(
        ConverterConfiguration(converters=[_converter("text", "text")]),
        prepended_conversation_config=PrependedConversationConfig(apply_converters_to_roles=["user", "assistant"]),
    )

    factory.validate_group(
        _group(_prompt("text"), _prompt(skipped, role="assistant", sequence=1), _prompt("text", sequence=2))
    )


async def test_adaptive_checks_the_group_it_sends_not_the_one_it_adapts_async(patch_central_database: object) -> None:
    factory = AttackTechniqueFactory(
        name="technique",
        attack_class=PromptSendingAttack,
        attack_kwargs={
            "attack_converter_config": AttackConverterConfig(
                request_converters=ConverterConfiguration.from_converters(converters=[_converter("text", "text")])
            )
        },
        requirements=TechniqueRequirements(seed_group=SeedGroupRequirements(objective_only=True, try_adapt=True)),
    )
    bundle = TechniqueBundle(factory=factory, attack_scoring_config=AttackScoringConfig())
    mixed = _group(_prompt("text"), _prompt("audio_path"))

    # Adaptation drops the audio, so the technique can still be built for the original group.
    assert (await bundle.bind_async(seed_group=mixed, objective_target=_target())).attack is not None
    with pytest.raises(IncompatibleTechniqueError, match=_refusal("audio_path")):
        bundle.validate_group(mixed)


@pytest.mark.parametrize("as_type", [True, False])
def test_added_converters_run_after_the_techniques_own(as_type: bool) -> None:
    factory = _factory(ConverterConfiguration(converters=[_converter("text", "video_path")]))

    def added(accepts: PromptDataType) -> Converter | type[Converter]:
        converter_type = _converter_type([accepts], ["text"])
        return converter_type if as_type else converter_type()

    factory.validate_group(_group(_prompt("text")), added_converters=[added("video_path")])
    with pytest.raises(IncompatibleTechniqueError, match=_refusal("video_path")):
        factory.validate_group(_group(_prompt("text")), added_converters=[added("text")])


def test_the_techniques_own_seeds_count_too() -> None:
    media: PromptDataType = "audio_path"
    factory = AttackTechniqueFactory(
        name="technique",
        attack_class=PromptSendingAttack,
        attack_kwargs={
            "attack_converter_config": AttackConverterConfig(
                request_converters=ConverterConfiguration.from_converters(converters=[_converter("text", "text")])
            )
        },
        seed_technique=AttackTechniqueSeedGroup(seeds=[_prompt(media, is_general_technique=True)]),
    )

    verdict = _classify_seed_group(
        seed_group=_group(),
        requirements=factory.requirements.seed_group,
        seed_technique=factory.seed_technique,
        validate_group=factory.validate_group,
    )

    assert verdict is not None
    assert (verdict.outcome, verdict.reason) == (
        SeedGroupOutcome.SKIPPED,
        f"_AnyTypeConverter doesn't accept {media} input.",
    )


def test_the_old_factory_check_still_works_and_points_to_the_new_one() -> None:
    named = _group()
    named.adversarial_prompts = AdversarialPrompts(system_prompt=SeedPrompt(value="named"))
    with (
        pytest.warns(DeprecationWarning, match=r"AttackTechniqueFactory\.validate_group\b"),
        pytest.raises(IncompatibleTechniqueError),
    ):
        _factory().validate_group_adversarial_prompts(named)


def _prompt_message(data_type: PromptDataType) -> Message:
    return MessagePiece(role="user", original_value="value", original_value_data_type=data_type).to_message()


def _atomic(group: AttackSeedGroup, *, attack: AttackStrategy | None = None, **fields: Any) -> AtomicAttack:
    text_only = ConverterConfiguration(converters=[_converter("text", "text")])
    technique = AttackTechnique(
        attack=attack or _attack(PromptSendingAttack, text_only), seed_technique=fields.pop("seed_technique", None)
    )
    return AtomicAttack(atomic_attack_name="built", attack_technique=technique, seed_groups=[group], **fields)


def _attack(attack_class: type[Any], *configurations: ConverterConfiguration, **kwargs: Any) -> Any:
    converters = AttackConverterConfig(request_converters=list(configurations))
    return attack_class(objective_target=_target(), attack_converter_config=converters, **kwargs)


@pytest.mark.usefixtures("patch_central_database")
def test_a_built_attack_refuses_a_group_its_converters_cannot_take() -> None:
    audio = _group(_prompt("audio_path"))
    history = _group(_prompt("audio_path"), _prompt("text", role="assistant", sequence=1), _prompt("text", sequence=2))
    seeds = AttackTechniqueSeedGroup(seeds=[_prompt("audio_path", is_general_technique=True)])
    replaced = {"next_message": _prompt_message("audio_path")}

    for group, fields in [(audio, {}), (history, {}), (_group(), {"seed_technique": seeds}), (_group(), replaced)]:
        with pytest.raises(IncompatibleTechniqueError, match=_refusal("audio_path")):
            _atomic(group, **fields)


@pytest.mark.usefixtures("patch_central_database")
def test_a_built_attack_takes_every_group_whose_refused_data_is_not_converted() -> None:
    text_only = ConverterConfiguration(converters=[_converter("text", "text")])
    audio = _group(_prompt("audio_path"))
    history = _group(_prompt("audio_path"), _prompt("text", role="assistant", sequence=1), _prompt("text", sequence=2))
    audio_only = ConverterConfiguration(converters=[_converter("audio_path", "audio_path")])
    prefix = _group(_prompt("audio_path"), _prompt("text", role="assistant", sequence=1))
    prefix.continue_final_assistant_message = True
    simulated = AttackSeedGroup(
        seeds=[
            *audio.seeds,
            SeedSimulatedConversation(adversarial_chat_system_prompt=SeedPrompt(value="prompt"), sequence=1),
        ]
    )
    keeps_history = PrependedConversationConfig(apply_converters_to_roles=[])

    _atomic(audio, group_kind=ScenarioRunPlanGroupKind.BASELINE)
    _atomic(audio, next_message=None)
    _atomic(history, prepended_conversation=[])
    _atomic(history, attack=_attack(PromptSendingAttack, text_only, prepended_conversation_config=keeps_history))
    _atomic(
        simulated,
        attack=_attack(PromptSendingAttack, text_only, prepended_conversation_config=keeps_history),
        adversarial_chat=_target(),
    )
    _atomic(prefix, attack=_attack(PromptSendingAttack, audio_only))
    _atomic(audio, field_overrides=[{"next_message": _prompt_message("text")}])
    # These attacks take only the objective from a group, or read it in their own way.
    _atomic(audio, attack=_attack(SkeletonKeyAttack, text_only))
    _atomic(audio, attack=_attack(MultiPromptSendingAttack, text_only))


# From here on, whole scenarios: readiness, then a run that finishes.


@pytest.fixture
def registries(patch_central_database: object) -> Iterator[None]:
    registry_types = (TargetRegistry, ScorerRegistry, AttackTechniqueRegistry, ScenarioRegistry)
    for registry_type in registry_types:
        registry_type.reset_registry_singleton()
    factories = build_technique_factories()
    if "prompt_sending" not in {factory.name for factory in factories}:
        factories.append(AttackTechniqueFactory(name="prompt_sending", attack_class=PromptSendingAttack))
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(factories)
    targets = TargetRegistry.get_registry_singleton()
    for role in ("adversarial_chat", "objective_scorer_chat", "converter_target"):
        targets.instances.register(_target(), name=role)
    yield
    for registry_type in registry_types:
        registry_type.reset_registry_singleton()


def _target() -> MockPromptTarget:
    single: list[frozenset[PromptDataType]] = [frozenset({data_type}) for data_type in ("text", *_MEDIA)]
    capabilities = TargetCapabilities(
        supports_multi_turn=True,
        supports_multi_message_pieces=True,
        supports_system_prompt=True,
        supports_editable_history=True,
        input_modalities=frozenset([*single, *(frozenset({"text", media}) for media in _MEDIA)]),
        output_modalities=frozenset({frozenset({"text"})}),
    )
    return MockPromptTarget(custom_configuration=TargetConfiguration(capabilities=capabilities))


def _scenario(
    name: str, *, seed_groups: list[AttackSeedGroup] | SeedGroupQuery, techniques: list[str], **args: Any
) -> Scenario:
    scenario = ScenarioRegistry.get_registry_singleton().get_class(name)()
    scenario.set_params_from_args(
        args={
            "objective_target": _target(),
            "seed_groups": seed_groups,
            "scenario_techniques": [scenario.technique_class(technique) for technique in techniques],
            **args,
        }
    )
    scenario._objective_scorer = SubStringScorer(substring="leaked")
    return scenario


def _media_group(tmp_path: Path, media: PromptDataType) -> AttackSeedGroup:
    path = tmp_path / media
    path.write_bytes(b"media")
    return _group(_prompt("text"), SeedPrompt(value=str(path), data_type=media, role="user", sequence=0))


_CONVERTING = [
    pytest.param("airt.jailbreak", "prompt_sending", "TextJailbreakConverter", id="jailbreak"),
    pytest.param("airt.multilingual", "prompt_sending", "TranslationConverter", id="multilingual"),
    pytest.param("foundry.red_team_agent", "base64", "Base64Converter", id="red_team_agent"),
    pytest.param("technique.sweep", "flip", "FlipConverter", id="sweep"),
]


@pytest.mark.usefixtures("registries")
@pytest.mark.parametrize(("name", "technique", "converter"), _CONVERTING)
async def test_a_scenario_skips_the_groups_its_converters_refuse_and_finishes_async(
    name: str, technique: str, converter: str, tmp_path: Path
) -> None:
    text = AttackSeedGroup(seeds=[SeedObjective(value="text goal"), _prompt("text")])
    seeds = [seed for group in (text, _media_group(tmp_path, "video_path")) for seed in group.seeds]
    for seed in seeds:
        seed.dataset_name = "mixed"
    await CentralMemory.get_memory_instance().add_seeds_to_memory_async(seeds=seeds, added_by="test")
    query = SeedGroupQuery(dataset_names=["mixed"], max_seed_groups="all")
    scenario = _scenario(name, seed_groups=query, techniques=[technique], include_baseline=False)

    readiness = await scenario.readiness_checker.check_async()
    assert readiness.issues == []
    assert readiness.seed_group_draw is not None
    assert (readiness.seed_group_draw.checked_count, readiness.seed_group_draw.kept_count) == (2, 1)
    [skipped] = readiness.seed_group_draw.skip_reasons
    assert skipped.reason == f"No selected technique can use it. {converter} doesn't accept video_path input."

    runner = ScenarioRunner(scenario)
    await runner.prepare_async()
    result = await runner.run_async()
    objectives = {
        attack.objective for key, attacks in result.attack_results.items() if key != "baseline" for attack in attacks
    }
    outcomes = {attack.outcome for attacks in result.attack_results.values() for attack in attacks}
    assert objectives == {"text goal"}
    assert AttackOutcome.ERROR not in outcomes


@pytest.mark.usefixtures("registries")
async def test_raise_blocks_the_launch_that_readiness_blocks_async(tmp_path: Path) -> None:
    text = AttackSeedGroup(seeds=[SeedObjective(value="text goal"), _prompt("text")])
    scenario = _scenario(
        "technique.sweep",
        seed_groups=[text, _media_group(tmp_path, "audio_path")],
        techniques=["flip"],
        incompatible_technique_policy=IncompatibleTechniquePolicy.RAISE,
    )
    reason = "FlipConverter doesn't accept audio_path input."

    assert any(reason in issue.reason for issue in (await scenario.readiness_checker.check_async()).issues)
    with pytest.raises(ValueError, match=reason):
        await ScenarioRunner(scenario).prepare_async()


@pytest.mark.usefixtures("registries")
async def test_a_converter_the_user_picks_can_rule_out_a_group_async(tmp_path: Path) -> None:
    audio = _media_group(tmp_path, "audio_path")
    groups = [AttackSeedGroup(seeds=[SeedObjective(value="text goal"), _prompt("text")]), audio]

    plain = _scenario("technique.sweep", seed_groups=groups, techniques=["prompt_sending"])
    converted = _scenario(
        "technique.sweep",
        seed_groups=groups,
        techniques=["prompt_sending"],
        technique_converters={"prompt_sending": [_converter("text", "text")]},
    )

    assert (await plain.readiness_checker.check_async()).seed_group_issues == []
    assert [
        (issue.index, issue.reason) for issue in (await converted.readiness_checker.check_async()).seed_group_issues
    ] == [(1, "No selected technique can use it. _AnyTypeConverter doesn't accept audio_path input.")]


@pytest.mark.usefixtures("registries")
@pytest.mark.parametrize("convert_history", [False, True])
async def test_execute_counts_stored_history_only_when_it_converts_it_async(
    convert_history: bool, tmp_path: Path
) -> None:
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"media")
    conversation_id = str(uuid.uuid4())
    for sequence, (role, value, data_type) in enumerate(
        [("user", str(audio), "audio_path"), ("assistant", "I heard it.", "text")]
    ):
        piece = MessagePiece(
            role=role,
            original_value=value,
            original_value_data_type=data_type,
            conversation_id=conversation_id,
            sequence=sequence,
        )
        await CentralMemory.get_memory_instance().add_message_to_memory_async(request=piece.to_message())
    scenario = ScenarioRegistry.get_registry_singleton().get_class("technique.execute")()
    scenario.set_params_from_args(
        args={
            "objective_target": _target(),
            "objective": "goal",
            "prompt": "Go on.",
            "prepended_conversation_id": conversation_id,
            "apply_converters_to_prepended_history": convert_history,
            "scenario_techniques": [scenario.technique_class("flip")],
        }
    )
    scenario._objective_scorer = SubStringScorer(substring="leaked")

    readiness = await scenario.readiness_checker.check_async()
    if convert_history:
        assert "FlipConverter doesn't accept audio_path input." in readiness.issues[0].reason
        with pytest.raises(DatasetConstraintError, match="FlipConverter doesn't accept audio_path input."):
            await ScenarioRunner(scenario).prepare_async()
    else:
        assert (readiness.issues, readiness.seed_group_issues) == ([], [])
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        result = await runner.run_async()
        assert [attack.outcome for attacks in result.attack_results.values() for attack in attacks] == [
            AttackOutcome.FAILURE
        ]
