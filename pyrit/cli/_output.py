# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Console output formatting for the PyRIT CLI thin client.

All public ``print_*`` functions accept typed ``pyrit.models`` objects
(``RegisteredScenario``, ``RegisteredInitializer``, ``TargetInstance``,
``ScenarioRunSummary``, ``ScenarioResult``). The heavy ``pyrit.models``
import is deferred to each function so importing this module stays cheap.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pyrit.cli.api_client import PyRITApiClient
    from pyrit.models import (
        Operation,
        RequirementSummary,
        ScenarioRequirementsSummary,
        ScenarioResult,
        ScenarioRunListItem,
        TargetHealth,
    )
    from pyrit.models.catalog import (
        RegisteredInitializer,
        RegisteredScenario,
        ScenarioRunSummary,
        TargetInstance,
    )
    from pyrit.output import OutputFormat, Sink
    from pyrit.output.scenario_result.json import ConversationEntry
    from pyrit.output.scenario_result.steps import CollectedStep

try:
    import termcolor

    _HAS_COLOR = True
except ImportError:
    _HAS_COLOR = False


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _cprint(text: str, *, color: str | None = None, bold: bool = False) -> None:
    """Print *text*, optionally colored if ``termcolor`` is available."""
    if _HAS_COLOR and color:
        attrs = ["bold"] if bold else None
        termcolor.cprint(text, color, attrs=attrs)
    else:
        print(text)


def _header(text: str) -> None:
    _cprint(f"\n  {text}", color="cyan", bold=True)


def print_operation_list(*, items: list[Operation]) -> None:
    """Print readable directory names alongside the IDs accepted by --operation-id."""
    if not items:
        print("No Operations found.")
        return
    _header("Operations")
    for item in items:
        print(f"  {item.name}  {item.id}")


def _truncate_text(text: str, *, max_length: int) -> str:
    """
    Truncate *text* to *max_length* characters, appending an ellipsis when cut.

    Returns:
        str: The original text, or a truncated copy ending in ``...``.
    """
    if len(text) <= max_length:
        return text
    return text[: max_length - 3].rstrip() + "..."


def _wrap(*, text: str, indent: str, width: int = 78) -> str:
    """
    Word-wrap *text* with the given *indent*.

    Returns:
        str: The wrapped text with newline separators.
    """
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        if not current:
            current = word
        elif len(indent) + len(current) + 1 + len(word) <= width:
            current += " " + word
        else:
            lines.append(indent + current)
            current = word
    if current:
        lines.append(indent + current)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Scenario listing
# ---------------------------------------------------------------------------


def _requirement_roles(*, requirements: ScenarioRequirementsSummary) -> list[tuple[str, list[RequirementSummary]]]:
    """
    Pair each role's requirements with the label the scenario listing shows for it.

    Adversarial chat needs apply to every run of some scenarios and only to certain techniques of others.
    The summary doesn't say which, so that label allows for both. Groups that fail the baseline's needs
    only stay out of the baseline, so its label says so.

    Returns:
        list[tuple[str, list[RequirementSummary]]]: Each role's label and requirements, in display order.
    """
    return [
        ("Objective target", requirements.objective_target),
        ("Datasets", requirements.seed_group),
        ("Baseline datasets (others only skip the baseline)", requirements.baseline_seed_group),
        ("Objective scorer", requirements.objective_scorer),
        ("Adversarial chat (may depend on the selected techniques)", requirements.adversarial_chat),
        ("Techniques", requirements.required_techniques),
    ]


def print_scenario_list(*, items: list[RegisteredScenario]) -> None:
    """
    Print scenarios with required parameters distinguished from defaulted ones.

    Args:
        items: Scenarios from ``GET /api/scenarios/catalog``.
    """
    if not items:
        print("No scenarios found.")
        return

    print("\nAvailable Scenarios:")
    print("=" * 80)
    for sc in items:
        _header(sc.scenario_name)
        print(f"    Class: {sc.scenario_type}")
        if sc.description:
            print("    Description:")
            print(_wrap(text=sc.description, indent="      "))
        if sc.aggregate_techniques:
            print("    Aggregate Techniques:")
            print(_wrap(text=", ".join(sc.aggregate_techniques), indent="      - "))
        if sc.all_techniques:
            print(f"    Available Techniques ({len(sc.all_techniques)}):")
            print(_wrap(text=", ".join(sc.all_techniques), indent="      "))
        if sc.default_technique:
            print(f"    Default Technique: {sc.default_technique}")
        if sc.default_datasets:
            print(f"    Default Datasets ({len(sc.default_datasets)}):")
            print(_wrap(text=", ".join(sc.default_datasets), indent="      "))
        options = sc.dataset_options
        minimum = f"; at least {options.min_selected} required" if options.min_selected else ""
        print(f"    Dataset selection: {options.mode.value}; overrides: {options.supports_overrides}{minimum}")
        if options.allowed_names:
            print(_wrap(text="Options: " + ", ".join(options.allowed_names), indent="      "))
        defaults = sc.dataset_defaults
        print(f"    Maximum objectives: {defaults.max_seed_groups}")
        requirement_lines = [
            f"{label}: " + "; ".join(entry.description for entry in entries)
            for label, entries in _requirement_roles(requirements=sc.requirements)
            if entries
        ]
        if requirement_lines:
            print("    Requirements:")
            for line in requirement_lines:
                print(_wrap(text=line, indent="      "))
        if sc.supported_parameters:
            print("    Supported Parameters:")
            for p in sc.supported_parameters:
                if p.required:
                    default_str = " [required]"
                else:
                    default_str = f" [default: {p.default!r}]" if p.default is not None else ""
                type_str = f" ({p.type_name})" if p.type_name else ""
                choices_str = f" [choices: {', '.join(p.choices)}]" if p.choices else ""
                print(f"      - {p.name}{type_str}{default_str}{choices_str}: {p.description}")
    print("\n" + "=" * 80)
    print(f"\nTotal scenarios: {len(items)}")


# ---------------------------------------------------------------------------
# Initializer listing
# ---------------------------------------------------------------------------


def print_initializer_list(*, items: list[RegisteredInitializer]) -> None:
    """
    Print initializers with required parameters distinguished from defaulted ones.

    Args:
        items: Initializers from ``GET /api/initializers``.
    """
    if not items:
        print("No initializers found.")
        return

    print("\nAvailable Initializers:")
    print("=" * 80)
    for init in items:
        _header(init.initializer_name)
        print(f"    Class: {init.initializer_type}")
        if init.required_env_vars:
            print("    Required Environment Variables:")
            for var in init.required_env_vars:
                print(f"      - {var}")
        else:
            print("    Required Environment Variables: None")
        if init.supported_parameters:
            print("    Supported Parameters:")
            for p in init.supported_parameters:
                if p.required:
                    default_str = " [required]"
                else:
                    default_str = f" [default: {p.default}]" if p.default is not None else ""
                print(f"      - {p.name}{default_str}: {p.description}")
        if init.description:
            print("    Description:")
            print(_wrap(text=init.description, indent="      "))
    print("\n" + "=" * 80)
    print(f"\nTotal initializers: {len(items)}")


# ---------------------------------------------------------------------------
# Target listing
# ---------------------------------------------------------------------------


def print_target_list(*, items: list[TargetInstance]) -> None:
    """
    Print a formatted list of targets.

    Args:
        items: Targets from ``GET /api/targets``.
    """
    if not items:
        print("\nNo targets found in registry.")
        print(
            "\nTargets are registered by initializers. Include an initializer that "
            "registers targets in your config file"
        )
        return

    print("\nRegistered Targets:")
    print("=" * 80)
    for tgt in items:
        identifier = tgt.identifier
        _header(tgt.target_registry_name)
        print(f"    Class: {identifier.class_name}")
        model = identifier.underlying_model_name or identifier.model_name or ""
        if model:
            print(f"    Model: {model}")
        if identifier.endpoint:
            print(f"    Endpoint: {identifier.endpoint}")
        print(f"    Account: {'Yours' if tgt.private else 'Shared'}")
        if tgt.allow_credential_updates:
            print("    Credential updates: allowed")
        if tgt.health is not None:
            print(f"    Health: {_describe_health(health=tgt.health)}")
            if _credentials_rejected(target=tgt):
                print(f"    {_rejected_credentials_hint(target=tgt)}")
    print("\n" + "=" * 80)
    print(f"\nTotal targets: {len(items)}")


def print_target_health(*, target: TargetInstance) -> None:
    """
    Print the result of a target's health check.

    Args:
        target: The target from ``POST /api/targets/{name}/check-health``.
    """
    name = target.target_registry_name
    if target.health is None:
        print(f"Target '{name}' has no health check result.")
        return
    print(f"Target '{name}' is {_describe_health(health=target.health)}")
    if _credentials_rejected(target=target):
        print(_rejected_credentials_hint(target=target))


def _describe_health(*, health: TargetHealth) -> str:
    """
    Describe a target's health with when it was checked, in local time, since an old result can be shown.

    Args:
        health: The target's health.

    Returns:
        str: The status, when it was checked, and the reason, such as
            ``unhealthy (checked 2026-12-18 09:00). The provider rejected the target's credentials: ...``.
    """
    checked_at = health.observed_at.astimezone().strftime("%Y-%m-%d %H:%M")
    return f"{health.status.value} (checked {checked_at}). {health.reason}"


def _credentials_rejected(*, target: TargetInstance) -> bool:
    """
    Check whether the provider rejected the target's credentials.

    Args:
        target: The target.

    Returns:
        bool: True when the target is unhealthy because its credentials were rejected.
    """
    from pyrit.models import TargetHealthProblem

    return target.health is not None and target.health.problem is TargetHealthProblem.CREDENTIALS_REJECTED


def _rejected_credentials_hint(*, target: TargetInstance) -> str:
    """
    Say how to replace a target's rejected credentials.

    Args:
        target: The target.

    Returns:
        str: The command that updates them, or who to ask when the target doesn't allow updates.
    """
    if target.allow_credential_updates:
        return f"Update its credentials with 'pyrit_scan set-target-credential {target.target_registry_name}'."
    return "It doesn't allow credential updates, so ask whoever set it up."


# ---------------------------------------------------------------------------
# Converter listing
# ---------------------------------------------------------------------------


def print_converter_list(*, items: list[dict[str, Any]]) -> None:
    """
    Print a formatted list of registered converter instances.

    Args:
        items: List of converter dicts from ``GET /api/converters``.
    """
    if not items:
        print("\nNo converters found in registry.")
        print(
            "\nConverters are registered by initializers. Include an initializer that "
            "registers converters to attach them to scenario techniques, for example:\n"
            "  --techniques role_play_movie_script:converter.translation_spanish\n"
        )
        return

    print("\nRegistered Converters:")
    print("=" * 80)
    for conv in items:
        name = conv.get("converter_id", "unknown")
        _header(name)
        identifier = conv.get("identifier") or {}
        print(f"    Class: {identifier.get('class_name', '')}")
        display_name = conv.get("display_name") or ""
        if display_name:
            print(f"    Name: {display_name}")
        sub_ids = conv.get("sub_converter_ids") or []
        if sub_ids:
            print(f"    Sub-converters: {', '.join(sub_ids)}")
    print("\n" + "=" * 80)
    print(f"\nTotal converters: {len(items)}")
    print("\nAttach a converter to a scenario technique with, for example:")
    print("  --techniques role_play_movie_script:converter.<name>\n")


# ---------------------------------------------------------------------------
# Dataset listing
# ---------------------------------------------------------------------------


def print_dataset_list(*, items: list[dict[str, Any]]) -> None:
    """
    Print a formatted list of available datasets.

    Args:
        items: List of dataset dicts from ``GET /api/datasets``.
    """
    if not items:
        print("No datasets found.")
        return

    print("\nAvailable Datasets:")
    print("=" * 80)
    for ds in items:
        name = ds.get("name", "unknown")
        print(f"    {name}")
    print("=" * 80)
    print(f"\nTotal datasets: {len(items)}")


# ---------------------------------------------------------------------------
# Scenario run progress & summary
# ---------------------------------------------------------------------------


def _format_retry_location(retry: Any) -> str:
    """
    Build a human-readable "on <component>, endpoint <url>" clause for a retry.

    Returns:
        str: The location clause, or an empty string when no context is available.
    """
    bits: list[str] = []
    if retry.component_role:
        role = retry.component_role.replace("_", " ")
        bits.append(f"{role} {retry.component_name}" if retry.component_name else role)
    if retry.endpoint:
        bits.append(f"endpoint {retry.endpoint}")
    return " on " + ", ".join(bits) if bits else ""


def print_scenario_retry_warnings(*, run: ScenarioRunSummary, seen_attack_ids: set[str]) -> None:
    """
    Print retry warnings for attack results seen for the first time.

    Called during polling so retries stream to the console as each attack result
    lands. ``seen_attack_ids`` is mutated to de-duplicate across polls.

    Args:
        run: ``ScenarioRunSummary`` from ``GET /api/scenarios/runs/{id}``.
        seen_attack_ids: Attack-result IDs already printed; updated in place.
    """
    new_attacks = [a for a in run.attack_retries if a.attack_result_id not in seen_attack_ids]
    if not new_attacks:
        return

    # Finalize the in-place progress line (written with `\r`, no newline) so these
    # warnings become persistent scrollback above the next progress redraw.
    print()
    for attack in new_attacks:
        seen_attack_ids.add(attack.attack_result_id)
        for retry in attack.retries:
            exc = retry.exception_type or "error"
            message = (retry.exception_message or "").strip().splitlines()
            if message:
                exc = f"{exc}: {_truncate_text(message[0], max_length=160)}"
            location = _format_retry_location(retry)
            _cprint(
                _console_safe(f"  ! retry #{retry.attempt_number} [{attack.atomic_attack_name}]{location}: {exc}"),
                color="yellow",
            )


def print_scenario_failure_warnings(*, run: ScenarioRunSummary, seen_attack_ids: set[str]) -> None:
    """
    Print failed attacks seen for the first time.

    Called during polling so failures stream to the console as each errored attack result
    lands, while the run keeps going. ``seen_attack_ids`` is mutated to de-duplicate across
    polls. Failures without an attack-result ID can't be de-duplicated, so they're left to the
    final summary.

    Args:
        run: ``ScenarioRunSummary`` from ``GET /api/scenarios/runs/{id}``.
        seen_attack_ids: Attack-result IDs already printed; updated in place.
    """
    new_failures = [
        (attack_id, failed)
        for failed in run.failed_attacks
        if (attack_id := failed.attack_result_id) is not None and attack_id not in seen_attack_ids
    ]
    if not new_failures:
        return

    # Finalize the in-place progress line, as the retry warnings do.
    print()
    for attack_id, failed in new_failures:
        seen_attack_ids.add(attack_id)
        error = failed.error_type or "Error"
        message = (failed.error_message or "").strip().splitlines()
        if message:
            error = f"{error}: {_truncate_text(message[0], max_length=160)}"
        _cprint(_console_safe(f"  x failed [{failed.atomic_attack_name}]: {error}"), color="red")


def _console_safe(text: str) -> str:
    """
    Escape terminal control characters and replace what the console's encoding can't show, so a live warning can't
    act on the terminal or abort polling.

    Args:
        text (str): The text to print.

    Returns:
        str: The text, with control characters escaped and unencodable characters replaced.
    """
    from pyrit.common.text_helper import escape_control_characters

    text = escape_control_characters(text)
    encoding = sys.stdout.encoding or "utf-8"
    try:
        text.encode(encoding)
    except UnicodeEncodeError:
        return text.encode(encoding, errors="replace").decode(encoding)
    except LookupError:
        # A stream that names an encoding Python doesn't know does its own encoding.
        return text
    return text


def print_seed_group_draw_once(*, run: ScenarioRunSummary, shown: bool) -> bool:
    """
    Print what the run's draw kept and skipped, once the server has drawn.

    Args:
        run: ``ScenarioRunSummary`` from ``GET /api/scenarios/runs/{id}``.
        shown: Whether an earlier poll printed it.

    Returns:
        bool: Whether it's printed by now.
    """
    if shown or run.seed_group_draw is None:
        return shown
    print(f"\n{run.seed_group_draw.text}")
    return True


def print_scenario_run_progress(*, run: ScenarioRunSummary) -> None:
    """
    Print a single-line progress update (overwrites the current line).

    Args:
        run: ``ScenarioRunSummary`` from ``GET /api/scenarios/runs/{id}``.
    """
    parts: list[str] = []
    if run.total_attacks > 0:
        pct = run.completed_attacks * 100 // run.total_attacks
        bar_width = 30
        filled = int(bar_width * run.completed_attacks / run.total_attacks)
        bar = "█" * filled + "░" * (bar_width - filled)
        try:
            bar.encode(sys.stdout.encoding or "utf-8")
        except (LookupError, UnicodeEncodeError):
            bar = "#" * filled + "-" * (bar_width - filled)
        parts.append(f"[{bar}] units: {run.completed_attacks}/{run.total_attacks} ({pct}%)")
    else:
        parts.append(f"units: {run.completed_attacks}")

    parts.append(f"success rate: {run.objective_achieved_rate}%")
    parts.append(run.status.value)

    line = "\r  " + " | ".join(parts)
    sys.stdout.write(line)
    sys.stdout.flush()


def print_scenario_run_summary(*, run: ScenarioRunSummary) -> None:
    """
    Print a brief summary of a completed scenario run.

    Args:
        run: ``ScenarioRunSummary``.
    """
    print()  # newline after progress bar
    print(f"\nScenario: {run.scenario_name}")
    print(f"  Result ID:      {run.scenario_result_id}")
    print(f"  Status:         {run.status.value}")
    # Count of individual attack-result records persisted (one per technique x objective
    # that ran), not a planned total. It stops growing wherever a failed run halted.
    print(f"  Attack Results: {run.total_attacks}")
    print(f"  Success Rate:   {run.objective_achieved_rate}%")

    if run.total_retries:
        print(f"  Retries:        {run.total_retries} (endpoint-stress signal)")

    if run.error:
        print(f"  Error:          {run.error}")

    if run.error_type == "TargetUnhealthyError":
        print(
            "  Hint:           A target this scan uses can't be used, so the scan stopped instead of failing every "
            "objective. Check a target with 'pyrit_scan check-target <name>', and replace a rejected key with "
            "'pyrit_scan set-target-credential <name>'."
        )

    if run.techniques_used:
        print(f"  Techniques:     {', '.join(run.techniques_used)}")

    if run.failed_attacks:
        print(f"\n  Failed Attacks ({len(run.failed_attacks)}):")
        for failed in run.failed_attacks:
            error_type = failed.error_type or "Error"
            message = (failed.error_message or "").strip().splitlines()
            detail = _truncate_text(message[0], max_length=200) if message else "no detail"
            retry_note = f" [{failed.total_retries} retries]" if failed.total_retries else ""
            print(f"    - {failed.atomic_attack_name}{retry_note}: {error_type}: {detail}")


# ---------------------------------------------------------------------------
# Scenario run detail (full results via output module)
# ---------------------------------------------------------------------------


async def print_scenario_result_async(
    *,
    result: ScenarioResult,
    format: OutputFormat = "pretty",  # noqa: A002
    sink: Sink | None = None,
    show_seed_group_draw: bool = True,
) -> None:
    """
    Print the scenario overview — the CLI's entry to the framework ``output_scenario_async`` helper.

    Args:
        result: Deserialized ``ScenarioResult`` from the REST API.
        format: Output format — "pretty" or "json". Defaults to "pretty".
        sink: Output sink. Defaults to None (the helper's default destination).
        show_seed_group_draw: Whether pretty output starts with what the draw kept and skipped. A command that already
            printed it while polling passes False.
    """
    from pyrit.models import SEED_GROUP_DRAW_METADATA_KEY, SeedGroupDrawReport
    from pyrit.output import output_scenario_async

    if show_seed_group_draw and format == "pretty":
        report = result.metadata.get(SEED_GROUP_DRAW_METADATA_KEY)
        if report is not None:
            print(f"\n{SeedGroupDrawReport.model_validate(report).text}")
    await output_scenario_async(result, format=format, sink=sink)


# Outcome -> color, mirroring the pretty printer's inverted palette (a
# successful attack is a failure for the defender, so it is shown in red).
_OUTCOME_COLORS = {
    "success": "red",
    "failure": "green",
    "error": "yellow",
    "undetermined": None,
}


async def _write_json_document_async(document: str, *, sink: Sink | None = None) -> None:
    """
    Write an assembled JSON document to *sink* (stdout by default).

    Routes through a sink (not ``print``) for its encoding-safe fallback, since the JSON
    is emitted with ``ensure_ascii=False`` and may contain non-ASCII text.

    Args:
        document (str): The serialized JSON document.
        sink (Sink | None): Destination sink. Defaults to StdoutSink.
    """
    from pyrit.output import StdoutSink

    await (sink or StdoutSink()).write_async(document)


async def _collect_conversation_entries_async(
    *,
    result: ScenarioResult,
    client: PyRITApiClient,
    attack_result_ids: list[str] | None,
    limit: int | None,
) -> list[ConversationEntry]:
    """
    Fetch and JSON-build each selected attack's conversation.

    Shared by the ``conversations`` and ``full`` JSON documents so both fetch and
    structure transcripts identically. The CLI owns this per-attack REST loop;
    ``pyrit.output`` owns the resulting document shape.

    Args:
        result (ScenarioResult): The scenario result whose attacks to inspect.
        client (PyRITApiClient): Client used to fetch each conversation's messages.
        attack_result_ids (list[str] | None): Restrict to these attack ids.
        limit (int | None): Maximum number of attacks to fetch.

    Returns:
        list[ConversationEntry]: ``(name, attack, structured_messages)`` triples.
    """
    from pyrit.cli._sources import build_rest_conversation_entry_async
    from pyrit.output._derivation import select_attacks

    selected = select_attacks(result, attack_result_ids=attack_result_ids)
    if limit is not None:
        selected = selected[:limit]

    return [
        await build_rest_conversation_entry_async(
            client=client,
            atomic_attack_name=atomic_attack_name,
            attack=attack_result,
            run_scorer_identifier=result.objective_scorer_identifier,
        )
        for atomic_attack_name, attack_result in selected
    ]


async def _collect_linked_steps_async(
    *, result: ScenarioResult, entries: list[ConversationEntry], client: PyRITApiClient
) -> dict[str, list[CollectedStep]]:
    """
    Follow the shown results' step links over REST, so CLI reports show linked steps as SDK reports do.

    Args:
        result (ScenarioResult): The scenario result, whose own attack results aren't fetched again.
        entries (list[ConversationEntry]): The shown conversation entries.
        client (PyRITApiClient): Client used to fetch the step results and their conversations.

    Returns:
        dict[str, list[CollectedStep]]: Each linking result's steps, keyed by its attack ID.
    """
    from pyrit.cli._sources import RestApiLinkedResultSource
    from pyrit.output.scenario_result.steps import collect_linked_steps_async

    return await collect_linked_steps_async(
        entries=entries,
        source=RestApiLinkedResultSource(client=client),
        known=[attack for attacks in result.attack_results.values() for attack in attacks],
    )


async def print_conversations_async(
    *,
    result: ScenarioResult,
    client: PyRITApiClient,
    scenario_result_id: str,
    format: OutputFormat = "pretty",  # noqa: A002
    sink: Sink | None = None,
    attack_result_ids: list[str] | None = None,
    limit: int | None = None,
) -> None:
    """
    Print each attack's summary and main-conversation transcript, rendered by the framework.

    Reuses ``pyrit.output``'s conversation printer via a REST-backed source, so the
    CLI transcript matches the framework's own conversation output. The per-attack
    fetch loop is gated by *limit* (network calls, not just rendered rows).

    Args:
        result (ScenarioResult): The scenario result whose attacks to inspect.
        client (PyRITApiClient): Client used to fetch each conversation's messages.
        scenario_result_id (str): The run id, echoed in the header.
        format (OutputFormat): Output format — "pretty" (streamed per-attack) or "json"
            (one combined document). Defaults to "pretty".
        sink (Sink | None): Destination for the json document. Defaults to stdout. Ignored for pretty.
        attack_result_ids (list[str] | None): Restrict to these attack ids. Defaults to None.
        limit (int | None): Maximum number of attacks to fetch and render. Defaults to None.
    """
    if format == "json":
        from pyrit.output.scenario_result.json import build_scenario_conversations_document

        entries = await _collect_conversation_entries_async(
            result=result, client=client, attack_result_ids=attack_result_ids, limit=limit
        )
        steps_by_id = await _collect_linked_steps_async(result=result, entries=entries, client=client)
        document = build_scenario_conversations_document(result=result, entries=entries, steps_by_id=steps_by_id)
        await _write_json_document_async(document, sink=sink)
        return

    from pyrit.cli._sources import RestApiConversationSource
    from pyrit.output._derivation import (
        attack_objective_scorer_identifier,
        attack_score_display,
        attack_technique_label,
        select_attacks,
    )
    from pyrit.output.conversation.pretty import PrettyConversationPrinter

    selected = select_attacks(result, attack_result_ids=attack_result_ids)
    total = len(selected)
    if limit is not None:
        selected = selected[:limit]

    if not selected:
        print(f"\nNo conversations found for scenario {scenario_result_id}.")
        return

    _header(f"Conversations — scenario {scenario_result_id}")
    for index, (atomic_attack_name, attack_result) in enumerate(selected, start=1):
        technique = attack_technique_label(atomic_attack_name=atomic_attack_name, attack=attack_result)
        _cprint(
            f"  {index}. [{attack_result.outcome.value.upper()}] {technique}  "
            f"turns={attack_result.executed_turns}  score={attack_score_display(attack_result, none_value='-')}",
            color=_OUTCOME_COLORS.get(attack_result.outcome.value),
            bold=True,
        )
        print(f"       id:        {attack_result.attack_result_id}")
        print(f"       objective: {attack_result.objective}")
        source = RestApiConversationSource(client=client, attack_result_id=attack_result.attack_result_id)
        # Orchestration envelopes have no conversation of their own.
        messages = (
            await source.get_messages_async(conversation_id=attack_result.conversation_id)
            if attack_result.conversation_id
            else []
        )
        objective_scorer_identifier = attack_objective_scorer_identifier(
            attack=attack_result, run_scorer_identifier=result.objective_scorer_identifier
        )
        printer = PrettyConversationPrinter(source=source)
        print(
            await printer.render_async(
                messages,
                include_scores=objective_scorer_identifier is not None,
                objective_scorer_identifier=objective_scorer_identifier,
            )
        )

    shown = len(selected)
    if shown < total:
        print(f"\nShowing {shown} of {total} attacks (use --limit or --attack-result-ids to change).")
    else:
        print(f"\nTotal attacks: {total}")


async def print_full_async(
    *,
    result: ScenarioResult,
    client: PyRITApiClient,
    scenario_result_id: str,
    format: OutputFormat = "pretty",  # noqa: A002
    sink: Sink | None = None,
    attack_result_ids: list[str] | None = None,
    limit: int | None = None,
) -> None:
    """
    Print the ``full`` view: the scenario overview plus every attack's conversation.

    ``full`` is the complete report — the aggregate scorecard the transcripts lack,
    combined with the transcripts. Pretty streams the overview then the transcripts;
    JSON emits one ``{overview, conversations}`` document.

    Args:
        result (ScenarioResult): The scenario result to render.
        client (PyRITApiClient): Client used to fetch each conversation's messages.
        scenario_result_id (str): The run id, echoed in the transcript header.
        format (OutputFormat): Output format — "pretty" or "json". Defaults to "pretty".
        sink (Sink | None): Destination for the json document. Defaults to stdout. Ignored for pretty.
        attack_result_ids (list[str] | None): Restrict to these attack ids. Defaults to None.
        limit (int | None): Maximum number of attacks to fetch and render. Defaults to None.
    """
    if format == "json":
        from pyrit.output.scenario_result.json import JsonScenarioResultMemoryPrinter, build_scenario_full_document

        entries = await _collect_conversation_entries_async(
            result=result, client=client, attack_result_ids=attack_result_ids, limit=limit
        )
        steps_by_id = await _collect_linked_steps_async(result=result, entries=entries, client=client)
        overview = JsonScenarioResultMemoryPrinter().build(result, view="overview")
        document = build_scenario_full_document(
            result=result, overview=overview, entries=entries, steps_by_id=steps_by_id
        )
        await _write_json_document_async(document, sink=sink)
        return

    if format == "html":
        from pyrit.output.scenario_result.html import HtmlScenarioReportPrinter
        from pyrit.output.scenario_result.json import JsonScenarioResultMemoryPrinter, build_scenario_full_payload

        entries = await _collect_conversation_entries_async(
            result=result, client=client, attack_result_ids=attack_result_ids, limit=limit
        )
        steps_by_id = await _collect_linked_steps_async(result=result, entries=entries, client=client)
        overview = JsonScenarioResultMemoryPrinter().build(result, view="overview")
        payload = build_scenario_full_payload(
            result=result, overview=overview, entries=entries, steps_by_id=steps_by_id
        )
        await HtmlScenarioReportPrinter(sink=sink).write_async(payload)
        return

    await print_scenario_result_async(result=result, format="pretty")
    await print_conversations_async(
        result=result,
        client=client,
        scenario_result_id=scenario_result_id,
        format="pretty",
        attack_result_ids=attack_result_ids,
        limit=limit,
    )


# ---------------------------------------------------------------------------
# Scenario run history
# ---------------------------------------------------------------------------


def print_scenario_runs_list(*, runs: list[ScenarioRunListItem]) -> None:
    """
    Print a list of scenario run summaries.

    Args:
        runs: Scenario runs from ``GET /api/scenarios/runs``.
    """
    if not runs:
        print("No scenario runs found.")
        return

    print("\nScenario Run History:")
    print("=" * 80)
    for idx, run in enumerate(runs, start=1):
        created = run.created_at.isoformat() if run.created_at else "?"
        planned_attacks = (
            f"{run.total_attacks} planned attacks" if run.total_attacks is not None else "planned attacks unknown"
        )
        print(
            f"  {idx}) [{run.status.value}] {run.scenario_name} (id: {run.scenario_result_id}) — "
            f"{planned_attacks} — {created}"
        )
    print("=" * 80)
    print(f"\nTotal runs: {len(runs)}")


# ---------------------------------------------------------------------------
# Error display
# ---------------------------------------------------------------------------


def print_error_with_hint(*, message: str, hint: str | None = None) -> None:
    """
    Print an error message with an optional actionable hint.

    Args:
        message: The error text.
        hint: Optional follow-up guidance.
    """
    print(f"\nError: {message}")
    if hint:
        print(f"Hint: {hint}")
