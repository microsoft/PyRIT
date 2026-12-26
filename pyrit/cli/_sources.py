# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
CLI-side data sources for the ``pyrit.output`` printers.

The thin REST client can't use the framework's ``CentralMemory``-backed sources,
so this module supplies a ``ConversationSource`` that hydrates ``pyrit.models``
objects from the ``/messages`` view JSON and serves each piece's scores from the
same response (no extra endpoint). It lives here — not in ``pyrit.output`` — so the
framework output layer never imports ``pyrit.cli``.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from pyrit.models import AttackResult, Message, MessagePiece, Score

if TYPE_CHECKING:
    from pydantic import BaseModel

    from pyrit.cli.api_client import PyRITApiClient
    from pyrit.models import ComponentIdentifier
    from pyrit.output.scenario_result.json import ConversationEntry


def _only_known(model_cls: type[BaseModel], *, data: dict[str, Any]) -> dict[str, Any]:
    """
    Keep only the fields the domain model declares (drops view-only extras).

    Args:
        model_cls (type[BaseModel]): The pydantic model whose fields to keep.
        data (dict[str, Any]): The raw view JSON.

    Returns:
        dict[str, Any]: The subset of ``data`` whose keys are model fields.
    """
    return {key: value for key, value in data.items() if key in model_cls.model_fields}


class RestApiConversationSource:
    """
    ``ConversationSource`` backed by the REST api client (thin CLI path).

    ``get_messages_async`` hydrates ``pyrit.models`` messages from the
    ``/messages`` view JSON and, in the same pass, caches every score attached to
    each piece so ``get_scores_async`` needs no additional endpoint. Which of those
    scores to show is the printer's choice.
    """

    def __init__(self, *, client: PyRITApiClient, attack_result_id: str) -> None:
        """
        Args:
            client (PyRITApiClient): Transport used to fetch the conversation messages.
            attack_result_id (str): The attack whose conversation is fetched.
        """
        self._client = client
        self._attack_result_id = attack_result_id
        self._scores_by_piece: dict[str, list[Score]] = {}

    async def get_messages_async(self, *, conversation_id: str) -> list[Message]:
        """
        Fetch and hydrate the conversation's messages, caching each piece's scores.

        Args:
            conversation_id (str): The conversation whose messages to fetch.

        Returns:
            list[Message]: The hydrated messages in order.
        """
        response = await self._client.get_conversation_messages_async(
            attack_result_id=self._attack_result_id,
            conversation_id=conversation_id,
        )
        self._scores_by_piece = {}
        messages: list[Message] = []
        for message_json in response.get("messages", []):
            role = message_json.get("role")
            pieces: list[MessagePiece] = []
            for piece_json in message_json.get("message_pieces") or []:
                piece = self._hydrate_piece(piece_json=piece_json, message_role=role)
                pieces.append(piece)
                scores = [self._hydrate_score(score_json=score_json) for score_json in piece_json.get("scores") or []]
                self._scores_by_piece[str(piece.id)] = [score for score in scores if score is not None]
            if pieces:
                messages.append(Message(message_pieces=pieces))
        return messages

    async def get_scores_async(self, *, prompt_ids: list[str]) -> list[Score]:
        """
        Return the scores captured for the given piece ids.

        ``get_messages_async`` must be called first because the REST messages
        response supplies and populates the score cache used by this method.
        This is safe in the CLI flow because it fetches the messages before
        passing those same messages and this source to the conversation printer.

        Args:
            prompt_ids (list[str]): The message-piece ids to fetch scores for.

        Returns:
            list[Score]: The scores for those pieces (empty if none).
        """
        return [score for prompt_id in prompt_ids for score in self._scores_by_piece.get(prompt_id, [])]

    def _hydrate_piece(self, *, piece_json: dict[str, Any], message_role: str | None) -> MessagePiece:
        """
        Hydrate one ``MessagePieceView`` payload into a domain ``MessagePiece``.

        Args:
            piece_json (dict[str, Any]): A single piece from the view JSON.
            message_role (str | None): The enclosing message's role, used when the
                piece omits its own (keeps ``Message``'s role invariant satisfied).

        Returns:
            MessagePiece: The hydrated piece.
        """
        data = _only_known(MessagePiece, data=piece_json)
        # Defensive defaults before validation
        if not data.get("role"):
            data["role"] = message_role or "user"
        if data.get("original_value") is None:
            data["original_value"] = piece_json.get("converted_value") or ""
        return MessagePiece.model_validate(data)

    def _hydrate_score(self, *, score_json: dict[str, Any]) -> Score | None:
        """
        Hydrate one ``ScoreView`` payload into a domain ``Score``, best-effort.

        Args:
            score_json (dict[str, Any]): A single score from the view JSON.

        Returns:
            Score | None: The hydrated score, or None if it can't be validated.
        """
        try:
            return Score.model_validate(_only_known(Score, data=score_json))
        except Exception:
            return None


async def build_rest_conversation_entry_async(
    *,
    client: PyRITApiClient,
    atomic_attack_name: str,
    attack: AttackResult,
    run_scorer_identifier: ComponentIdentifier | None,
) -> ConversationEntry:
    """
    Fetch one attack's conversation over REST and build its report entry.

    Keeps only the score from the objective scorer that judged the attack, as the SDK report does.

    Args:
        client (PyRITApiClient): Transport used to fetch the conversation messages.
        atomic_attack_name (str): The atomic attack the result belongs to.
        attack (AttackResult): The attack whose conversation to fetch.
        run_scorer_identifier (ComponentIdentifier | None): The run's objective scorer, for results that don't
            record their own.

    Returns:
        ConversationEntry: The ``(atomic_attack_name, attack, structured_messages)`` triple.
    """
    from pyrit.output._derivation import attack_objective_scorer_identifier
    from pyrit.output.conversation.json import JsonConversationPrinter

    source = RestApiConversationSource(client=client, attack_result_id=attack.attack_result_id)
    # Orchestration envelopes have no conversation of their own.
    messages = await source.get_messages_async(conversation_id=attack.conversation_id) if attack.conversation_id else []
    objective_scorer_identifier = attack_objective_scorer_identifier(
        attack=attack, run_scorer_identifier=run_scorer_identifier
    )
    structured = await JsonConversationPrinter(source=source).build_async(
        messages,
        include_scores=objective_scorer_identifier is not None,
        objective_scorer_identifier=objective_scorer_identifier,
    )
    return atomic_attack_name, attack, structured


class RestApiLinkedResultSource:
    """
    ``LinkedResultSource`` backed by the REST api client, so CLI reports show linked steps as SDK reports do.

    Reads each step result through ``GET /api/attacks/{id}``, whose ``AttackSummary`` carries the result's
    metadata and step links, and its conversation through ``/messages``.
    """

    def __init__(self, *, client: PyRITApiClient) -> None:
        """
        Args:
            client (PyRITApiClient): Transport used to fetch attack results and conversations.
        """
        self._client = client

    async def get_attack_results_async(self, *, attack_result_ids: list[str]) -> list[AttackResult]:
        """
        Fetch the stored results among these IDs; IDs the server doesn't have are left out.

        Args:
            attack_result_ids (list[str]): The attack results to fetch.

        Returns:
            list[AttackResult]: The hydrated results that exist.
        """
        results: list[AttackResult] = []
        for attack_result_id in attack_result_ids:
            payload = await self._client.get_attack_async(attack_result_id=attack_result_id)
            if payload is not None:
                results.append(hydrate_attack_result(payload))
        return results

    async def build_entry_async(self, *, atomic_attack_name: str, attack: AttackResult) -> ConversationEntry:
        """
        Fetch one step's conversation and build its report entry.

        Args:
            atomic_attack_name (str): The atomic attack the step's parent belongs to.
            attack (AttackResult): The step result.

        Returns:
            ConversationEntry: The ``(atomic_attack_name, attack, structured_messages)`` triple.
        """
        return await build_rest_conversation_entry_async(
            client=self._client, atomic_attack_name=atomic_attack_name, attack=attack, run_scorer_identifier=None
        )


def hydrate_attack_result(payload: dict[str, Any]) -> AttackResult:
    """
    Hydrate an ``AttackSummary`` payload into a domain ``AttackResult``.

    View-only fields are dropped. ``last_response`` carries a view type the report doesn't read, so it's left
    out; ``automated_score`` and ``human_score`` keep their domain fields.

    Args:
        payload (dict[str, Any]): The ``GET /api/attacks/{id}`` response.

    Returns:
        AttackResult: The hydrated result.
    """
    data = _only_known(AttackResult, data=payload)
    data.pop("last_response", None)
    for score_field in ("automated_score", "human_score"):
        if data.get(score_field) is not None:
            data[score_field] = _only_known(Score, data=data[score_field])
    return AttackResult.model_validate_json(json.dumps(data))
