# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from collections.abc import Sequence
from uuid import UUID, uuid4

from sqlalchemy.orm.exc import StaleDataError

from pyrit.backend.models import ScoreView
from pyrit.backend.models.operations import (
    AttackFindingItem,
    AttackFindingListResponse,
    EvidenceAvailability,
    FindingCreateRequest,
    FindingEvidenceAttachResponse,
    FindingEvidenceCreateRequest,
    FindingEvidenceItem,
    FindingEvidenceListResponse,
    FindingListItem,
    FindingListResponse,
    FindingPathItem,
    FindingPathsUpdateRequest,
    FindingUpdateRequest,
    OperationDetail,
    OperationListItem,
    OperationUpdateRequest,
)
from pyrit.memory import CentralMemory
from pyrit.memory.memory_interface import FindingHierarchyError
from pyrit.models import (
    AttackResult,
    AttackResultSelection,
    Finding,
    FindingCreate,
    FindingEvidence,
    FindingFields,
    Operation,
    OperationCreate,
    is_finding_path_complete,
)
from pyrit.setup.finding_fields import get_active_finding_fields

# Keeps every ID list a batch reads within SQL Server's 2100-parameter limit.
_EVIDENCE_BATCH_SIZE = 500

_STALE_FINDING_EDIT = (
    "This finding has changed since you opened it. Your edits have not been saved. "
    "Copy your changes, then refresh and reopen the finding to review its latest values."
)


class OperationNotFoundError(LookupError):
    """Raised when a request names an operation that does not exist."""


class FindingNotFoundError(LookupError):
    """Raised when a finding does not belong to the requested operation."""


class FindingEvidenceNotFoundError(LookupError):
    """Raised when an evidence link or its attack result cannot be found."""


class FindingConflictError(ValueError):
    """
    Raised when a finding ID is reused for different content, or a change conflicts with the operation's findings.

    For example, a finding cannot move under one of its own sub-findings, and a finding that its parent's paths use
    cannot be moved or deleted until those paths change.
    """


class DuplicateOperationError(ValueError):
    """Raised when an operation name collides with an existing record."""

    def __init__(self, existing: Operation) -> None:
        """Keep the existing record so callers can point users to it."""
        super().__init__(f"Operation '{existing.name}' already exists.")
        self.existing = existing


class OperationService:
    """Coordinate operations and the findings recorded within them."""

    async def create_async(self, request: OperationCreate) -> Operation:
        """
        Save a new operation unless its normalized name is already taken.

        Returns:
            Operation: The saved operation.

        Raises:
            DuplicateOperationError: If an operation with the same normalized name exists.
        """
        memory = CentralMemory.get_memory_instance()
        operation = Operation(name=request.name, description=request.description)
        saved = await memory.add_operation_async(operation)
        if saved.id != operation.id:
            raise DuplicateOperationError(saved)
        return saved

    async def list_async(self) -> list[OperationListItem]:
        """
        Read every operation in name order with its finding counts by severity.

        Returns:
            list[OperationListItem]: All operations.
        """
        memory = CentralMemory.get_memory_instance()
        operations = await memory.get_operations_async()
        counts = await memory.get_finding_severity_counts_async()
        return [
            OperationListItem(**operation.model_dump(), finding_counts=counts.get(operation.id, {}))
            for operation in operations
        ]

    async def get_async(self, operation_id: UUID) -> Operation:
        """
        Read one operation.

        Returns:
            Operation: The requested operation.

        Raises:
            OperationNotFoundError: If no operation has this ID.
        """
        try:
            return await CentralMemory.get_memory_instance().require_operation_async(operation_id=operation_id)
        except LookupError as exc:
            raise OperationNotFoundError(f"Operation '{operation_id}' not found.") from exc

    async def get_detail_async(self, operation_id: UUID) -> OperationDetail:
        """
        Read one operation with what refers to it by ID.

        Returns:
            OperationDetail: The operation and its usage.
        """
        operation = await self.get_async(operation_id)
        usage = await CentralMemory.get_memory_instance().get_operation_usage_async(operation_id=operation_id)
        return OperationDetail(**operation.model_dump(), usage=usage)

    async def update_async(self, *, operation_id: UUID, request: OperationUpdateRequest) -> Operation:
        """
        Rename an operation or replace its description.

        Returns:
            Operation: The updated operation.

        Raises:
            OperationNotFoundError: If no operation has this ID.
            DuplicateOperationError: If another operation already has the normalized name.
        """
        try:
            saved = await CentralMemory.get_memory_instance().update_operation_async(
                operation_id=operation_id, name=request.name, description=request.description
            )
        except LookupError as exc:
            raise OperationNotFoundError(f"Operation '{operation_id}' not found.") from exc
        if saved.id != operation_id:
            raise DuplicateOperationError(saved)
        return saved

    async def delete_async(self, operation_id: UUID) -> None:
        """
        Permanently remove an operation that no findings, attacks, or scenario runs refer to by ID.

        Raises:
            OperationNotFoundError: If no operation has this ID.
            OperationInUseError: If findings, attacks, or scenario runs refer to the operation by ID.
        """
        try:
            await CentralMemory.get_memory_instance().delete_operation_async(operation_id=operation_id)
        except LookupError as exc:
            raise OperationNotFoundError(f"Operation '{operation_id}' not found.") from exc

    async def create_finding_async(self, *, operation_id: UUID, request: FindingCreateRequest) -> Finding:
        """
        Save a finding within an existing operation, together with its evidence when an attack result is given.

        A sub-finding's parent must be in the same operation.

        Returns:
            Finding: The saved finding, or the one an earlier request with the same ID and content saved.

        Raises:
            FindingNotFoundError: If the parent finding is not in the operation.
            FindingConflictError: If the ID already belongs to a different finding, or the parent was just deleted.
            FindingValuesError: If the values do not fit the active finding fields.
        """
        await self.get_async(operation_id)
        get_active_finding_fields().check_values(severity=request.severity, field_values=request.field_values)
        if request.parent_finding_id is not None:
            await self._require_parent_async(operation_id=operation_id, parent_id=request.parent_finding_id)
        finding = Finding(
            operation_id=operation_id,
            id=request.id or uuid4(),
            **request.model_dump(include=set(FindingCreate.model_fields)),
        )
        evidence = await self._new_evidence_async(finding_id=finding.id, request=request)
        memory = CentralMemory.get_memory_instance()
        try:
            saved = await memory.add_finding_async(finding=finding, evidence=evidence)
        except LookupError as exc:
            raise OperationNotFoundError(f"Operation '{operation_id}' not found.") from exc
        except FindingHierarchyError as exc:
            raise FindingConflictError(str(exc)) from exc
        # Paths are set after a finding is created, so a retry still matches a finding that has paths by then.
        unchanged = {"created_at", "paths", "version"}
        if saved.model_dump(exclude=unchanged) != finding.model_dump(exclude=unchanged) or (
            evidence is not None
            and await memory.get_finding_evidence_by_source_async(
                finding_id=saved.id, attack_result_id=evidence.attack_result_id
            )
            is None
        ):
            raise FindingConflictError(f"Finding ID '{finding.id}' is already used by a different finding.")
        return saved

    async def list_findings_async(
        self,
        *,
        operation_id: UUID,
        limit: int,
        offset: int,
        title_query: str | None = None,
        title_pattern: str | None = None,
        parent_finding_id: UUID | None = None,
        top_level_only: bool = False,
    ) -> FindingListResponse:
        """
        Read one page of an operation's findings and whether there is a next page.

        Without a parent or top-level filter, the page can include findings at any depth. A parent's sub-findings are
        listed oldest first.

        Returns:
            FindingListResponse: The page and the offset of the next one, if any.

        Raises:
            FindingNotFoundError: If the parent finding is not in the operation.
        """
        await self.get_async(operation_id)
        fields = get_active_finding_fields()
        if parent_finding_id is not None:
            await self._require_parent_async(operation_id=operation_id, parent_id=parent_finding_id)
        findings = await CentralMemory.get_memory_instance().get_findings_async(
            operation_id=operation_id,
            limit=limit + 1,
            offset=offset,
            title_query=title_query,
            severity_order=fields.severity_order,
            title_pattern=title_pattern,
            parent_finding_id=parent_finding_id,
            top_level_only=top_level_only,
        )
        has_more = len(findings) > limit
        return FindingListResponse(
            items=await self._list_items_async(operation_id=operation_id, findings=findings[:limit], fields=fields),
            has_more=has_more,
            next_offset=offset + limit if has_more else None,
        )

    async def replace_finding_paths_async(
        self, *, operation_id: UUID, finding_id: UUID, request: FindingPathsUpdateRequest
    ) -> FindingListItem:
        """
        Replace a finding's ordered paths. Each step must be one of its direct sub-findings.

        Returns:
            FindingListItem: The finding with its counts, and whether each new path is complete.

        Raises:
            FindingNotFoundError: If the finding is missing or belongs to another operation.
            FindingConflictError: If a step is not a direct sub-finding of the finding.
        """
        await self.get_async(operation_id)
        try:
            saved = await CentralMemory.get_memory_instance().replace_finding_paths_async(
                operation_id=operation_id, finding_id=finding_id, paths=request.paths
            )
        except LookupError as exc:
            raise FindingNotFoundError(str(exc)) from exc
        except FindingHierarchyError as exc:
            raise FindingConflictError(str(exc)) from exc
        fields = get_active_finding_fields()
        return (await self._list_items_async(operation_id=operation_id, findings=[saved], fields=fields))[0]

    async def _list_items_async(
        self, *, operation_id: UUID, findings: Sequence[Finding], fields: FindingFields
    ) -> list[FindingListItem]:
        """
        Add each finding's evidence and sub-finding counts, derive whether each of its paths is complete, and label
        its values with ``fields``.

        Returns:
            list[FindingListItem]: The findings, in input order.
        """
        memory = CentralMemory.get_memory_instance()
        finding_ids = [finding.id for finding in findings]
        evidence_counts = await memory.get_finding_evidence_counts_async(finding_ids=finding_ids)
        child_counts = await memory.get_finding_child_counts_async(finding_ids=finding_ids)
        step_ids = list({step for finding in findings for path in finding.paths for step in path.steps})
        steps = await memory.get_findings_by_ids_async(operation_id=operation_id, finding_ids=step_ids)
        demonstrated = {step.id: step.demonstrated for step in steps}
        items = []
        for finding in findings:
            described = fields.describe_values(severity=finding.severity, field_values=finding.field_values)
            items.append(
                FindingListItem(
                    **finding.model_dump(exclude={"paths"}),
                    evidence_count=evidence_counts.get(finding.id, 0),
                    child_count=child_counts.get(finding.id, 0),
                    paths=tuple(
                        FindingPathItem(
                            **path.model_dump(),
                            complete=is_finding_path_complete(path=path, demonstrated=demonstrated),
                        )
                        for path in finding.paths
                    ),
                    rows=described.rows,
                    retired=described.retired,
                )
            )
        return items

    async def attach_finding_evidence_async(
        self, *, operation_id: UUID, finding_id: UUID, request: FindingEvidenceCreateRequest
    ) -> FindingEvidenceAttachResponse:
        """
        Link a saved attack result to a finding.

        The attack can belong to any Operation or none; linking never changes its attribution.

        Returns:
            FindingEvidenceAttachResponse: The evidence and whether it was newly linked.
        """
        await self.get_async(operation_id)
        await self._require_finding_async(operation_id=operation_id, finding_id=finding_id)
        await self._require_evidence_source_async(attack_result_id=request.attack_result_id)
        evidence = FindingEvidence(finding_id=finding_id, attack_result_id=request.attack_result_id)
        try:
            saved = await CentralMemory.get_memory_instance().add_finding_evidence_async(evidence=evidence)
        except LookupError as exc:
            raise FindingNotFoundError(str(exc)) from exc
        return FindingEvidenceAttachResponse(item=saved, created=saved.id == evidence.id)

    async def list_finding_evidence_async(
        self, *, operation_id: UUID, finding_id: UUID, limit: int, offset: int
    ) -> FindingEvidenceListResponse:
        """
        Read one page of a finding's evidence. Links whose attack result is gone are kept and marked unavailable.

        Each item shows its attack's current outcome and score, and the conversation holding that score.

        Returns:
            FindingEvidenceListResponse: The evidence with availability and attack context.
        """
        await self.get_async(operation_id)
        await self._require_finding_async(operation_id=operation_id, finding_id=finding_id)
        evidence = await CentralMemory.get_memory_instance().get_finding_evidence_async(
            finding_id=finding_id, limit=limit + 1, offset=offset
        )
        has_more = len(evidence) > limit
        return FindingEvidenceListResponse(
            items=await self._resolve_evidence_async(evidence=evidence[:limit]),
            has_more=has_more,
            next_offset=offset + limit if has_more else None,
        )

    async def get_finding_subtrees_async(self, *, operation_id: UUID, finding_ids: Sequence[UUID]) -> list[Finding]:
        """
        Read selected findings of an operation with all of their sub-findings, at any depth.

        Returns:
            list[Finding]: Each finding once, ordered as ``list_findings_async`` orders findings.

        Raises:
            OperationNotFoundError: If no operation has this ID.
            FindingNotFoundError: If a selected finding is not in the operation.
        """
        await self.get_async(operation_id)
        findings = await CentralMemory.get_memory_instance().get_finding_subtrees_async(
            operation_id=operation_id,
            finding_ids=finding_ids,
            severity_order=get_active_finding_fields().severity_order,
        )
        found = {finding.id for finding in findings}
        missing = next((finding_id for finding_id in finding_ids if finding_id not in found), None)
        if missing is not None:
            raise FindingNotFoundError(f"Finding '{missing}' not found in operation '{operation_id}'.")
        return findings

    async def get_finding_titles_async(self, *, operation_id: UUID, finding_ids: Sequence[UUID]) -> dict[UUID, str]:
        """
        Read the titles of an operation's findings. IDs that are not in the operation are omitted.

        Returns:
            dict[UUID, str]: Each found finding's title.
        """
        findings = await CentralMemory.get_memory_instance().get_findings_by_ids_async(
            operation_id=operation_id, finding_ids=finding_ids
        )
        return {finding.id: finding.title for finding in findings}

    async def get_findings_with_evidence_async(
        self, *, operation_id: UUID, finding_ids: Sequence[UUID]
    ) -> list[tuple[Finding, list[FindingEvidenceItem]]]:
        """
        Read selected findings of an operation, each with all its evidence as the evidence page shows it.

        Returns:
            list[tuple[Finding, list[FindingEvidenceItem]]]: Each finding with its evidence, newest evidence first,
                ordered as ``list_findings_async`` orders findings.

        Raises:
            OperationNotFoundError: If no operation has this ID.
            FindingNotFoundError: If a requested finding is not in the operation.
        """
        await self.get_async(operation_id)
        memory = CentralMemory.get_memory_instance()
        findings = await memory.get_findings_by_ids_async(
            operation_id=operation_id,
            finding_ids=finding_ids,
            severity_order=get_active_finding_fields().severity_order,
        )
        found = {finding.id for finding in findings}
        missing = next((finding_id for finding_id in finding_ids if finding_id not in found), None)
        if missing is not None:
            raise FindingNotFoundError(f"Finding '{missing}' not found in operation '{operation_id}'.")
        return await self.get_evidence_for_findings_async(findings=findings)

    async def get_evidence_for_findings_async(
        self, *, findings: Sequence[Finding]
    ) -> list[tuple[Finding, list[FindingEvidenceItem]]]:
        """
        Pair findings that were already read with all their evidence, as the evidence page shows it.

        The findings are kept as given, not read again, so a tree read in one snapshot stays consistent.

        Returns:
            list[tuple[Finding, list[FindingEvidenceItem]]]: Each finding in input order with its evidence, newest
                evidence first.
        """
        evidence = await CentralMemory.get_memory_instance().get_finding_evidence_for_findings_async(
            finding_ids=[finding.id for finding in findings]
        )
        resolved = await self._resolve_evidence_async(
            evidence=[item for finding in findings for item in evidence.get(finding.id, [])]
        )
        by_id = {item.item.id: item for item in resolved}
        return [(finding, [by_id[item.id] for item in evidence.get(finding.id, [])]) for finding in findings]

    async def _resolve_evidence_async(self, *, evidence: Sequence[FindingEvidence]) -> list[FindingEvidenceItem]:
        """
        Show each evidence link with its attack's current outcome, score, and conversation.

        Returns:
            list[FindingEvidenceItem]: The evidence in input order.
        """
        items: list[FindingEvidenceItem] = []
        for start in range(0, len(evidence), _EVIDENCE_BATCH_SIZE):
            batch = evidence[start : start + _EVIDENCE_BATCH_SIZE]
            items.extend(await self._resolve_evidence_batch_async(evidence=batch))
        return items

    async def _resolve_evidence_batch_async(self, *, evidence: Sequence[FindingEvidence]) -> list[FindingEvidenceItem]:
        memory = CentralMemory.get_memory_instance()
        attacks = await memory.get_attack_results_async(
            attack_result_ids=list({str(item.attack_result_id) for item in evidence}),
            result_selection=AttackResultSelection.ALL_RESULTS,
        )
        owners = {attack.attack_result_id: attack for attack in attacks}
        linked_ids = {attack.operation_id for attack in attacks if attack.operation_id is not None}
        operation_names = (
            {saved.id: saved.name for saved in await memory.get_operations_async(operation_ids=list(linked_ids))}
            if linked_ids
            else {}
        )
        conversations = await self._score_conversations_async(attacks=attacks)
        stats = await memory.get_conversation_stats_async(conversation_ids=list(set(conversations.values())))
        items = []
        for item in evidence:
            owner = owners.get(str(item.attack_result_id))
            if owner is None:
                items.append(
                    FindingEvidenceItem(
                        item=item, availability=EvidenceAvailability.UNAVAILABLE, scenario_result_id=None
                    )
                )
                continue
            conversation_id = conversations[owner.attack_result_id]
            available = conversation_id in stats and stats[conversation_id].message_count > 0
            items.append(
                FindingEvidenceItem(
                    item=item,
                    availability=EvidenceAvailability.AVAILABLE if available else EvidenceAvailability.UNAVAILABLE,
                    scenario_result_id=UUID(owner.attribution_parent_id) if owner.attribution_parent_id else None,
                    source_operation_id=owner.operation_id,
                    source_operation_name=(
                        operation_names.get(owner.operation_id) if owner.operation_id else owner.operation
                    ),
                    objective=owner.objective,
                    outcome=owner.outcome,
                    score=ScoreView.from_domain(owner.last_score, is_objective_score=True)
                    if owner.last_score
                    else None,
                    conversation_id=conversation_id,
                )
            )
        return items

    @staticmethod
    async def _score_conversations_async(*, attacks: Sequence[AttackResult]) -> dict[str, str]:
        """
        Find the conversation holding each attack's score, so the score shown and the transcript opened agree.

        Returns:
            dict[str, str]: By attack result ID, the active conversation holding its score, otherwise its main one.
        """
        piece_ids = [
            str(attack.last_score.message_piece_id)
            for attack in attacks
            if attack.last_score is not None and attack.last_score.message_piece_id is not None
        ]
        pieces = (
            await CentralMemory.get_memory_instance().get_message_pieces_async(prompt_ids=piece_ids)
            if piece_ids
            else []
        )
        scored_in: dict[str, str] = {str(piece.id): str(piece.conversation_id) for piece in pieces}
        conversations: dict[str, str] = {}
        for attack in attacks:
            score = attack.last_score
            scored = scored_in.get(str(score.message_piece_id)) if score is not None else None
            active = attack.get_active_conversation_ids()
            conversations[attack.attack_result_id] = (
                scored if scored is not None and scored in active else attack.conversation_id
            )
        return conversations

    async def detach_finding_evidence_async(self, *, operation_id: UUID, finding_id: UUID, evidence_id: UUID) -> None:
        """Unlink evidence, but only if it belongs to the requested finding."""
        await self.get_async(operation_id)
        await self._require_finding_async(operation_id=operation_id, finding_id=finding_id)
        try:
            await CentralMemory.get_memory_instance().delete_finding_evidence_async(
                finding_id=finding_id, evidence_id=evidence_id
            )
        except LookupError as exc:
            raise FindingEvidenceNotFoundError(str(exc)) from exc

    async def list_attack_findings_async(self, attack_result_id: UUID) -> AttackFindingListResponse:
        """
        Read every finding that links an attack as evidence, across all Operations.

        An attack with no linked findings, including one that is not saved yet, has an empty list.

        Returns:
            AttackFindingListResponse: The linked findings with their Operation names and evidence links.
        """
        memory = CentralMemory.get_memory_instance()
        linked = await memory.get_findings_for_attack_result_async(
            attack_result_id=attack_result_id, severity_order=get_active_finding_fields().severity_order
        )
        operation_ids = list({finding.operation_id for finding, _ in linked})
        operations = await memory.get_operations_async(operation_ids=operation_ids) if operation_ids else []
        names = {operation.id: operation.name for operation in operations}
        return AttackFindingListResponse(
            attack_result_id=attack_result_id,
            items=[
                AttackFindingItem(
                    **finding.model_dump(), operation_name=names.get(finding.operation_id, ""), evidence_id=evidence.id
                )
                for finding, evidence in linked
            ],
        )

    async def _require_finding_async(self, *, operation_id: UUID, finding_id: UUID) -> Finding:
        finding = await CentralMemory.get_memory_instance().get_finding_async(
            operation_id=operation_id, finding_id=finding_id
        )
        if finding is None:
            raise FindingNotFoundError(f"Finding '{finding_id}' not found in operation '{operation_id}'.")
        return finding

    async def _require_parent_async(self, *, operation_id: UUID, parent_id: UUID) -> None:
        if await CentralMemory.get_memory_instance().get_finding_async(operation_id=operation_id, finding_id=parent_id):
            return
        raise FindingNotFoundError(f"Parent finding '{parent_id}' not found in operation '{operation_id}'.")

    async def _new_evidence_async(self, *, finding_id: UUID, request: FindingCreateRequest) -> FindingEvidence | None:
        """
        Build the evidence to save with a new finding.

        Returns:
            FindingEvidence | None: The evidence, or None when the request names no attack result.
        """
        if request.attack_result_id is None:
            return None
        await self._require_evidence_source_async(attack_result_id=request.attack_result_id)
        return FindingEvidence(finding_id=finding_id, attack_result_id=request.attack_result_id)

    @staticmethod
    async def _require_evidence_source_async(*, attack_result_id: UUID) -> None:
        """
        Check that a saved attack result exists and has saved messages.

        The attack can belong to any Operation or none; linking never changes its attribution.

        Raises:
            FindingEvidenceNotFoundError: If the attack result or its messages are missing.
        """
        memory = CentralMemory.get_memory_instance()
        attacks = await memory.get_attack_results_async(attack_result_ids=[str(attack_result_id)])
        if not attacks:
            raise FindingEvidenceNotFoundError("The attack result does not exist.")
        stats = await memory.get_conversation_stats_async(
            conversation_ids=list(attacks[0].get_active_conversation_ids())
        )
        if not any(stat.message_count > 0 for stat in stats.values()):
            raise FindingEvidenceNotFoundError("The attack result has no saved messages.")

    async def update_finding_async(
        self, *, operation_id: UUID, finding_id: UUID, request: FindingUpdateRequest
    ) -> Finding:
        """
        Replace a finding's current field values within an existing operation. A finding moves with its sub-findings.

        A current field left out is cleared. Values of fields that are no longer configured are kept and can't
        change; list them in ``remove_retired_keys`` to delete them. A value listed in ``keep_retired_keys`` is
        kept even if its field is configured again. Values that haven't changed may use options that no longer
        exist. The request must carry the version read when editing began as ``expected_version``.

        Returns:
            Finding: The updated finding.

        Raises:
            FindingNotFoundError: If the finding or its new parent is missing or belongs to another operation.
            FindingConflictError: If the finding would move while its parent's paths use it, or under itself or one
                of its sub-findings, or the edited version is stale.
            FindingValuesError: If ``remove_retired_keys`` lists a key that isn't a retired value of the finding
                or that is also sent, or the values do not fit the active finding fields.
        """
        await self.get_async(operation_id)
        stored = await self._require_finding_async(operation_id=operation_id, finding_id=finding_id)
        if stored.version != request.expected_version:
            raise FindingConflictError(_STALE_FINDING_EDIT)
        replacement = get_active_finding_fields().apply_edit(
            stored=stored,
            edit=request,
            keep_retired_keys=request.keep_retired_keys,
            remove_retired_keys=request.remove_retired_keys,
        )
        if request.parent_finding_id is not None:
            await self._require_parent_async(operation_id=operation_id, parent_id=request.parent_finding_id)
        try:
            return await CentralMemory.get_memory_instance().update_finding_async(
                operation_id=operation_id,
                finding_id=finding_id,
                request=replacement,
                expected_version=request.expected_version,
            )
        except LookupError as exc:
            raise FindingNotFoundError(str(exc)) from exc
        except FindingHierarchyError as exc:
            raise FindingConflictError(str(exc)) from exc
        except StaleDataError as exc:
            raise FindingConflictError(_STALE_FINDING_EDIT) from exc

    async def delete_finding_async(self, *, operation_id: UUID, finding_id: UUID) -> None:
        """
        Permanently remove a finding within an existing operation, with all of its sub-findings and their evidence.

        Raises:
            FindingNotFoundError: If the finding is missing or belongs to another operation.
            FindingConflictError: If the finding is a step of its parent's paths.
        """
        await self.get_async(operation_id)
        try:
            await CentralMemory.get_memory_instance().delete_finding_async(
                operation_id=operation_id, finding_id=finding_id
            )
        except LookupError as exc:
            raise FindingNotFoundError(str(exc)) from exc
        except FindingHierarchyError as exc:
            raise FindingConflictError(str(exc)) from exc
