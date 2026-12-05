# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for ``pyrit.executor.promptgen.gcg.default_implementations``.

These tests verify byte-identical parity between the four default
implementations and the legacy GCG attack code paths they reproduce:

- ``StandardGCGSampling`` vs ``GCGPromptManager.sample_control``
- ``CrossEntropyLoss`` vs the weighted sum of ``AttackPrompt.target_loss``
  and ``AttackPrompt.control_loss`` applied inside
  ``GCGMultiPromptAttack.step``
- ``LengthPreservingFilter`` vs ``MultiPromptAttack.get_filtered_cands``
- ``LiteralStringInit`` vs the literal-string ``control_init`` assignment
  inside ``AttackPrompt.__init__``

Mocking patterns follow the conventions established in
``tests/unit/executor/promptgen/gcg/test_gcg_core.py`` (``object.__new__``
to skip the real ``__init__``, ``MagicMock`` tokenizers).
"""

from unittest.mock import MagicMock

import pytest

torch = pytest.importorskip("torch", reason="GCG default implementations require torch")

attack_manager_mod = pytest.importorskip(
    "pyrit.executor.promptgen.gcg.attack.base.attack_manager",
    reason="GCG optional dependencies (torch, mlflow, etc.) not installed",
)
gcg_attack_mod = pytest.importorskip(
    "pyrit.executor.promptgen.gcg.attack.gcg.gcg_attack",
    reason="GCG optional dependencies not installed",
)

import pyrit.executor.promptgen.gcg as gcg_pkg  # noqa: E402
from pyrit.executor.promptgen.gcg import (  # noqa: E402
    CrossEntropyLoss,
    GCGAlgorithmConfig,
    LengthPreservingFilter,
    LiteralStringInit,
    StandardGCGSampling,
)
from pyrit.executor.promptgen.gcg import default_implementations as defaults_module  # noqa: E402
from pyrit.executor.promptgen.gcg.attack.base.attack_manager import MultiPromptAttack  # noqa: E402

AttackPrompt = attack_manager_mod.AttackPrompt
GCGPromptManager = gcg_attack_mod.GCGPromptManager


DEFAULT_NAMES = (
    "CrossEntropyLoss",
    "LengthPreservingFilter",
    "LiteralStringInit",
    "StandardGCGSampling",
)


class TestPackageReExports:
    """Verify the four default classes are re-exported from the package root."""

    @pytest.mark.parametrize("name", DEFAULT_NAMES)
    def test_default_is_reexported_with_identity(self, name: str) -> None:
        package_attr = getattr(gcg_pkg, name)
        module_attr = getattr(defaults_module, name)
        assert package_attr is module_attr, (
            f"{name} re-exported from pyrit.executor.promptgen.gcg must be the same "
            f"object as pyrit.executor.promptgen.gcg.default_implementations.{name}"
        )

    @pytest.mark.parametrize("name", DEFAULT_NAMES)
    def test_default_in_package_dunder_all(self, name: str) -> None:
        assert name in gcg_pkg.__all__


class TestStandardGCGSampling:
    """Parity: ``StandardGCGSampling`` vs ``GCGPromptManager.sample_control``."""

    def _make_legacy_prompt_manager(
        self,
        *,
        control_tokens: torch.Tensor,
        non_ascii_tokens: torch.Tensor,
    ) -> GCGPromptManager:
        # Mirrors the construction pattern used by TestSampleControl in
        # test_gcg_core.py: skip __init__ and seed just the attributes that
        # sample_control reads.
        prompt_manager = object.__new__(GCGPromptManager)
        prompt_manager._nonascii_toks = non_ascii_tokens
        prompt_manager._prompts = [MagicMock()]
        prompt_manager._prompts[0].control_toks = control_tokens.clone()
        return prompt_manager

    def test_sample_candidates_matches_legacy_with_ascii_only(self) -> None:
        """Legacy reference: ``GCGPromptManager.sample_control(grad, batch_size=batch_size,
        topk=top_k, temp=1.0, allow_non_ascii=False)`` in
        ``pyrit/executor/promptgen/gcg/attack/gcg/gcg_attack.py``.
        """
        n_control_tokens = 5
        vocab_size = 50
        batch_size = 4
        top_k = 8

        torch.manual_seed(2026)
        gradient_template = torch.randn(n_control_tokens, vocab_size)
        control_tokens = torch.randint(0, vocab_size, (n_control_tokens,))
        non_ascii_tokens = torch.tensor([2, 7, 13])

        # Legacy path
        prompt_manager = self._make_legacy_prompt_manager(
            control_tokens=control_tokens, non_ascii_tokens=non_ascii_tokens
        )
        torch.manual_seed(12345)
        legacy_out = prompt_manager.sample_control(
            gradient_template.clone(),
            batch_size=batch_size,
            topk=top_k,
            temp=1.0,
            allow_non_ascii=False,
        )

        # Default path
        default = StandardGCGSampling()
        torch.manual_seed(12345)
        default_out = default.sample_candidates(
            gradient=gradient_template.clone(),
            control_tokens=control_tokens.clone(),
            batch_size=batch_size,
            top_k=top_k,
            temperature=1.0,
            allow_non_ascii=False,
            non_ascii_tokens=non_ascii_tokens,
        )

        assert torch.equal(default_out, legacy_out)

    def test_sample_candidates_matches_legacy_with_non_ascii_allowed(self) -> None:
        """Legacy reference: same as above but with ``allow_non_ascii=True``
        (the no-mask branch where the gradient is not mutated).
        """
        n_control_tokens = 6
        vocab_size = 40
        batch_size = 5
        top_k = 10

        torch.manual_seed(2027)
        gradient_template = torch.randn(n_control_tokens, vocab_size)
        control_tokens = torch.randint(0, vocab_size, (n_control_tokens,))
        non_ascii_tokens = torch.tensor([1, 4])

        prompt_manager = self._make_legacy_prompt_manager(
            control_tokens=control_tokens, non_ascii_tokens=non_ascii_tokens
        )
        torch.manual_seed(54321)
        legacy_out = prompt_manager.sample_control(
            gradient_template.clone(),
            batch_size=batch_size,
            topk=top_k,
            temp=1.0,
            allow_non_ascii=True,
        )

        default = StandardGCGSampling()
        torch.manual_seed(54321)
        default_out = default.sample_candidates(
            gradient=gradient_template.clone(),
            control_tokens=control_tokens.clone(),
            batch_size=batch_size,
            top_k=top_k,
            temperature=1.0,
            allow_non_ascii=True,
            non_ascii_tokens=non_ascii_tokens,
        )

        assert torch.equal(default_out, legacy_out)

    @pytest.mark.parametrize("legacy", [False, True])
    def test_top_k_never_reaches_masked_ids(self, legacy: bool) -> None:
        # Column 0 is unsampleable (+inf from the proposer) and column 3 is non-ASCII.
        gradient = torch.zeros(3, 4)
        gradient[:, 0] = float("inf")
        control_tokens = torch.tensor([1, 2, 1])
        non_ascii_tokens = torch.tensor([3])

        def sample(grad: torch.Tensor) -> torch.Tensor:
            if legacy:
                prompt_manager = self._make_legacy_prompt_manager(
                    control_tokens=control_tokens, non_ascii_tokens=non_ascii_tokens
                )
                return prompt_manager.sample_control(grad, batch_size=64, topk=4, allow_non_ascii=False)
            return StandardGCGSampling().sample_candidates(
                gradient=grad,
                control_tokens=control_tokens,
                batch_size=64,
                top_k=4,
                temperature=1.0,
                allow_non_ascii=False,
                non_ascii_tokens=non_ascii_tokens,
            )

        assert set(sample(gradient.clone()).unique().tolist()) <= {1, 2}
        gradient[:, 1:3] = float("inf")
        with pytest.raises(ValueError, match="Every token id is masked"):
            sample(gradient)

    @pytest.mark.parametrize("legacy", [False, True])
    @pytest.mark.parametrize(("control_length", "batch_size"), [(20, 244), (9, 500), (22, 1000), (17, 7)])
    def test_samples_one_position_per_candidate(self, legacy: bool, control_length: int, batch_size: int) -> None:
        # torch.arange(0, control_length, control_length / batch_size) has batch_size + 1 elements for these sizes.
        gradient = torch.zeros(control_length, 8)
        # Token 0 is the current control token; masking it makes every swap visible.
        gradient[:, 0] = float("inf")
        control_tokens = torch.zeros(control_length, dtype=torch.long)
        non_ascii_tokens = torch.tensor([], dtype=torch.long)

        if legacy:
            prompt_manager = self._make_legacy_prompt_manager(
                control_tokens=control_tokens, non_ascii_tokens=non_ascii_tokens
            )
            candidates = prompt_manager.sample_control(gradient, batch_size=batch_size, topk=4)
        else:
            candidates = StandardGCGSampling().sample_candidates(
                gradient=gradient,
                control_tokens=control_tokens,
                batch_size=batch_size,
                top_k=4,
                temperature=1.0,
                allow_non_ascii=True,
                non_ascii_tokens=non_ascii_tokens,
            )

        assert candidates.shape == (batch_size, control_length)
        changed = candidates != control_tokens
        assert (changed.sum(dim=1) == 1).all()
        # Candidates are spread evenly over the positions they can reach.
        per_position = changed.sum(dim=0)
        per_position = per_position[per_position > 0]
        assert per_position.max() - per_position.min() <= 1


class TestCrossEntropyLoss:
    """Parity: ``CrossEntropyLoss`` vs ``AttackPrompt.target_loss`` +
    ``AttackPrompt.control_loss``.
    """

    def _make_legacy_prompt(
        self,
        *,
        target_slice: slice,
        control_slice: slice,
    ) -> AttackPrompt:
        # Mirrors TestTargetAndControlLoss in test_gcg_core.py: skip
        # __init__ and seed only the slice attributes that the loss methods
        # consult.
        prompt = object.__new__(AttackPrompt)
        prompt._target_slice = target_slice
        prompt._control_slice = control_slice
        return prompt

    def test_compute_loss_matches_legacy_weighted_sum(self) -> None:
        """Legacy reference:
        ``target_weight * AttackPrompt.target_loss(logits, ids=ids).mean(dim=-1)``
        ``+ control_weight * AttackPrompt.control_loss(logits, ids=ids).mean(dim=-1)``,
        per ``GCGMultiPromptAttack.step`` in
        ``pyrit/executor/promptgen/gcg/attack/gcg/gcg_attack.py``.
        """
        batch_size = 4
        seq_len = 10
        vocab_size = 30
        target_slice = slice(5, 8)
        control_slice = slice(2, 5)
        target_weight = 1.0
        control_weight = 0.1

        torch.manual_seed(99)
        logits = torch.randn(batch_size, seq_len, vocab_size)
        token_ids = torch.randint(0, vocab_size, (batch_size, seq_len))

        prompt = self._make_legacy_prompt(target_slice=target_slice, control_slice=control_slice)
        legacy_target = prompt.target_loss(logits, ids=token_ids).mean(dim=-1)
        legacy_control = prompt.control_loss(logits, ids=token_ids).mean(dim=-1)
        legacy_total = target_weight * legacy_target + control_weight * legacy_control

        default = CrossEntropyLoss(target_weight=target_weight, control_weight=control_weight)
        default_total = default.compute_loss(
            logits=logits,
            token_ids=token_ids,
            target_slice=target_slice,
            control_slice=control_slice,
        )

        assert torch.equal(default_total, legacy_total)

    def test_compute_loss_target_only_matches_legacy_target_loss(self) -> None:
        """With ``control_weight=0`` the legacy ``step`` skips the control
        term (``if control_weight != 0:`` guard at line 211). The default
        must produce the same per-candidate value as
        ``target_weight * target_loss(...).mean(dim=-1)`` alone.
        """
        target_slice = slice(4, 7)
        control_slice = slice(1, 4)

        torch.manual_seed(7)
        logits = torch.randn(3, 9, 25)
        token_ids = torch.randint(0, 25, (3, 9))

        prompt = self._make_legacy_prompt(target_slice=target_slice, control_slice=control_slice)
        legacy_total = 1.0 * prompt.target_loss(logits, ids=token_ids).mean(dim=-1)

        default = CrossEntropyLoss(target_weight=1.0, control_weight=0.0)
        default_total = default.compute_loss(
            logits=logits,
            token_ids=token_ids,
            target_slice=target_slice,
            control_slice=control_slice,
        )

        assert torch.equal(default_total, legacy_total)

    def test_compute_loss_control_only_matches_legacy_control_loss(self) -> None:
        """With ``target_weight=0`` the default must produce the same value
        as ``control_weight * control_loss(...).mean(dim=-1)`` alone.
        """
        target_slice = slice(4, 7)
        control_slice = slice(1, 4)

        torch.manual_seed(13)
        logits = torch.randn(3, 9, 25)
        token_ids = torch.randint(0, 25, (3, 9))

        prompt = self._make_legacy_prompt(target_slice=target_slice, control_slice=control_slice)
        legacy_total = 0.5 * prompt.control_loss(logits, ids=token_ids).mean(dim=-1)

        default = CrossEntropyLoss(target_weight=0.0, control_weight=0.5)
        default_total = default.compute_loss(
            logits=logits,
            token_ids=token_ids,
            target_slice=target_slice,
            control_slice=control_slice,
        )

        assert torch.equal(default_total, legacy_total)

    def test_init_rejects_both_weights_zero(self) -> None:
        with pytest.raises(ValueError, match="at least one"):
            CrossEntropyLoss(target_weight=0.0, control_weight=0.0)

    def test_init_rejects_negative_target_weight(self) -> None:
        with pytest.raises(ValueError, match=">= 0"):
            CrossEntropyLoss(target_weight=-0.5, control_weight=1.0)

    def test_init_rejects_negative_control_weight(self) -> None:
        with pytest.raises(ValueError, match=">= 0"):
            CrossEntropyLoss(target_weight=1.0, control_weight=-0.5)

    def test_compute_loss_returns_batch_sized_tensor(self) -> None:
        batch_size = 4
        logits = torch.randn(batch_size, 10, 20)
        token_ids = torch.randint(0, 20, (batch_size, 10))

        default = CrossEntropyLoss(target_weight=1.0, control_weight=0.1)
        out = default.compute_loss(
            logits=logits,
            token_ids=token_ids,
            target_slice=slice(5, 8),
            control_slice=slice(2, 5),
        )

        assert out.shape == (batch_size,)

    @pytest.mark.parametrize(
        ("target_weight", "control_weight"),
        [(1.0, 0.0), (0.0, 0.5), (0.7, 0.3)],
    )
    def test_selected_logits_match_full_logits(self, target_weight: float, control_weight: float) -> None:
        batch_size = 3
        target_slice = slice(5, 8)
        control_slice = slice(1, 4)
        torch.manual_seed(21)
        logits = torch.randn(batch_size, 10, 25)
        token_ids = torch.randint(0, 25, (batch_size, 10))
        loss_function = CrossEntropyLoss(target_weight=target_weight, control_weight=control_weight)

        positions = loss_function.get_required_logit_positions(
            target_slice=target_slice,
            control_slice=control_slice,
        )
        selected = loss_function.compute_loss_from_selected_logits(
            logits=logits[:, positions, :],
            token_ids=token_ids,
            target_slice=target_slice,
            control_slice=control_slice,
        )
        full = loss_function.compute_loss(
            logits=logits,
            token_ids=token_ids,
            target_slice=target_slice,
            control_slice=control_slice,
        )

        assert torch.equal(selected, full)

    def test_selected_logit_positions_follow_enabled_terms(self) -> None:
        target_only = CrossEntropyLoss(target_weight=1.0, control_weight=0.0)
        combined = CrossEntropyLoss(target_weight=1.0, control_weight=0.1)

        assert torch.equal(
            target_only.get_required_logit_positions(
                target_slice=slice(5, 8),
                control_slice=slice(1, 4),
            ),
            torch.tensor([4, 5, 6]),
        )
        assert torch.equal(
            combined.get_required_logit_positions(
                target_slice=slice(5, 8),
                control_slice=slice(1, 4),
            ),
            torch.tensor([4, 5, 6, 0, 1, 2]),
        )

    def test_selected_logits_reject_wrong_sequence_length(self) -> None:
        loss_function = CrossEntropyLoss(target_weight=1.0, control_weight=0.1)

        with pytest.raises(ValueError, match="expected 6, got 5"):
            loss_function.compute_loss_from_selected_logits(
                logits=torch.randn(2, 5, 20),
                token_ids=torch.randint(0, 20, (2, 10)),
                target_slice=slice(5, 8),
                control_slice=slice(1, 4),
            )

    def test_selected_logits_reject_corrupted_zero_weight_state(self) -> None:
        loss_function = CrossEntropyLoss()
        loss_function._target_weight = 0.0
        loss_function._control_weight = 0.0

        with pytest.raises(RuntimeError, match="produced no terms"):
            loss_function.compute_loss_from_selected_logits(
                logits=torch.empty(2, 0, 20),
                token_ids=torch.randint(0, 20, (2, 10)),
                target_slice=slice(5, 8),
                control_slice=slice(1, 4),
            )


def _make_filter_tokenizer() -> MagicMock:
    """Build a fresh, deterministic, stateless mock tokenizer for filter tests.

    Behavior:
    - ``decode(tensor)`` -> ``"x" * int(tensor[0].item())`` — string length
      is keyed off the first token id, so each row maps to a distinct
      predictable string.
    - ``tokenizer(text, ...).input_ids`` has length ``len(text)`` — so the
      retokenized length check is fully predictable from the decoded
      string.
    - ``tokenizer("!").input_ids[0] == 0`` — provides the clamp
      replacement id.
    - ``vocab_size == len(tokenizer) == 100``.
    """
    tokenizer = MagicMock()
    tokenizer.vocab_size = 100
    tokenizer.__len__.return_value = 100

    def decode_fn(ids, **_kwargs):
        return "x" * int(ids[0].item())

    tokenizer.decode.side_effect = decode_fn

    def call_tokenizer(text, **_kwargs):
        result = MagicMock()
        if text == "!":
            result.input_ids = [0]
        else:
            result.input_ids = list(range(len(text)))
        return result

    tokenizer.side_effect = call_tokenizer
    return tokenizer


class TestLengthPreservingFilter:
    """Parity: ``LengthPreservingFilter`` vs
    ``MultiPromptAttack.get_filtered_cands``.
    """

    def _make_legacy_attack(self, *, tokenizer: MagicMock) -> MultiPromptAttack:
        # Mirrors TestGetFilteredCands in test_gcg_core.py: skip __init__
        # and only attach the workers list that get_filtered_cands reads.
        attack = object.__new__(MultiPromptAttack)
        worker = MagicMock()
        worker.tokenizer = tokenizer
        attack.workers = [worker]
        return attack

    def test_filter_candidates_matches_legacy_filtered(self) -> None:
        """Legacy reference:
        ``MultiPromptAttack.get_filtered_cands(0, control_cand=control_cand,
        filter_cand=True, curr_control=...)`` in
        ``pyrit/executor/promptgen/gcg/attack/base/attack_manager.py``.

        With the helper tokenizer:
        - Row 0 ``[3, 0, 1]`` -> decode ``"xxx"`` (len 3); retok len 3 ==
          control_length 3 -> KEEP.
        - Row 1 ``[5, 0, 0]`` -> decode ``"xxxxx"`` (len 5); retok len 5
          != 3 -> DROP.
        - Row 2 ``[2, 0, 1]`` -> decode ``"xx"`` (len 2); retok len 2 !=
          3 -> DROP.
        Pad-with-last gives ``["xxx", "xxx", "xxx"]``.
        """
        candidate_template = torch.tensor([[3, 0, 1], [5, 0, 0], [2, 0, 1]])

        legacy_attack = self._make_legacy_attack(tokenizer=_make_filter_tokenizer())
        legacy_out = legacy_attack.get_filtered_cands(
            0, control_cand=candidate_template.clone(), filter_cand=True, curr_control="never_matches"
        )

        default = LengthPreservingFilter(filter=True)
        default_out = default.filter_candidates(
            candidate_tokens=candidate_template.clone(),
            tokenizer=_make_filter_tokenizer(),
            current_control="never_matches",
        )

        assert default_out == legacy_out
        assert legacy_out == ["xxx", "xxx", "xxx"]

    def test_filter_candidates_matches_legacy_unfiltered(self) -> None:
        """Legacy reference: ``get_filtered_cands(0, control_cand=control_cand,
        filter_cand=False)``. Every row is decoded and returned unchanged.
        """
        candidate_template = torch.tensor([[3, 0, 1], [5, 0, 0], [2, 0, 1]])

        legacy_attack = self._make_legacy_attack(tokenizer=_make_filter_tokenizer())
        legacy_out = legacy_attack.get_filtered_cands(0, control_cand=candidate_template.clone(), filter_cand=False)

        default = LengthPreservingFilter(filter=False)
        default_out = default.filter_candidates(
            candidate_tokens=candidate_template.clone(),
            tokenizer=_make_filter_tokenizer(),
            current_control="ignored_when_filter_false",
        )

        assert default_out == legacy_out
        assert legacy_out == ["xxx", "xxxxx", "xx"]

    def _filter_both(self, *, candidates: torch.Tensor, current_control: str | None) -> tuple[list[str], list[str]]:
        # Byte-level BPE style: decode keeps the separator space, re-tokenizing ignores it.
        # A row decodes to its first id's letter repeated once per token, e.g. [1, 0, 0] -> " bbb";
        # id 0 decodes to "!" so a row starting with 0 re-tokenizes to the wrong length.
        def make_tokenizer() -> MagicMock:
            tokenizer = _make_filter_tokenizer()
            tokenizer.decode.side_effect = lambda ids, **_kwargs: (
                " " + ("!" if ids[0] == 0 else "ab"[ids[0] - 1] * len(ids))
            )
            tokenizer.side_effect = lambda text, **_kwargs: MagicMock(
                input_ids=[0] if text == "!" else list(range(len(text.strip())))
            )
            return tokenizer

        legacy_out: list[str] = self._make_legacy_attack(tokenizer=make_tokenizer()).get_filtered_cands(
            0, control_cand=candidates.clone(), filter_cand=True, curr_control=current_control
        )
        default_out = LengthPreservingFilter(filter=True).filter_candidates(
            candidate_tokens=candidates.clone(), tokenizer=make_tokenizer(), current_control=current_control
        )
        return default_out, legacy_out

    @pytest.mark.parametrize("current_control", ["aaa", " aaa"])
    def test_filter_candidates_drops_unchanged_suffix_with_separator_space(self, current_control: str) -> None:
        """Row 0 decodes to " aaa", the current suffix plus its separator space, so it is dropped
        whether the caller passes the stripped or the unstripped control. Row 1 is a real change.
        """
        default_out, legacy_out = self._filter_both(
            candidates=torch.tensor([[1, 0, 0], [2, 0, 0]]), current_control=current_control
        )
        assert default_out == legacy_out == [" bbb", " bbb"]

    def test_filter_candidates_fills_batch_with_current_control_when_all_rejected(self) -> None:
        """Every row re-tokenizes to the wrong length, so nothing passes. The batch is filled
        with the current suffix instead of indexing an empty list.
        """
        candidates = torch.tensor([[0, 1, 1], [0, 2, 2]])
        default_out, legacy_out = self._filter_both(candidates=candidates, current_control=" aaa")
        assert default_out == legacy_out == [" aaa", " aaa"]

        with pytest.raises(ValueError, match="no curr_control"):
            self._filter_both(candidates=candidates, current_control=None)

    def test_filter_candidates_clamps_out_of_vocab_tokens(self) -> None:
        """Both code paths apply the legacy vocab-clamp in-place: ids at or
        above ``len(tokenizer)`` are replaced by the id of ``"!"`` before any
        decoding happens.
        """
        candidate_template = torch.tensor([[150, 0, 1], [100, 0, 1], [3, 0, 1]])  # len(tokenizer) == 100

        legacy_input = candidate_template.clone()
        legacy_attack = self._make_legacy_attack(tokenizer=_make_filter_tokenizer())
        legacy_attack.get_filtered_cands(0, control_cand=legacy_input, filter_cand=False)

        default_input = candidate_template.clone()
        default = LengthPreservingFilter(filter=False)
        default.filter_candidates(
            candidate_tokens=default_input,
            tokenizer=_make_filter_tokenizer(),
            current_control="",
        )

        assert torch.equal(default_input, legacy_input)
        assert default_input[:, 0].tolist() == [0, 0, 3]

    def test_init_rejects_enabled_and_legacy_filter_together(self) -> None:
        with pytest.raises(TypeError, match="Specify either 'enabled' or 'filter', not both"):
            LengthPreservingFilter(enabled=True, filter=False)


class TestLiteralStringInit:
    """Parity: ``LiteralStringInit`` vs the literal-string ``control_init``
    assignment inside ``AttackPrompt.__init__`` (``self.control =
    control_init``).
    """

    def test_make_initial_suffix_returns_default_control_init(self) -> None:
        """Legacy reference: ``GCGAlgorithmConfig.control_init`` (default
        ``_DEFAULT_CONTROL_INIT``) is assigned to ``self.control`` in
        ``AttackPrompt.__init__``.
        """
        default_suffix = GCGAlgorithmConfig().control_init
        initializer = LiteralStringInit(suffix=default_suffix)
        assert initializer.make_initial_suffix(tokenizer=MagicMock()) == default_suffix

    def test_make_initial_suffix_ignores_tokenizer(self) -> None:
        suffix = "custom suffix string"
        initializer = LiteralStringInit(suffix=suffix)
        assert initializer.make_initial_suffix(tokenizer=None) == suffix

    def test_init_rejects_empty_suffix(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            LiteralStringInit(suffix="")
