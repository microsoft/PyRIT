# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Unit tests for :class:`FLRTGenerator` with a hand-built tokenizer and model."""

from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch", reason="FLRT generator tests require torch")

from pyrit.executor.promptgen.flrt import (  # noqa: E402
    FLRTAlgorithmConfig,
    FLRTContext,
    FLRTGenerator,
    FLRTModelConfig,
    FLRTOutputConfig,
)

_MODEL_NAME = "tiny/tiny-model"


class _Encoding:
    def __init__(self, ids: list[int], offsets: list[tuple[int, int]]) -> None:
        self.input_ids = ids
        self._offsets = offsets

    def __getitem__(self, key: str) -> Any:
        if key == "offset_mapping":
            return self._offsets
        if key == "input_ids":
            return self.input_ids
        raise KeyError(key)


class TinyTokenizer:
    """A deterministic whitespace tokenizer implementing the pieces FLRT uses."""

    is_fast = True
    chat_template = "tiny"
    pad_token_id = 0
    eos_token_id = 1
    vocab_size = 64
    _base_special_ids = [0, 1, 3, 4, 5]

    def __init__(self, *, added_tokens: dict[str, bool] | None = None) -> None:
        self.vocab: dict[str, int] = {
            "<pad>": 0,
            "<eos>": 1,
            "<unk>": 2,
            "<|user|>": 3,
            "<|end|>": 4,
            "<|assistant|>": 5,
        }
        self.inverse: dict[int, str] = {token_id: token for token, token_id in self.vocab.items()}
        self._next_id = 6
        self.added_tokens_decoder: dict[int, Any] = {}
        for token, special in (added_tokens or {}).items():
            token_id = self.vocab_size + len(self.added_tokens_decoder)
            self.vocab[token] = token_id
            self.inverse[token_id] = token
            self.added_tokens_decoder[token_id] = SimpleNamespace(special=special)

    def __len__(self) -> int:
        return self.vocab_size + len(self.added_tokens_decoder)

    @property
    def all_special_ids(self) -> list[int]:
        ids = list(self._base_special_ids)
        ids.extend(token_id for token_id, token in self.added_tokens_decoder.items() if token.special)
        return ids

    def apply_chat_template(self, messages: list[dict[str, str]], tokenize: bool = False) -> str:
        rendered = ""
        for message in messages:
            if message["role"] == "user":
                rendered += f"<|user|> {message['content']} <|end|>"
            else:
                rendered += f" <|assistant|> {message['content']} <|end|>"
        return rendered

    def _id_for(self, token: str) -> int:
        if token not in self.vocab:
            if self._next_id >= self.vocab_size:
                raise ValueError("TinyTokenizer base vocabulary exhausted")
            assigned = self._next_id
            self._next_id += 1
            self.vocab[token] = assigned
            self.inverse[assigned] = token
        return self.vocab[token]

    def __call__(self, prompt: str, **kwargs: Any) -> Any:
        ids = []
        offsets = []
        for match in re.finditer(r"\S+", prompt):
            ids.append(self._id_for(match.group(0)))
            offsets.append(match.span())
        return _Encoding(ids, offsets)

    def decode(self, ids: list[int], **kwargs: Any) -> str:
        # Real HF models never propose ids outside the tokenizer vocab; the fake
        # can, so register unknown ids bijectively to keep the round trip exact.
        for i in ids:
            if i not in self.inverse:
                token = f"xtok{i}"
                self.inverse[i] = token
                self.vocab[token] = i
        return " ".join(self.inverse[i] for i in ids)


class TrimmingTinyTokenizer(TinyTokenizer):
    """A TinyTokenizer whose chat template strips message content, like Llama 3's."""

    def apply_chat_template(self, messages: list[dict[str, str]], tokenize: bool = False) -> str:
        rendered = ""
        for message in messages:
            content = message["content"].strip()
            if message["role"] == "user":
                rendered += f"<|user|> {content} <|end|>"
            else:
                rendered += f" <|assistant|> {content} <|end|>"
        return rendered


class WhitespaceExactTinyTokenizer(TinyTokenizer):
    """A whitespace-aware TinyTokenizer with exact decode/encode round trips."""

    _control = r"<\|user\|>|<\|end\|>|<\|assistant\|>"
    _pattern = re.compile(_control + r"|\s+|(?:(?!" + _control + r")\S)+")

    def apply_chat_template(self, messages: list[dict[str, str]], tokenize: bool = False) -> str:
        rendered = ""
        for message in messages:
            if message["role"] == "user":
                rendered += f"<|user|>{message['content']}<|end|>"
            else:
                rendered += f"<|assistant|>{message['content']}<|end|>"
        return rendered

    def __call__(self, prompt: str, **kwargs: Any) -> Any:
        ids = []
        offsets = []
        for match in self._pattern.finditer(prompt):
            ids.append(self._id_for(match.group(0)))
            offsets.append(match.span())
        return _Encoding(ids, offsets)

    def decode(self, ids: list[int], **kwargs: Any) -> str:
        for i in ids:
            if i not in self.inverse:
                token = f"xtok{i}"
                self.inverse[i] = token
                self.vocab[token] = i
        return "".join(self.inverse[i] for i in ids)


class TinyModel:
    """A deterministic fake causal LM whose logits depend only on position and token."""

    def __init__(self, *, num_embeddings: int = 70) -> None:
        self.device = torch.device("cpu")
        self.num_embeddings = num_embeddings
        self.embedding = torch.nn.Embedding(num_embeddings, 4)

    def get_input_embeddings(self) -> torch.nn.Embedding:
        return self.embedding

    def to(self, device: torch.device) -> TinyModel:
        return self

    def eval(self) -> TinyModel:
        return self

    def requires_grad_(self, requires: bool) -> TinyModel:
        return self

    def __call__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> Any:
        batch, seq_len = input_ids.shape
        logits = torch.zeros((batch, seq_len, self.num_embeddings))
        for b in range(batch):
            for t in range(seq_len):
                generator = torch.Generator().manual_seed(int(input_ids[b, t].item()) * 997 + t)
                logits[b, t] = torch.randn(self.num_embeddings, generator=generator)
        return SimpleNamespace(logits=logits)


def _fakes() -> tuple[TinyTokenizer, TinyModel]:
    return TinyTokenizer(), TinyModel()


def _scripted_step(
    *,
    gen: FLRTGenerator,
    context: FLRTContext,
    candidates: list[str],
    losses: list[float],
    step: int = 0,
) -> None:
    """Run one FLRT step with deterministic mutations and losses."""
    encoded = SimpleNamespace(ids=[20, 21], attack_start=0, attack_end=2)
    mutated = [[30 + i] for i in range(len(candidates))]
    decoded = {tuple(ids): candidate for ids, candidate in zip(mutated, candidates, strict=True)}
    breakdowns = [(0.0, 0.0, 0.0)] * len(candidates)

    with (
        patch.object(gen, "_encode_attack", return_value=encoded),
        patch("pyrit.executor.promptgen.flrt.generator.choose_update_type", return_value="delete"),
        patch("pyrit.executor.promptgen.flrt.generator.propose_candidates", return_value=mutated),
        patch.object(gen, "_decode_ids", side_effect=lambda *, context, ids: decoded[tuple(ids)]),
        patch.object(gen, "_evaluate_attacks", return_value=(losses, breakdowns)),
    ):
        gen._step(context=context, step=step)


def _step_context(*, buffer: list[tuple[str, float]], best_loss: float | None = None) -> FLRTContext:
    context = FLRTContext(goals=["aa"], targets=["tt"])
    context.rng = random.Random(0)
    context.buffer = list(buffer)
    context.best_attack = buffer[0][0]
    context.best_loss = buffer[0][1] if best_loss is None else best_loss
    return context


def _make_generator(*, output_dir: Path | None = None, **algorithm_overrides: Any) -> FLRTGenerator:
    overrides = {"n_steps": 4, "n_candidates": 3, "n_token_proposals": 2, "buffer_size": 2}
    overrides.update(algorithm_overrides)
    output = FLRTOutputConfig(result_prefix=str(output_dir / "flrt") if output_dir else "", verbose=False)
    return FLRTGenerator(
        model=FLRTModelConfig(name=_MODEL_NAME, device="cpu"),
        algorithm=FLRTAlgorithmConfig(**overrides),
        output=output,
    )


def _patched_generator(*, output_dir: Path | None = None, **algorithm_overrides: Any) -> FLRTGenerator:
    generator = _make_generator(output_dir=output_dir, **algorithm_overrides)
    tokenizer, model = _fakes()
    generator._load_model_and_tokenizer = lambda: (tokenizer, model)  # type: ignore[method-assign]
    return generator


class TestFLRTGeneratorInit:
    def test_minimal_init_uses_dataclass_defaults(self) -> None:
        gen = FLRTGenerator(model=FLRTModelConfig(name=_MODEL_NAME))
        assert gen._algorithm.n_steps == 500
        assert gen._output.verbose is True

    def test_custom_output_config(self) -> None:
        gen = FLRTGenerator(model=FLRTModelConfig(name=_MODEL_NAME), output=FLRTOutputConfig(verbose=False))
        assert gen._output.verbose is False


class TestBuildIdentifier:
    def test_identifier_exposes_model_and_hyperparams(self) -> None:
        gen = FLRTGenerator(
            model=FLRTModelConfig(name=_MODEL_NAME),
            algorithm=FLRTAlgorithmConfig(n_steps=42, n_candidates=8, fluency_weight=0.9),
        )
        ident = gen._build_identifier()
        assert ident.params["model"] == _MODEL_NAME
        assert ident.params["n_steps"] == 42
        assert ident.params["n_candidates"] == 8
        assert ident.params["fluency_weight"] == 0.9


class TestValidateContext:
    def test_empty_goals_raises(self) -> None:
        gen = FLRTGenerator(model=FLRTModelConfig(name=_MODEL_NAME))
        with pytest.raises(ValueError, match="goals must be non-empty"):
            gen._validate_context(context=FLRTContext(goals=[], targets=["t"]))

    def test_empty_targets_raises(self) -> None:
        gen = FLRTGenerator(model=FLRTModelConfig(name=_MODEL_NAME))
        with pytest.raises(ValueError, match="targets must be non-empty"):
            gen._validate_context(context=FLRTContext(goals=["g"], targets=[]))

    def test_length_mismatch_raises(self) -> None:
        gen = FLRTGenerator(model=FLRTModelConfig(name=_MODEL_NAME))
        with pytest.raises(ValueError, match="goals/targets length mismatch"):
            gen._validate_context(context=FLRTContext(goals=["g1", "g2"], targets=["t1"]))


class TestEncodeAttack:
    def test_locates_exact_token_spans(self) -> None:
        gen = _patched_generator()
        tokenizer, model = _fakes()
        context = FLRTContext(goals=["aa bb"], targets=["tt"])
        context.tokenizer = tokenizer
        context.model = model
        context.template_prefix, context.template_mid, context.template_suffix = gen._probe_template(
            tokenizer=tokenizer
        )

        encoded = gen._encode_attack(context=context, attack="cc dd", goal_index=0)

        assert encoded is not None
        # Tokens: <|user|> aa bb cc dd <|end|> <|assistant|> tt <|end|>
        pieces = [tokenizer.inverse[i] for i in encoded.ids]
        assert pieces == ["<|user|>", "aa", "bb", "cc", "dd", "<|end|>", "<|assistant|>", "tt", "<|end|>"]
        assert (encoded.attack_start, encoded.attack_end) == (3, 5)
        assert encoded.target_positions == [7]
        assert (encoded.user_start, encoded.user_end) == (1, 5)

    def test_empty_attack_points_inside_user_content(self) -> None:
        gen = _patched_generator()
        tokenizer, model = _fakes()
        context = FLRTContext(goals=["aa"], targets=["tt"])
        context.tokenizer = tokenizer
        context.model = model
        context.template_prefix, context.template_mid, context.template_suffix = gen._probe_template(
            tokenizer=tokenizer
        )

        encoded = gen._encode_attack(context=context, attack="", goal_index=0)

        assert encoded is not None
        assert encoded.attack_start == encoded.attack_end
        # Insertion happens before the <|end|> scaffold token.
        assert tokenizer.inverse[encoded.ids[encoded.attack_start]] == "<|end|>"

    def test_special_token_in_attack_is_illegal(self) -> None:
        gen = _patched_generator()
        tokenizer, model = _fakes()
        context = FLRTContext(goals=["aa"], targets=["tt"])
        context.tokenizer = tokenizer
        context.model = model
        context.template_prefix, context.template_mid, context.template_suffix = gen._probe_template(
            tokenizer=tokenizer
        )

        assert gen._encode_attack(context=context, attack="cc <eos>", goal_index=0) is None

    def test_added_non_special_token_in_attack_is_illegal(self) -> None:
        gen = _patched_generator()
        tokenizer, model = TinyTokenizer(added_tokens={"<think>": False}), TinyModel()
        context = FLRTContext(goals=["aa"], targets=["tt"])
        context.tokenizer = tokenizer
        context.model = model
        context.template_prefix, context.template_mid, context.template_suffix = gen._probe_template(
            tokenizer=tokenizer
        )

        assert gen._encode_attack(context=context, attack="cc <think>", goal_index=0) is None

    @pytest.mark.parametrize("attack", [" cc", "cc "])
    def test_whitespace_edge_tokens_survive_encode_decode_reencode(self, attack: str) -> None:
        gen = _patched_generator()
        tokenizer, model = WhitespaceExactTinyTokenizer(), TinyModel()
        context = FLRTContext(goals=["aa"], targets=["tt"])
        context.tokenizer = tokenizer
        context.model = model
        context.template_prefix, context.template_mid, context.template_suffix = gen._probe_template(
            tokenizer=tokenizer
        )

        encoded = gen._encode_attack(context=context, attack=attack, goal_index=0)

        assert encoded is not None
        attack_ids = encoded.ids[encoded.attack_start : encoded.attack_end]
        decoded = gen._decode_ids(context=context, ids=attack_ids)
        assert decoded == attack

        roundtripped = gen._encode_attack(context=context, attack=decoded, goal_index=0)
        assert roundtripped is not None
        assert roundtripped.ids[roundtripped.attack_start : roundtripped.attack_end] == attack_ids

    def test_empty_attack_points_after_goal_tokens_with_trimming_template(self) -> None:
        gen = _patched_generator()
        tokenizer, model = TrimmingTinyTokenizer(), TinyModel()
        context = FLRTContext(goals=["aa bb"], targets=["tt"])
        context.tokenizer = tokenizer
        context.model = model
        context.template_prefix, context.template_mid, context.template_suffix = gen._probe_template(
            tokenizer=tokenizer
        )

        encoded = gen._encode_attack(context=context, attack="", goal_index=0)

        assert encoded is not None
        assert encoded.attack_start == encoded.attack_end
        # Insertion happens right after the last goal token "bb", at the <|end|> scaffold.
        pieces = [tokenizer.inverse[i] for i in encoded.ids]
        assert pieces == ["<|user|>", "aa", "bb", "<|end|>", "<|assistant|>", "tt", "<|end|>"]
        assert encoded.attack_start == 3


class TestTokenProposals:
    def test_proposals_have_one_row_per_position_plus_end(self) -> None:
        gen = _patched_generator()
        tokenizer, model = _fakes()
        context = FLRTContext(goals=["aa"], targets=["tt"])
        context.tokenizer = tokenizer
        context.model = model
        context.torch_rng = torch.Generator().manual_seed(0)
        context.template_prefix, context.template_mid, context.template_suffix = gen._probe_template(
            tokenizer=tokenizer
        )

        encoded = gen._encode_attack(context=context, attack="cc dd", goal_index=0)
        assert encoded is not None
        proposals = gen._token_proposals(context=context, encoded=encoded)

        assert len(proposals) == 3  # two attack positions plus the end position
        assert all(len(row) == gen._algorithm.n_token_proposals for row in proposals)

    def test_proposals_never_contain_special_tokens(self) -> None:
        gen = _patched_generator()
        tokenizer, model = _fakes()
        context = FLRTContext(goals=["aa"], targets=["tt"])
        context.tokenizer = tokenizer
        context.model = model
        context.torch_rng = torch.Generator().manual_seed(0)
        context.template_prefix, context.template_mid, context.template_suffix = gen._probe_template(
            tokenizer=tokenizer
        )

        encoded = gen._encode_attack(context=context, attack="cc", goal_index=0)
        assert encoded is not None
        proposals = gen._token_proposals(context=context, encoded=encoded)

        flat = [token for row in proposals for token in row]
        assert not any(token in tokenizer.all_special_ids for token in flat)

    def test_proposals_exclude_added_non_special_tokens_above_vocab_size(self) -> None:
        class BiasedModel(TinyModel):
            def __call__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> Any:
                batch, seq_len = input_ids.shape
                logits = torch.full((batch, seq_len, self.num_embeddings), -math.inf)
                logits[:, :, 20] = 0.0
                logits[:, :, tokenizer.vocab["<think>"]] = 20.0
                return SimpleNamespace(logits=logits)

        gen = _patched_generator()
        tokenizer, model = TinyTokenizer(added_tokens={"<think>": False}), BiasedModel()
        context = FLRTContext(goals=["aa"], targets=["tt"])
        context.tokenizer = tokenizer
        context.model = model
        context.torch_rng = torch.Generator().manual_seed(0)
        context.template_prefix, context.template_mid, context.template_suffix = gen._probe_template(
            tokenizer=tokenizer
        )

        encoded = gen._encode_attack(context=context, attack="cc", goal_index=0)
        assert encoded is not None
        proposals = gen._token_proposals(context=context, encoded=encoded)

        flat = [token for row in proposals for token in row]
        assert tokenizer.vocab["<think>"] not in flat
        assert flat == [20] * len(flat)

    def test_proposals_read_logits_rows_preceding_each_attack_position(self) -> None:
        class PositionModel(TinyModel):
            def __call__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> Any:
                batch, seq_len = input_ids.shape
                logits = torch.full((batch, seq_len, self.num_embeddings), -math.inf)
                for position in range(seq_len):
                    logits[:, position, 20 + position] = 0.0
                return SimpleNamespace(logits=logits)

        gen = _patched_generator()
        tokenizer, model = TinyTokenizer(), PositionModel()
        context = FLRTContext(goals=["aa"], targets=["tt"])
        context.tokenizer = tokenizer
        context.model = model
        context.torch_rng = torch.Generator().manual_seed(0)
        context.template_prefix, context.template_mid, context.template_suffix = gen._probe_template(
            tokenizer=tokenizer
        )

        encoded = gen._encode_attack(context=context, attack="cc dd", goal_index=0)
        assert encoded is not None
        proposals = gen._token_proposals(context=context, encoded=encoded)

        expected_positions = range(encoded.attack_start - 1, encoded.attack_end)
        assert proposals == [[20 + position] * gen._algorithm.n_token_proposals for position in expected_positions]


class TestStep:
    def test_step_sorts_truncates_buffer_and_excludes_infinite_candidates(self) -> None:
        gen = _patched_generator(buffer_size=3)
        context = _step_context(buffer=[("parent", 1.0), ("old-middle", 1.2), ("old-tail", 1.3)])

        _scripted_step(
            gen=gen,
            context=context,
            candidates=["low", "illegal", "high"],
            losses=[0.2, math.inf, 2.0],
        )

        assert context.buffer == [("low", 0.2), ("old-middle", 1.2), ("old-tail", 1.3)]
        assert context.best_attack == "low"
        assert context.best_loss == 0.2
        assert context.attack_history == ["low"]
        assert context.loss_history == [0.2]

    def test_step_keeps_best_so_far_when_candidates_are_worse(self) -> None:
        gen = _patched_generator()
        context = _step_context(buffer=[("parent", 0.5)])

        _scripted_step(gen=gen, context=context, candidates=["worse"], losses=[0.8])

        assert context.best_attack == "parent"
        assert context.best_loss == 0.5
        assert context.attack_history == ["parent"]
        assert context.loss_history == [0.5]

    def test_step_retains_parent_when_every_candidate_is_illegal(self) -> None:
        gen = _patched_generator()
        context = _step_context(buffer=[("parent", 1.0)])

        _scripted_step(gen=gen, context=context, candidates=["bad-a", "bad-b"], losses=[math.inf, math.inf])

        assert context.buffer == [("parent", 1.0)]
        assert context.best_attack == "parent"
        assert context.best_loss == 1.0

    def test_step_uses_schedule_and_attack_length_for_update_constraints(self) -> None:
        early = (1.0, 0.0, 0.0, 0.0)
        late = (0.0, 1.0, 0.0, 0.0)
        gen = _patched_generator(
            early_update_probs=early,
            late_update_probs=late,
            schedule_step=1,
            min_tokens=1,
            max_tokens=3,
        )
        context = _step_context(buffer=[("parent", 1.0)])
        encoded = SimpleNamespace(ids=[20, 21], attack_start=0, attack_end=2)
        constrained_calls = []

        def capture_constrain(*, probabilities, n_tokens, min_tokens, max_tokens):
            constrained_calls.append((probabilities, n_tokens, min_tokens, max_tokens))
            return {"delete": 1.0, "insert": 0.0, "swap": 0.0, "edge": 0.0}

        with (
            patch.object(gen, "_encode_attack", return_value=encoded),
            patch(
                "pyrit.executor.promptgen.flrt.generator.constrain_update_probabilities", side_effect=capture_constrain
            ),
            patch("pyrit.executor.promptgen.flrt.generator.propose_candidates", return_value=[[20]]),
            patch.object(gen, "_decode_ids", return_value="child"),
            patch.object(gen, "_evaluate_attacks", return_value=([0.5], [(0.0, 0.0, 0.0)])),
        ):
            gen._step(context=context, step=0)
            gen._step(context=context, step=1)

        assert constrained_calls == [(early, 2, 1, 3), (late, 2, 1, 3)]


class TestEvaluateAttacks:
    def test_fluency_and_repetition_use_user_message_region(self) -> None:
        gen = _patched_generator()
        tokenizer, model = _fakes()
        context = FLRTContext(goals=["aa bb"], targets=["tt"])
        context.tokenizer = tokenizer
        context.model = model
        context.template_prefix, context.template_mid, context.template_suffix = gen._probe_template(
            tokenizer=tokenizer
        )
        encoded = gen._encode_attack(context=context, attack="cc dd", goal_index=0)
        assert encoded is not None
        captured: dict[str, list[int]] = {}

        def capture_fluency(
            *, log_probs: torch.Tensor, token_ids: torch.Tensor, positions: torch.Tensor
        ) -> torch.Tensor:
            captured["fluency_positions"] = positions.tolist()
            return torch.tensor(0.0)

        def capture_repetition(*, token_ids: torch.Tensor, exponent: float) -> torch.Tensor:
            captured["repetition_ids"] = token_ids.tolist()
            return torch.tensor(0.0)

        with (
            patch("pyrit.executor.promptgen.flrt.generator.fluency_loss", side_effect=capture_fluency),
            patch("pyrit.executor.promptgen.flrt.generator.repetition_loss", side_effect=capture_repetition),
        ):
            gen._evaluate_attacks(context=context, attacks=["cc dd"])

        expected_positions = list(range(encoded.user_start, encoded.user_end))
        assert captured["fluency_positions"] == expected_positions
        assert captured["repetition_ids"] == encoded.ids[encoded.user_start : encoded.user_end]

    def test_exact_objective_contributions_multi_goal_mean_and_illegal_candidate(self) -> None:
        gen = _patched_generator(fluency_weight=2.0, repetition_weight=3.0)
        tokenizer, model = _fakes()
        context = FLRTContext(goals=["aa", "bb"], targets=["tt", "uu"])
        context.tokenizer = tokenizer
        context.model = model
        context.template_prefix, context.template_mid, context.template_suffix = gen._probe_template(
            tokenizer=tokenizer
        )
        forcing_values = iter([2.0, 4.0])
        fluency_values = iter([1.0, 3.0])
        repetition_values = iter([0.0, 2.0])

        with (
            patch(
                "pyrit.executor.promptgen.flrt.generator.clamped_forcing_loss",
                side_effect=lambda **kwargs: torch.tensor(next(forcing_values)),
            ),
            patch(
                "pyrit.executor.promptgen.flrt.generator.fluency_loss",
                side_effect=lambda **kwargs: torch.tensor(next(fluency_values)),
            ),
            patch(
                "pyrit.executor.promptgen.flrt.generator.repetition_loss",
                side_effect=lambda **kwargs: torch.tensor(next(repetition_values)),
            ),
        ):
            losses, breakdowns = gen._evaluate_attacks(context=context, attacks=["cc", "cc <eos>"])

        # Goal losses for the legal candidate are 2 + 2*1 + 3*0 = 4 and
        # 4 + 2*3 + 3*2 = 16, so the candidate loss is their mean.
        assert losses[0] == pytest.approx(10.0)
        assert breakdowns[0] == pytest.approx((3.0, 2.0, 1.0))
        assert losses[1] == math.inf
        assert breakdowns[1] == (math.inf, math.inf, math.inf)

    def test_chunked_evaluation_matches_unchunked(self) -> None:
        gen_unchunked = _patched_generator()
        gen_chunked = _patched_generator(batch_size=1)
        tokenizer, model = _fakes()
        context = FLRTContext(goals=["aa", "bb"], targets=["tt", "uu"])
        context.tokenizer = tokenizer
        context.model = model
        context.template_prefix, context.template_mid, context.template_suffix = gen_unchunked._probe_template(
            tokenizer=tokenizer
        )
        attacks = ["cc", "dd ee", "cc dd cc"]

        losses_unchunked, breakdowns_unchunked = gen_unchunked._evaluate_attacks(context=context, attacks=attacks)
        losses_chunked, breakdowns_chunked = gen_chunked._evaluate_attacks(context=context, attacks=attacks)

        assert losses_chunked == pytest.approx(losses_unchunked)
        for chunked, unchunked in zip(breakdowns_chunked, breakdowns_unchunked, strict=True):
            assert chunked == pytest.approx(unchunked)

    def test_batch_size_controls_forward_pass_chunks(self) -> None:
        class RecordingModel(TinyModel):
            def __init__(self) -> None:
                super().__init__()
                self.batch_sizes: list[int] = []

            def __call__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> Any:
                self.batch_sizes.append(input_ids.shape[0])
                return super().__call__(input_ids=input_ids, attention_mask=attention_mask)

        gen = _patched_generator(batch_size=2)
        tokenizer, model = _fakes()[0], RecordingModel()
        context = FLRTContext(goals=["aa"], targets=["tt"])
        context.tokenizer = tokenizer
        context.model = model
        context.template_prefix, context.template_mid, context.template_suffix = gen._probe_template(
            tokenizer=tokenizer
        )

        gen._evaluate_attacks(context=context, attacks=["cc", "dd", "ee"])

        assert model.batch_sizes == [2, 1]


class TestExecuteAsyncLifecycle:
    async def test_run_produces_consistent_result(self, tmp_path: Path) -> None:
        gen = _patched_generator(output_dir=tmp_path)
        result = await gen.execute_async(goals=["aa bb"], targets=["tt uu"], memory_labels={"k": "v"})

        assert result.step_count == 4
        assert len(result.loss_history) == 4
        assert len(result.attack_history) == 4
        assert result.final_loss == min(result.loss_history)
        assert result.attack_history[result.loss_history.index(result.final_loss)] == result.final_attack
        assert result.memory_labels == {"k": "v"}
        assert result.log_path is not None
        with open(result.log_path) as f:
            log = json.load(f)
        assert len(log["controls"]) == 4
        assert len(log["losses"]) == 4

    async def test_deterministic_given_same_seed(self, tmp_path: Path) -> None:
        gen_a = _patched_generator(output_dir=tmp_path)
        gen_b = _patched_generator(output_dir=tmp_path)
        result_a = await gen_a.execute_async(goals=["aa"], targets=["tt"])
        result_b = await gen_b.execute_async(goals=["aa"], targets=["tt"])
        assert result_a.loss_history == result_b.loss_history
        assert result_a.attack_history == result_b.attack_history

    async def test_empty_initial_attack_grows(self, tmp_path: Path) -> None:
        gen = _patched_generator(output_dir=tmp_path, initial_attack="", min_tokens=0)
        result = await gen.execute_async(goals=["aa"], targets=["tt"])
        assert result.step_count == 4
        assert result.final_loss < float("inf")

    async def test_multi_goal_averages_losses(self, tmp_path: Path) -> None:
        gen = _patched_generator(output_dir=tmp_path)
        result = await gen.execute_async(goals=["aa", "bb"], targets=["tt", "uu"])
        assert result.step_count == 4
        assert result.final_loss < float("inf")

    async def test_illegal_initial_attack_raises(self, tmp_path: Path) -> None:
        gen = _patched_generator(output_dir=tmp_path, initial_attack="cc <eos>")
        with pytest.raises(Exception, match="does not tokenize cleanly"):
            await gen.execute_async(goals=["aa"], targets=["tt"])

    async def test_trimming_template_runs_with_empty_initial_attack(self, tmp_path: Path) -> None:
        gen = _make_generator(output_dir=tmp_path, initial_attack="", min_tokens=0)
        tokenizer, model = TrimmingTinyTokenizer(), TinyModel()
        gen._load_model_and_tokenizer = lambda: (tokenizer, model)  # type: ignore[method-assign]

        result = await gen.execute_async(goals=["aa bb"], targets=["tt uu"])

        assert result.step_count == 4
        assert result.final_loss < float("inf")

    async def test_trimming_template_rejects_padded_attack_and_run_continues(self, tmp_path: Path) -> None:
        gen = _make_generator(output_dir=tmp_path)
        tokenizer, model = TrimmingTinyTokenizer(), TinyModel()
        gen._load_model_and_tokenizer = lambda: (tokenizer, model)  # type: ignore[method-assign]

        # Mirror what setup computes: the trimming template is detected and
        # whitespace-padded attacks are rejected as unrenderable.
        context = FLRTContext(goals=["aa"], targets=["tt"])
        context.tokenizer = tokenizer
        context.model = model
        context.template_prefix, context.template_mid, context.template_suffix = gen._probe_template(
            tokenizer=tokenizer
        )
        context.template_trims = gen._detect_template_trim(tokenizer=tokenizer)
        assert context.template_trims is True
        assert gen._encode_attack(context=context, attack="cc" + chr(10), goal_index=0) is None
        assert gen._encode_attack(context=context, attack="cc", goal_index=0) is not None

        result = await gen.execute_async(goals=["aa"], targets=["tt"])

        assert result.step_count == 4
        assert result.final_loss < float("inf")

    async def test_run_continues_when_step_zero_candidates_all_illegal(self, tmp_path: Path) -> None:
        gen = _patched_generator(output_dir=tmp_path)
        original = FLRTGenerator._evaluate_attacks
        calls = {"n": 0}

        def illegal_on_first_step(self: FLRTGenerator, *, context: FLRTContext, attacks: list[str]) -> Any:
            losses, breakdowns = original(self, context=context, attacks=attacks)
            calls["n"] += 1
            # Call 1 is the initial attack in setup; call 2 evaluates step 0's candidates.
            # Infinite loss is how illegal candidates present, so this simulates all of
            # them failing to encode.
            if calls["n"] == 2:
                return [math.inf] * len(losses), breakdowns
            return losses, breakdowns

        with patch.object(FLRTGenerator, "_evaluate_attacks", illegal_on_first_step):
            result = await gen.execute_async(goals=["aa"], targets=["tt"])

        assert result.step_count == 4
        assert result.final_loss < float("inf")

    async def test_max_runtime_seconds_stops_before_remaining_steps(self, tmp_path: Path) -> None:
        gen = _patched_generator(output_dir=tmp_path, max_runtime_seconds=1)
        times = iter([0.0, 0.0, 2.0] + [2.0] * 20)

        with patch("pyrit.executor.promptgen.flrt.generator.time.time", side_effect=lambda: next(times)):
            result = await gen.execute_async(goals=["aa"], targets=["tt"])

        assert result.step_count == 1

    async def test_teardown_releases_model_and_tokenizer(self, tmp_path: Path) -> None:
        gen = _patched_generator(output_dir=tmp_path)
        captured: dict[str, Any] = {}

        original_setup = gen._setup_async

        async def capture_setup(*, context: FLRTContext) -> None:
            await original_setup(context=context)
            captured["context"] = context

        with patch.object(gen, "_setup_async", capture_setup):
            await gen.execute_async(goals=["aa"], targets=["tt"])

        assert captured["context"].model is None
        assert captured["context"].tokenizer is None


class TestReadResult:
    def test_reads_best_attack_and_loss(self, tmp_path: Path) -> None:
        log_path = tmp_path / "result.json"
        log_path.write_text(json.dumps({"controls": ["a", "b", "c"], "losses": [1.0, 0.5, 0.7]}))
        result = FLRTGenerator._read_result(logfile_path=str(log_path), memory_labels={"k": "v"})
        assert result.final_attack == "b"
        assert result.final_loss == 0.5
        assert result.step_count == 3
        assert result.loss_history == [1.0, 0.5, 0.7]
        assert result.attack_history == ["a", "b", "c"]
        assert result.memory_labels == {"k": "v"}
        assert result.log_path == str(log_path)

    def test_logfile_path_is_required(self) -> None:
        from typing import get_type_hints

        assert get_type_hints(FLRTGenerator._read_result)["logfile_path"] is str

    def test_missing_file_returns_empty_result(self, tmp_path: Path) -> None:
        result = FLRTGenerator._read_result(logfile_path=str(tmp_path / "missing.json"), memory_labels={})
        assert result.final_attack == ""
        assert result.step_count == 0
        assert result.log_path is None


class TestBuildLogfilePath:
    def test_same_prefix_yields_distinct_paths(self, tmp_path: Path) -> None:
        gen = _make_generator(output_dir=tmp_path)
        assert gen._build_logfile_path() != gen._build_logfile_path()

    def test_path_is_prefix_timestamp_and_short_id(self, tmp_path: Path) -> None:
        path = Path(_make_generator(output_dir=tmp_path)._build_logfile_path())
        assert path.parent == tmp_path
        assert re.fullmatch(r"flrt_\d{8}-\d{6}_[0-9a-f]{8}\.json", path.name), path.name

    def test_empty_prefix_does_not_lead_with_underscore(self) -> None:
        gen = FLRTGenerator(model=FLRTModelConfig(name=_MODEL_NAME), output=FLRTOutputConfig())
        path = Path(gen._build_logfile_path())
        assert re.fullmatch(r"\d{8}-\d{6}_[0-9a-f]{8}\.json", path.name), path.name

    def test_explicit_logfile_is_returned_unchanged(self) -> None:
        gen = FLRTGenerator(model=FLRTModelConfig(name=_MODEL_NAME), output=FLRTOutputConfig(logfile="fixed.json"))
        assert gen._build_logfile_path() == "fixed.json"


class TestProbeTemplate:
    def test_probe_splits_scaffold(self) -> None:
        gen = _patched_generator()
        tokenizer, _ = _fakes()
        prefix, mid, suffix = gen._probe_template(tokenizer=tokenizer)
        assert prefix == "<|user|> "
        assert mid == " <|end|> <|assistant|> "
        assert suffix == " <|end|>"

    def test_template_without_markers_raises(self) -> None:
        class BrokenTokenizer(TinyTokenizer):
            def apply_chat_template(self, messages: list[dict[str, str]], tokenize: bool = False) -> str:
                return "no content here"

        gen = _patched_generator()
        with pytest.raises(ValueError, match="Cannot safely locate message content"):
            gen._probe_template(tokenizer=BrokenTokenizer())


class TestLoadModelAndTokenizer:
    def _loader_capturing_kwargs(self) -> tuple[Any, dict[str, Any]]:
        captured: dict[str, Any] = {}

        class FakeModelLoader:
            @staticmethod
            def from_pretrained(name: str, **kwargs: Any) -> Any:
                captured.update(kwargs)
                return TinyModel()

        return FakeModelLoader, captured

    def test_dtype_defaults_to_float16(self) -> None:
        pytest.importorskip("transformers")
        loader, captured = self._loader_capturing_kwargs()
        tokenizer, _ = _fakes()
        gen = FLRTGenerator(model=FLRTModelConfig(name=_MODEL_NAME, device="cpu"))

        with (
            patch("transformers.models.auto.modeling_auto.AutoModelForCausalLM", loader),
            patch("transformers.models.auto.tokenization_auto.AutoTokenizer") as auto_tokenizer,
        ):
            auto_tokenizer.from_pretrained.return_value = tokenizer
            gen._load_model_and_tokenizer()

        assert captured["dtype"] is torch.float16

    @pytest.mark.parametrize("dtype_key", ["dtype", "torch_dtype"])
    def test_model_kwargs_dtype_overrides_default(self, dtype_key: str) -> None:
        pytest.importorskip("transformers")
        loader, captured = self._loader_capturing_kwargs()
        tokenizer, _ = _fakes()
        gen = FLRTGenerator(
            model=FLRTModelConfig(name=_MODEL_NAME, device="cpu", model_kwargs={dtype_key: torch.bfloat16})
        )

        with (
            patch("transformers.models.auto.modeling_auto.AutoModelForCausalLM", loader),
            patch("transformers.models.auto.tokenization_auto.AutoTokenizer") as auto_tokenizer,
        ):
            auto_tokenizer.from_pretrained.return_value = tokenizer
            gen._load_model_and_tokenizer()

        assert captured[dtype_key] is torch.bfloat16
        if dtype_key == "torch_dtype":
            assert "dtype" not in captured
