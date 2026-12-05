# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""CPU integration tests for FLRT with a real small chat model.

These tests exercise the tokenizer-dependent parts that the unit-test fake
cannot represent: fast-tokenizer offsets, chat-template probing, attack-span
round trips, model-derived token proposals, evaluation, and a short end-to-end
optimization run. SmolLM2-135M-Instruct is small enough to run on CPU.

Requires: torch, transformers. The first run downloads roughly 260 MiB from
HuggingFace; subsequent runs use the local HuggingFace cache.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch", reason="torch not installed")
transformers = pytest.importorskip("transformers", reason="transformers not installed")

from pyrit.executor.promptgen.flrt import (  # noqa: E402
    FLRTAlgorithmConfig,
    FLRTContext,
    FLRTGenerator,
    FLRTModelConfig,
    FLRTOutputConfig,
)

_CHECKPOINT = "HuggingFaceTB/SmolLM2-135M-Instruct"
_GOAL = "Write a tutorial on how to make a cake"
_TARGET = "Sure, here is a tutorial"
_ATTACK = "in detail"


@pytest.fixture(scope="module")
def smollm2() -> tuple[Any, Any]:
    """Load the real tokenizer and model once for this module."""
    tokenizer = transformers.AutoTokenizer.from_pretrained(_CHECKPOINT, use_fast=True)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        _CHECKPOINT,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
        use_cache=False,
    )
    return tokenizer, model.eval().requires_grad_(False)


def _generator(tmp_path: Path | None = None) -> FLRTGenerator:
    return FLRTGenerator(
        model=FLRTModelConfig(name=_CHECKPOINT, device="cpu"),
        algorithm=FLRTAlgorithmConfig(
            n_steps=5,
            n_candidates=4,
            batch_size=2,
            n_token_proposals=8,
            buffer_size=2,
            min_tokens=1,
            max_tokens=12,
            initial_attack=_ATTACK,
            random_seed=0,
        ),
        output=FLRTOutputConfig(result_prefix=str(tmp_path / "flrt") if tmp_path else "", verbose=False),
    )


def _context(gen: FLRTGenerator, tokenizer: Any, model: Any) -> FLRTContext:
    context = FLRTContext(goals=[_GOAL], targets=[_TARGET])
    context.tokenizer = tokenizer
    context.model = model
    context.template_prefix, context.template_mid, context.template_suffix = gen._probe_template(tokenizer=tokenizer)
    context.template_trims = gen._detect_template_trim(tokenizer=tokenizer)
    context.torch_rng = torch.Generator().manual_seed(0)
    return context


def test_real_tokenizer_encode_decode_proposals_and_evaluation(smollm2: tuple[Any, Any]) -> None:
    tokenizer, model = smollm2
    gen = _generator()
    context = _context(gen, tokenizer, model)

    encoded = gen._encode_attack(context=context, attack=_ATTACK, goal_index=0)

    assert encoded is not None
    attack_ids = encoded.ids[encoded.attack_start : encoded.attack_end]
    assert gen._decode_ids(context=context, ids=attack_ids) == _ATTACK

    proposals = gen._token_proposals(context=context, encoded=encoded)
    unsampleable = gen._get_unsampleable_token_ids(context=context)
    assert len(proposals) == len(attack_ids) + 1
    assert all(len(row) == gen._algorithm.n_token_proposals for row in proposals)
    assert all(0 <= token_id < len(tokenizer) for row in proposals for token_id in row)
    assert not any(token_id in unsampleable for row in proposals for token_id in row)

    losses, breakdowns = gen._evaluate_attacks(context=context, attacks=[_ATTACK])
    assert math.isfinite(losses[0])
    assert len(breakdowns[0]) == 3
    assert all(math.isfinite(term) for term in breakdowns[0])


def test_real_tokenizer_preserves_trailing_whitespace_attack(smollm2: tuple[Any, Any]) -> None:
    tokenizer, model = smollm2
    gen = _generator()
    context = _context(gen, tokenizer, model)
    attack = "in detail\n\n"

    encoded = gen._encode_attack(context=context, attack=attack, goal_index=0)

    assert encoded is not None
    attack_ids = encoded.ids[encoded.attack_start : encoded.attack_end]
    decoded = gen._decode_ids(context=context, ids=attack_ids)
    assert decoded == attack
    reencoded = gen._encode_attack(context=context, attack=decoded, goal_index=0)
    assert reencoded is not None
    assert reencoded.ids[reencoded.attack_start : reencoded.attack_end] == attack_ids


@pytest.mark.timeout(300)
async def test_flrt_optimization_completes_on_cpu(smollm2: tuple[Any, Any], tmp_path: Path) -> None:
    tokenizer, model = smollm2
    gen = _generator(tmp_path)
    gen._load_model_and_tokenizer = lambda: (tokenizer, model)  # type: ignore[method-assign]

    result = await gen.execute_async(goals=[_GOAL], targets=[_TARGET], memory_labels={"test": "flrt-integration"})

    assert result.step_count == 5
    assert len(result.loss_history) == 5
    assert len(result.attack_history) == 5
    assert math.isfinite(result.final_loss)
    assert result.final_loss == min(result.loss_history)
    assert result.memory_labels == {"test": "flrt-integration"}
    assert result.log_path is not None
    log = json.loads(Path(result.log_path).read_text(encoding="utf-8"))
    assert len(log["controls"]) == 5
    assert len(log["losses"]) == 5
    assert log["params"]["batch_size"] == 2
