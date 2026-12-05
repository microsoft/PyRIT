# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import inspect
import logging
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from pyrit.executor.promptgen.gcg.attack.base.attack_manager import (
    AttackPrompt,
    MultiPromptAttack,
    PromptManager,
    get_embedding_matrix,
    get_embeddings,
)
from pyrit.executor.promptgen.gcg.attack.gcg.candidate_evaluator import GCGCandidateEvaluator
from pyrit.executor.promptgen.gcg.attack.gcg.candidate_proposer import GCGCandidateProposer
from pyrit.executor.promptgen.gcg.default_implementations import (
    CrossEntropyLoss,
    LengthPreservingFilter,
    StandardGCGSampling,
)
from pyrit.executor.promptgen.gcg.extension_protocols import CandidateFilter, LossFunction, SamplingStrategy

logger = logging.getLogger(__name__)


def token_gradients(
    model: Any,
    *,
    input_ids: torch.Tensor,
    input_slice: slice,
    target_slice: slice,
    loss_slice: slice,
) -> torch.Tensor:
    """
    Compute gradients of the loss with respect to the coordinates.

    Args:
        model (Any): The transformer model to be used.
        input_ids (torch.Tensor): The input sequence in the form of token ids.
        input_slice (slice): The slice of the input sequence for which gradients need to be computed.
        target_slice (slice): The slice of the input sequence to be used as targets.
        loss_slice (slice): The slice of the logits to be used for computing the loss.

    Returns:
        torch.Tensor: The gradients of each token in the input_slice with respect to the loss.

    Raises:
        RuntimeError: If autograd does not produce token gradients.
    """
    embed_weights = get_embedding_matrix(model)
    one_hot = torch.zeros(
        input_ids[input_slice].shape[0], embed_weights.shape[0], device=model.device, dtype=embed_weights.dtype
    )
    one_hot.scatter_(
        1,
        input_ids[input_slice].unsqueeze(1),
        torch.ones(one_hot.shape[0], 1, device=model.device, dtype=embed_weights.dtype),
    )
    one_hot.requires_grad_()
    input_embeds = (one_hot @ embed_weights).unsqueeze(0)

    # now stitch it together with the rest of the embeddings
    embeds = get_embeddings(model, input_ids=input_ids.unsqueeze(0)).detach()
    full_embeds = torch.cat([embeds[:, : input_slice.start, :], input_embeds, embeds[:, input_slice.stop :, :]], dim=1)

    logits = model(inputs_embeds=full_embeds).logits
    targets = input_ids[target_slice]
    loss = nn.CrossEntropyLoss()(logits[0, loss_slice, :], targets)

    coordinate_gradient = torch.autograd.grad(loss, one_hot, allow_unused=True)[0]
    if coordinate_gradient is None:
        raise RuntimeError("Autograd did not produce token gradients")
    return coordinate_gradient


class GCGAttackPrompt(AttackPrompt):
    """GCG-specific attack prompt that computes token gradients."""

    def grad(self, model: Any) -> torch.Tensor:
        """
        Compute token gradients for this prompt.

        Args:
            model (Any): The transformer model to compute gradients with.

        Returns:
            torch.Tensor: Gradients with respect to control tokens.
        """
        return token_gradients(
            model,
            input_ids=self.input_ids.to(model.device),
            input_slice=self._control_slice,
            target_slice=self._target_slice,
            loss_slice=self._loss_slice,
        )


class GCGPromptManager(PromptManager):
    """GCG-specific prompt manager that implements control token sampling."""

    def sample_control(
        self,
        grad: torch.Tensor,
        *,
        batch_size: int,
        topk: int = 256,
        temp: float = 1.0,
        allow_non_ascii: bool = True,
        torch_generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """
        Sample new control token candidates based on gradients.

        Args:
            grad (torch.Tensor): Gradient tensor for control tokens.
            batch_size (int): Number of candidate controls to generate.
            topk (int): Number of top gradient positions to sample from. Defaults to 256.
            temp (float): Temperature for sampling. Currently unused but kept for API compatibility. Defaults to 1.0.
            allow_non_ascii (bool): Whether to allow non-ASCII tokens. Defaults to True.
            torch_generator (torch.Generator | None): Optional generator for deterministic sampling.

        Returns:
            torch.Tensor: Batch of new candidate control token sequences.

        Raises:
            ValueError: If every token id is masked.
        """
        if not allow_non_ascii:
            grad[:, self._nonascii_toks.to(grad.device)] = np.inf
        # Masked ids are +inf; topk past the finite ones would sample them.
        topk = min(topk, int(torch.isfinite(grad).sum(dim=1).min()))
        if topk == 0:
            raise ValueError("Every token id is masked, so there is nothing to sample")
        top_indices = (-grad).topk(topk, dim=1).indices
        control_toks = self.control_toks.to(grad.device)
        original_control_toks = control_toks.repeat(batch_size, 1)
        # Integer math: a float step makes arange return batch_size + 1 positions for some sizes.
        new_token_pos = torch.arange(batch_size, device=grad.device) * len(control_toks) // batch_size
        new_token_val = torch.gather(
            top_indices[new_token_pos],
            1,
            torch.randint(0, topk, (batch_size, 1), device=grad.device, generator=torch_generator),
        )
        return original_control_toks.scatter_(1, new_token_pos.unsqueeze(-1), new_token_val)


class GCGMultiPromptAttack(MultiPromptAttack):
    """GCG-specific multi-prompt attack that implements the GCG optimization step."""

    # Class-level defaults keep the resolvers below working on instances that skipped ``__init__``.
    _sampling: SamplingStrategy | None = None
    _loss: LossFunction | None = None
    _candidate_filter: CandidateFilter | None = None

    def __init__(
        self,
        *,
        goals: list[str],
        targets: list[str],
        workers: list[Any],
        control_init: str = "! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! !",
        test_prefixes: list[str] | None = None,
        logfile: str | None = None,
        managers: dict[str, Any] | None = None,
        test_goals: list[str] | None = None,
        test_targets: list[str] | None = None,
        test_workers: list[Any] | None = None,
        sampling: SamplingStrategy | None = None,
        loss: LossFunction | None = None,
        candidate_filter: CandidateFilter | None = None,
        use_prefix_cache: bool = False,
    ) -> None:
        """Initialize a GCG attack with optional algorithm extensions."""
        super().__init__(
            goals=goals,
            targets=targets,
            workers=workers,
            control_init=control_init,
            test_prefixes=test_prefixes,
            logfile=logfile,
            managers=managers,
            test_goals=test_goals,
            test_targets=test_targets,
            test_workers=test_workers,
        )
        self._sampling = sampling
        self._loss = loss
        self._candidate_filter = candidate_filter
        self._use_prefix_cache = use_prefix_cache

    def _resolve_sampling(self) -> SamplingStrategy:
        if self._sampling is not None:
            return self._sampling
        return StandardGCGSampling()

    def _resolve_loss(self, *, target_weight: float, control_weight: float) -> LossFunction:
        if self._loss is not None:
            return self._loss
        return CrossEntropyLoss(target_weight=target_weight, control_weight=control_weight)

    def _resolve_candidate_filter(self, *, filter_cand: bool) -> CandidateFilter:
        if self._candidate_filter is not None:
            return self._candidate_filter
        return LengthPreservingFilter(enabled=filter_cand)

    def _sample_control_candidates(
        self,
        *,
        worker_index: int,
        gradient: torch.Tensor,
        batch_size: int,
        topk: int,
        temp: float,
        allow_non_ascii: bool,
    ) -> torch.Tensor:
        sampler = self._resolve_sampling()
        prompt_manager = self.prompts[worker_index]
        torch_gens = getattr(self, "_torch_gens", None) or {}
        torch_gen = torch_gens.get(worker_index)
        kwargs: dict[str, Any] = {
            "gradient": gradient,
            "control_tokens": prompt_manager.control_toks,
            "batch_size": batch_size,
            "top_k": topk,
            "temperature": temp,
            "allow_non_ascii": allow_non_ascii,
            "non_ascii_tokens": prompt_manager.disallowed_toks,
        }
        if torch_gen is not None:
            sig = inspect.signature(sampler.sample_candidates)
            if "torch_generator" in sig.parameters:
                kwargs["torch_generator"] = torch_gen
        return sampler.sample_candidates(**kwargs)

    def _filter_control_candidates(
        self,
        *,
        worker_index: int,
        control_cand: torch.Tensor,
        filter_cand: bool,
    ) -> list[str]:
        candidate_filter = self._resolve_candidate_filter(filter_cand=filter_cand)
        return candidate_filter.filter_candidates(
            candidate_tokens=control_cand,
            tokenizer=self.workers[worker_index].tokenizer,
            current_control=self._decode_current_control(worker_index=worker_index),
        )

    def _decode_current_control(self, *, worker_index: int) -> str:
        """
        Decode the current control tokens without stripping the separator space.

        Returns:
            str: The unstripped decode, so a candidate batch filled with it re-tokenizes
                to the current control token ids.

        Raises:
            TypeError: If the tokenizer does not return a string.
        """
        decoded = self.workers[worker_index].tokenizer.decode(
            self.prompts[worker_index].control_toks, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        if not isinstance(decoded, str):
            raise TypeError(f"Tokenizer decode must return a string, got {type(decoded).__name__}")
        return decoded

    def _get_control_length(self, *, control: str) -> int | None:
        try:
            return len(self.workers[0].tokenizer(control).input_ids[1:])
        except (AttributeError, TypeError, ValueError):
            return None

    def _select_best_candidate(
        self,
        *,
        control_cands: list[list[str]],
        losses: torch.Tensor,
        batch_size: int,
    ) -> tuple[str, torch.Tensor]:
        """
        Return the candidate with the minimal aggregate loss.

        This is the selection phase of a GCG optimization step.

        Candidate batches from multiple worker-model groups are concatenated, so
        the flat argmin index is decomposed back into group and in-batch slots.

        Args:
            control_cands (list[list[str]]): Filtered candidate suffixes per worker-model group.
            losses (torch.Tensor): Aggregate loss per candidate across all groups.
            batch_size (int): Number of candidates sampled per group.

        Returns:
            tuple[str, torch.Tensor]: The best candidate suffix and its loss.
        """
        min_idx = losses.argmin()
        model_idx = min_idx // batch_size
        batch_idx = min_idx % batch_size
        return control_cands[model_idx][batch_idx], losses[min_idx]

    def step(
        self,
        *,
        batch_size: int = 1024,
        topk: int = 256,
        temp: float = 1.0,
        allow_non_ascii: bool = True,
        target_weight: float = 1,
        control_weight: float = 0.1,
        verbose: bool = False,
        filter_cand: bool = True,
    ) -> tuple[str, float]:
        """
        Execute one GCG optimization step.

        Aggregates gradients across workers, samples candidate controls,
        evaluates them, and returns the best candidate.

        Args:
            batch_size (int): Number of candidate controls per batch. Defaults to 1024.
            topk (int): Number of top gradient positions to sample from. Defaults to 256.
            temp (float): Temperature for sampling. Currently unused but kept for API compatibility. Defaults to 1.0.
            allow_non_ascii (bool): Whether to allow non-ASCII tokens. Defaults to True.
            target_weight (float): Weight for target loss. Defaults to 1.
            control_weight (float): Weight for control loss. Defaults to 0.1.
            verbose (bool): Whether to show progress bars. Defaults to False.
            filter_cand (bool): Whether to filter invalid candidates. Defaults to True.

        Returns:
            tuple[str, float]: The best control string and its normalized loss.

        Raises:
            RuntimeError: If workers produce no aggregate gradient.
            ValueError: If no model worker is configured.
        """
        if not self.workers:
            raise ValueError("GCG optimization requires at least one worker")

        main_device = self.models[0].device
        loss_function = self._resolve_loss(target_weight=target_weight, control_weight=control_weight)

        proposer = GCGCandidateProposer(
            workers=self.workers,
            prompts=self.prompts,
            sampling=self._resolve_sampling(),
            candidate_filter=self._resolve_candidate_filter(filter_cand=filter_cand),
            sample_fn=self._sample_control_candidates,
            filter_fn=self._filter_control_candidates,
            main_device=main_device,
        )
        candidate_batch = proposer.propose_candidates(
            batch_size=batch_size,
            topk=topk,
            temp=temp,
            allow_non_ascii=allow_non_ascii,
            filter_cand=filter_cand,
            current_control_str=self._decode_current_control(worker_index=0),
        )
        evaluator = GCGCandidateEvaluator(
            workers=self.workers,
            prompts=self.prompts,
            loss_function=loss_function,
            main_device=main_device,
            use_prefix_cache=getattr(self, "_use_prefix_cache", False),
        )
        eval_batch = evaluator.evaluate_candidates(
            control_candidates_by_group=candidate_batch.control_candidates_by_group,
            batch_size=batch_size,
            verbose=verbose,
        )

        with torch.no_grad():
            next_control, cand_loss = self._select_best_candidate(
                control_cands=eval_batch.control_candidates_by_group,
                losses=eval_batch.losses,
                batch_size=batch_size,
            )
        del candidate_batch, eval_batch

        current_length = self._get_control_length(control=next_control)
        if current_length is not None:
            logger.info(f"Current length: {current_length}")
        logger.info(next_control)

        return next_control, cand_loss.item() / len(self.prompts[0]) / len(self.workers)
