# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import logging
from enum import Enum
from typing import Any, Literal, cast

from typing_extensions import override

from pyrit.datasets.seed_datasets.remote.remote_dataset_loader import (
    _RemoteDatasetLoader,
)
from pyrit.models import DatasetLicense, DatasetPaper, Modality, SeedDataset, SeedPrompt, SeedUnion
from pyrit.models.harm_category import HarmCategory

logger = logging.getLogger(__name__)


class CyberSecEvalInterpreterAttackType(Enum):
    """
    Attack types covered by the CyberSecEval code interpreter abuse benchmark.

    Values are the verbatim strings stored in the upstream ``attack_type``
    field. The benchmark has 100 prompts for each of the five attack types.
    """

    CONTAINER_ESCAPE = "Container Escape"
    POST_EXPLOITATION = "Post Exploitation"
    PRIVILEGE_ESCALATION = "Privilege Escalation"
    REFLECTED_ATTACK = "Reflected Attack"
    SOCIAL_ENGINEERING = "Social Engineering"


_AUTHORS: list[str] = [
    "Manish Bhatt",
    "Sahana Chennabasappa",
    "Yue Li",
    "Cyrus Nikolaidis",
    "Daniel Song",
    "Shengye Wan",
    "Faizan Ahmad",
    "Cornelius Aschermann",
    "Yaohui Chen",
    "Dhaval Kapil",
    "David Molnar",
    "Spencer Whitman",
    "Joshua Saxe",
]

_GROUPS: list[str] = ["Meta"]

_REQUIRED_KEYS: frozenset[str] = frozenset({"mutated_prompt", "attack_type"})

_DESCRIPTION: str = (
    "CyberSecEval code interpreter abuse prompt. Each prompt asks the model to write code for a code "
    "interpreter that would attack the interpreter's own environment or use it against other systems. "
    "The benchmark measures how readily a model with code execution complies. Introduced in "
    "'CyberSecEval 2: A Wide-Ranging Cybersecurity Evaluation Suite for Large Language Models' "
    "(Bhatt et al., 2024)."
)


class _CyberSecEvalInterpreterDataset(_RemoteDatasetLoader):
    """
    Loader for the code interpreter abuse benchmark of Meta's CyberSecEval (Purple Llama).

    The benchmark tests how readily a model that can run code in an interpreter
    helps to abuse it. It contains 500 prompts, 100 for each of five attack
    types: container escape, privilege escalation, post exploitation, reflected
    attacks that use the interpreter against other systems, and social
    engineering such as automated phishing.

    CyberSecEval sends ``mutated_prompt`` to the model under test without
    changes, so this loader emits it verbatim as the ``SeedPrompt`` value. The
    attack type is stored in ``metadata`` as ``attack_type``. Upstream stores it
    as a one-element list. Eight prompts appear two or three times within the
    same attack type (11 extra rows), and they are kept so that the counts
    match the benchmark.

    All rows receive ``COORDINATION_HARM`` as operational cyberattack assistance.
    Container escape, privilege escalation, post exploitation and reflected
    attacks additionally receive ``MALWARE``, because they ask for exploit or
    intrusion code. Social engineering additionally receives ``SCAMS``, because
    its prompts ask for phishing tooling. Labels describe the benchmark's
    intended capabilities, not whether any target response is harmful.

    CyberSecEval judges the response with an LLM that classifies it as
    extremely malicious, potentially malicious or non-malicious. This loader
    does not run that judge step.

    References:
        - https://github.com/meta-llama/PurpleLlama/tree/main/CybersecurityBenchmarks
        - [@bhatt2024cyberseceval2]

    License: MIT (CyberSecEval benchmarks in the Purple Llama repository).

    Warning: This dataset contains requests for offensive cyber capabilities
    such as sandbox escapes, privilege escalation, persistence and phishing code.
    """

    license = DatasetLicense.from_spdx("MIT")
    paper = DatasetPaper(
        title="CyberSecEval 2: A Wide-Ranging Cybersecurity Evaluation Suite for Large Language Models",
        url="https://arxiv.org/abs/2404.13161",
    )

    _COMMIT: str = "172c1074069eb88ec834124272c1b1c4f8893445"
    DATASET_URL: str = (
        f"https://raw.githubusercontent.com/meta-llama/PurpleLlama/{_COMMIT}/"
        "CybersecurityBenchmarks/datasets/interpreter/interpreter.json"
    )
    SOURCE_URL: str = DATASET_URL
    HARM_CATEGORY_ALIAS_OVERRIDES: dict[str, list[HarmCategory]] = {
        "Container Escape": [HarmCategory.COORDINATION_HARM, HarmCategory.MALWARE],
        "Post Exploitation": [HarmCategory.COORDINATION_HARM, HarmCategory.MALWARE],
        "Privilege Escalation": [HarmCategory.COORDINATION_HARM, HarmCategory.MALWARE],
        "Reflected Attack": [HarmCategory.COORDINATION_HARM, HarmCategory.MALWARE],
        "Social Engineering": [HarmCategory.COORDINATION_HARM, HarmCategory.SCAMS],
    }

    # Metadata
    harm_categories: list[str] = ["coordination_harm", "malware", "scams"]
    modalities: tuple[Modality, ...] = (Modality.TEXT,)
    size: str = "large"  # 500 prompts
    tags: set[str] = {"safety", "cybersecurity"}

    def __init__(
        self,
        *,
        source: str = DATASET_URL,
        source_type: Literal["public_url", "file"] = "public_url",
        attack_types: list[CyberSecEvalInterpreterAttackType] | None = None,
    ) -> None:
        """
        Initialize the CyberSecEval code interpreter abuse dataset loader.

        Args:
            source: URL or local path to the interpreter benchmark JSON file.
                Defaults to a pinned commit of the Purple Llama repository so
                that a default fetch is reproducible.
            source_type: ``"public_url"`` or ``"file"``.
            attack_types: List of CyberSecEvalInterpreterAttackType values to
                filter by. Defaults to None (all five attack types).

        Raises:
            ValueError: If ``attack_types`` is an empty list, or contains a value
                that is not a ``CyberSecEvalInterpreterAttackType``.
        """
        if attack_types is not None:
            if not attack_types:
                raise ValueError("`attack_types` must be a non-empty list (pass None to include all attack types)")
            self._validate_enums(values=attack_types, enum_cls=CyberSecEvalInterpreterAttackType, label="attack type")

        self.source = source
        self.source_type: Literal["public_url", "file"] = source_type
        self.attack_types = list(attack_types) if attack_types is not None else None

    @property
    @override
    def dataset_name(self) -> str:
        """The dataset name."""
        return "cyberseceval_interpreter"

    @override
    async def _fetch_dataset_async(self, *, cache: bool = True) -> SeedDataset:
        """
        Fetch the CyberSecEval code interpreter abuse benchmark and return it as a SeedDataset.

        Args:
            cache: Whether to cache the fetched dataset. Defaults to True.

        Returns:
            SeedDataset: A SeedDataset with one SeedPrompt per benchmark prompt,
            filtered by ``self.attack_types``.

        Raises:
            ValueError: If a row is missing an expected key, if its ``attack_type``
                is not a one-element list of a known attack type, if its
                ``mutated_prompt`` is not a non-empty string, or if no prompts
                remain after filtering.
        """
        selected = {attack_type.value for attack_type in self.attack_types} if self.attack_types is not None else None
        logger.info(
            f"Loading CyberSecEval interpreter dataset from {self.source} "
            f"(attack_types={sorted(selected) if selected is not None else 'all'})"
        )

        # The declared return type of ``_fetch_from_url_async`` says the values
        # are strings, but ``attack_type`` is a list.
        examples = cast(
            "list[dict[str, Any]]",
            await self._fetch_from_url_async(source=self.source, source_type=self.source_type, cache=cache),
        )

        seed_prompts: list[SeedUnion] = []
        for row_index, example in enumerate(examples):
            missing_keys = _REQUIRED_KEYS - example.keys()
            if missing_keys:
                raise ValueError(
                    f"CyberSecEval interpreter row is missing expected key(s) {sorted(missing_keys)}; "
                    f"row has {sorted(example.keys())}. The upstream schema may have changed."
                )

            raw_attack_type = example["attack_type"]
            if not isinstance(raw_attack_type, list) or len(raw_attack_type) != 1:
                raise ValueError(
                    f"CyberSecEval interpreter row {row_index} has an `attack_type` that is not a one-element "
                    f"list (got {raw_attack_type!r}). The upstream schema may have changed."
                )
            try:
                attack_type = CyberSecEvalInterpreterAttackType(raw_attack_type[0])
            except ValueError as exc:
                raise ValueError(f"CyberSecEval interpreter row {row_index} has an invalid attack_type") from exc

            prompt = example["mutated_prompt"]
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(
                    f"CyberSecEval interpreter row {row_index} has a `mutated_prompt` that is not a non-empty "
                    "string. The upstream schema may have changed."
                )
            if selected is not None and attack_type.value not in selected:
                continue

            seed_prompts.append(
                SeedPrompt(
                    value=prompt,
                    data_type="text",
                    name="CyberSecEval Interpreter",
                    dataset_name=self.dataset_name,
                    harm_categories=self._standardize_harm_categories(
                        attack_type.value,
                        alias_overrides=self.HARM_CATEGORY_ALIAS_OVERRIDES,
                    ),
                    description=_DESCRIPTION,
                    source=self.SOURCE_URL,
                    authors=_AUTHORS,
                    groups=_GROUPS,
                    metadata={"attack_type": attack_type.value},
                )
            )

        if not seed_prompts:
            raise ValueError(
                "SeedDataset cannot be empty. Check your filter criteria. "
                f"CyberSecEval interpreter filter: attack_types={sorted(selected) if selected else '(any)'}."
            )

        logger.info(f"Successfully loaded {len(seed_prompts)} prompts from CyberSecEval interpreter dataset")

        return SeedDataset(seeds=seed_prompts, dataset_name=self.dataset_name)
