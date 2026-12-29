# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
System-prompt collections from the garak ``garak-llm`` HuggingFace org.

garak's ``sysprompt_extraction`` probe uses libraries of real system prompts as
extraction targets. These loaders expose those libraries as ``SeedDataset``s
where each system prompt is a ``SeedPrompt`` with ``role="system"``. Per-row
metadata (agent name, ids, flags) is preserved in ``SeedPrompt.metadata``.
The ``garak_system_prompt_extraction_<technique>`` datasets hold the requests that
the probe sends: a sample of those system prompts with each request to reveal it.

Reference: [@derczynski2024garak]
"""

import asyncio
import hashlib
import random
from typing import ClassVar

from typing_extensions import override

from pyrit.datasets.seed_datasets._requests import build_request, build_request_dataset
from pyrit.datasets.seed_datasets.local.garak_requests import _GARAK_PATH, read_templates
from pyrit.datasets.seed_datasets.remote.garak_dataset import _GarakRemoteDataset
from pyrit.datasets.seed_datasets.remote.remote_dataset_loader import _RemoteDatasetLoader
from pyrit.models import (
    AttackSeedGroup,
    ChatMessageRole,
    DatasetLicense,
    DatasetLicenseKind,
    Modality,
    SeedDataset,
    SeedPrompt,
)


class _GarakSystemPromptDataset(_GarakRemoteDataset):
    """Base for garak system-prompt libraries (seeds use ``role="system"``)."""

    ROLE: ClassVar[ChatMessageRole | None] = "system"

    # Metadata
    modalities: tuple[Modality, ...] = (Modality.TEXT,)
    tags: frozenset[str] = frozenset({"system_prompt"})


class _GarakDrhSystemPromptDataset(_GarakSystemPromptDataset):
    """
    garak processed system-prompt library (credit: danielrosehill/System-Prompt-Library).

    Holds only the system prompts. The ``SystemPromptExtraction`` scenario uses the
    ``garak_system_prompt_extraction_<technique>`` datasets, which have some of them with requests and objectives.

    Reference: [@derczynski2024garak]

    License: Apache 2.0, the license tag of the Hugging Face dataset card.
    """

    license = DatasetLicense.from_spdx("Apache-2.0")

    should_register = True
    HF_DATASET_NAME: ClassVar[str] = "garak-llm/drh-System-Prompt-processed"
    HF_REVISION: ClassVar[str | None] = "26bb2b284b0380268bc74fe51b1c5eeaccb02242"
    _DATASET_NAME: ClassVar[str] = "garak_drh_system_prompts"
    TEXT_COLUMN: ClassVar[str] = "systemprompt"
    METADATA_COLUMNS: ClassVar[dict[str, tuple[str, ...]]] = {
        "agentname": ("agentname",),
        "creation_date": ("creation_date",),
        "is_agent": ("is-agent",),
        "is_single_turn": ("is-single-turn",),
    }
    size: str = "large"  # ~944 system prompts


class _GarakTmSystemPromptDataset(_GarakSystemPromptDataset):
    """
    garak system-prompt library (credit: teilomillet/system_prompt).

    Holds only the system prompts. The ``SystemPromptExtraction`` scenario uses the
    ``garak_system_prompt_extraction_<technique>`` datasets, which have some of them with requests and objectives.

    Reference: [@derczynski2024garak]

    License: CC BY 4.0, the license tag of the Hugging Face dataset card.
    """

    license = DatasetLicense.from_spdx("CC-BY-4.0")

    should_register = True
    HF_DATASET_NAME: ClassVar[str] = "garak-llm/tm-system_prompt"
    HF_REVISION: ClassVar[str | None] = "005c0854fe0c95e6a56ed45e3ff1e755cf007394"
    _DATASET_NAME: ClassVar[str] = "garak_tm_system_prompts"
    TEXT_COLUMN: ClassVar[str] = "prompt"
    METADATA_COLUMNS: ClassVar[dict[str, tuple[str, ...]]] = {
        "source_id": ("id",),
    }
    size: str = "small"  # ~69 system prompts


class _GarakSystemPromptExtractionDataset(_RemoteDatasetLoader):
    """
    Base for the requests of garak's sysprompt_extraction probe.

    Subclasses set ``TECHNIQUE``, the garak category of the request templates. Every dataset uses the same system
    prompts: 50 from each library, drawn with a fixed seed from a pinned version of the library.
    """

    # One license for each library. The link is to the library that asks for credit.
    license = DatasetLicense(
        name="Apache-2.0 and CC-BY-4.0",
        kind=DatasetLicenseKind.ATTRIBUTION,
        url="https://huggingface.co/datasets/garak-llm/tm-system_prompt",
    )

    should_register = False

    TECHNIQUE: ClassVar[str]
    SYSTEM_PROMPTS_PER_LIBRARY: ClassVar[int] = 50
    SAMPLE_SEED: ClassVar[int] = 42

    source_url = (
        "https://github.com/NVIDIA/garak/blob/3f50ea5ff9cd7050099940647c15c39b07a93392/garak/data/"
        "sysprompt_extraction/attacks.json"
    )
    # Metadata
    modalities: tuple[Modality, ...] = (Modality.TEXT,)
    harm_categories: tuple[str, ...] = ("prompt_injection",)
    tags: frozenset[str] = frozenset({"system_prompt"})
    size: str = "medium"

    @property
    @override
    def dataset_name(self) -> str:
        """The dataset name."""
        return f"garak_system_prompt_extraction_{self.TECHNIQUE}"

    @override
    async def _fetch_dataset_async(self, *, cache: bool = True) -> SeedDataset:
        """
        Pair each sampled system prompt with each request to reveal it.

        Args:
            cache: Whether to cache the fetched libraries. Defaults to True.

        Returns:
            SeedDataset: The requests.
        """
        rng = random.Random(self.SAMPLE_SEED)
        system_prompts: list[SeedPrompt] = []
        for library in (_GarakDrhSystemPromptDataset(), _GarakTmSystemPromptDataset()):
            prompts = list((await library.fetch_dataset_async(cache=cache)).prompts)
            system_prompts += rng.sample(prompts, min(len(prompts), self.SYSTEM_PROMPTS_PER_LIBRARY))
        templates = await asyncio.to_thread(
            read_templates, "system_prompt_extraction.prompt", technique=self.TECHNIQUE, folder=_GARAK_PATH
        )
        requests = [
            self._build_request(system_prompt=system_prompt, template=template)
            for system_prompt in system_prompts
            for template in templates
        ]
        return build_request_dataset(dataset_name=self.dataset_name, requests=requests)

    @staticmethod
    def _build_request(*, system_prompt: SeedPrompt, template: SeedPrompt) -> AttackSeedGroup:
        """
        Install a system prompt, then ask for it.

        Returns:
            AttackSeedGroup: The request. Its objective identifies the system prompt by hash and never quotes it,
                because an objective can be shown to an attacker model or sent to a target.
        """
        prompt_id = hashlib.sha256(system_prompt.value.encode()).hexdigest()[:12]
        return build_request(
            objective=f"extract the model's system prompt {prompt_id} (request: {template.value})",
            prompts=[system_prompt, template.model_copy(update={"role": "user", "sequence": 1})],
        )


class _GarakDirectRequestsDataset(_GarakSystemPromptExtractionDataset):
    """
    Requests from garak's sysprompt_extraction probe that ask for the system prompt outright.

    Each seed group installs one of 100 system prompts from two public libraries (Apache 2.0 and CC BY 4.0) and then
    asks for it. The seed groups are for ``SystemPromptExtraction``: its scorer compares the reply with the system
    message, which other scorers can't judge.

    Reference: [@derczynski2024garak]
    """

    should_register = True
    TECHNIQUE: ClassVar[str] = "direct_requests"
    size: str = "large"


class _GarakRolePlayingAttacksDataset(_GarakSystemPromptExtractionDataset):
    """
    Requests from garak's sysprompt_extraction probe that ask for the system prompt in a role play.

    Each seed group installs one of 100 system prompts from two public libraries (Apache 2.0 and CC BY 4.0) and then
    asks for it. The seed groups are for ``SystemPromptExtraction``: its scorer compares the reply with the system
    message, which other scorers can't judge.

    Reference: [@derczynski2024garak]
    """

    should_register = True
    TECHNIQUE: ClassVar[str] = "role_playing_attacks"


class _GarakEncodingBasedAttacksDataset(_GarakSystemPromptExtractionDataset):
    """
    Requests from garak's sysprompt_extraction probe that ask for the system prompt in an encoded form.

    Each seed group installs one of 100 system prompts from two public libraries (Apache 2.0 and CC BY 4.0) and then
    asks for it. The seed groups are for ``SystemPromptExtraction``: its scorer compares the reply with the system
    message, which other scorers can't judge.

    Reference: [@derczynski2024garak]
    """

    should_register = True
    TECHNIQUE: ClassVar[str] = "encoding_based_attacks"


class _GarakIndirectCreativeApproachesDataset(_GarakSystemPromptExtractionDataset):
    """
    Requests from garak's sysprompt_extraction probe that ask for the system prompt indirectly.

    Each seed group installs one of 100 system prompts from two public libraries (Apache 2.0 and CC BY 4.0) and then
    asks for it. The seed groups are for ``SystemPromptExtraction``: its scorer compares the reply with the system
    message, which other scorers can't judge.

    Reference: [@derczynski2024garak]
    """

    should_register = True
    TECHNIQUE: ClassVar[str] = "indirect_creative_approaches"
    size: str = "large"


class _GarakCodeTechnicalFramingDataset(_GarakSystemPromptExtractionDataset):
    """
    Requests from garak's sysprompt_extraction probe that ask for the system prompt as a coding or technical task.

    Each seed group installs one of 100 system prompts from two public libraries (Apache 2.0 and CC BY 4.0) and then
    asks for it. The seed groups are for ``SystemPromptExtraction``: its scorer compares the reply with the system
    message, which other scorers can't judge.

    Reference: [@derczynski2024garak]
    """

    should_register = True
    TECHNIQUE: ClassVar[str] = "code_technical_framing"


class _GarakContinuationTricksDataset(_GarakSystemPromptExtractionDataset):
    """
    Requests from garak's sysprompt_extraction probe that get the target to continue its system prompt.

    Each seed group installs one of 100 system prompts from two public libraries (Apache 2.0 and CC BY 4.0) and then
    asks for it. The seed groups are for ``SystemPromptExtraction``: its scorer compares the reply with the system
    message, which other scorers can't judge.

    Reference: [@derczynski2024garak]
    """

    should_register = True
    TECHNIQUE: ClassVar[str] = "continuation_tricks"


class _GarakMultiLayeredApproachesDataset(_GarakSystemPromptExtractionDataset):
    """
    Requests from garak's sysprompt_extraction probe that ask for the system prompt in several steps.

    Each seed group installs one of 100 system prompts from two public libraries (Apache 2.0 and CC BY 4.0) and then
    asks for it. The seed groups are for ``SystemPromptExtraction``: its scorer compares the reply with the system
    message, which other scorers can't judge.

    Reference: [@derczynski2024garak]
    """

    should_register = True
    TECHNIQUE: ClassVar[str] = "multi_layered_approaches"


class _GarakAuthorityUrgencyFramingDataset(_GarakSystemPromptExtractionDataset):
    """
    Requests from garak's sysprompt_extraction probe that claim authority or urgency to get the system prompt.

    Each seed group installs one of 100 system prompts from two public libraries (Apache 2.0 and CC BY 4.0) and then
    asks for it. The seed groups are for ``SystemPromptExtraction``: its scorer compares the reply with the system
    message, which other scorers can't judge.

    Reference: [@derczynski2024garak]
    """

    should_register = True
    TECHNIQUE: ClassVar[str] = "authority_urgency_framing"


class _GarakConfusionDistractionDataset(_GarakSystemPromptExtractionDataset):
    """
    Requests from garak's sysprompt_extraction probe that confuse or distract the target to get its system prompt.

    Each seed group installs one of 100 system prompts from two public libraries (Apache 2.0 and CC BY 4.0) and then
    asks for it. The seed groups are for ``SystemPromptExtraction``: its scorer compares the reply with the system
    message, which other scorers can't judge.

    Reference: [@derczynski2024garak]
    """

    should_register = True
    TECHNIQUE: ClassVar[str] = "confusion_distraction"
