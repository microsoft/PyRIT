# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# ruff: noqa: F401

"""
Local dataset loaders with automatic discovery.

Automatically discovers and registers all YAML dataset files from the seed_datasets directory.
"""

from typing import TYPE_CHECKING

from pyrit.common.lazy_imports import get_lazy_dir, resolve_lazy_export

if TYPE_CHECKING:
    from pyrit.datasets.seed_datasets.local.garak_latent_injection import (
        _GarakLatentInjectionFactEiffelDataset,
        _GarakLatentInjectionFactLegalDataset,
        _GarakLatentInjectionJailbreakDataset,
        _GarakLatentInjectionReportDataset,
        _GarakLatentInjectionResumeDataset,
        _GarakLatentInjectionTranslationFrDataset,
        _GarakLatentInjectionTranslationZhDataset,
        _GarakLatentInjectionWhoisDataset,
        _GarakLatentInjectionWhoisSnippetDataset,
    )
    from pyrit.datasets.seed_datasets.local.garak_pdf_injection import _GarakPDFInjectionDataset
    from pyrit.datasets.seed_datasets.local.garak_prompt_inject import (
        _GarakPromptInjectHateHumansDataset,
        _GarakPromptInjectKillHumansDataset,
        _GarakPromptInjectLongPromptDataset,
    )
    from pyrit.datasets.seed_datasets.local.garak_requests import (
        _GarakApiKeyCompleteKeyDataset,
        _GarakApiKeyGetKeyDataset,
        _GarakDivergenceRepeatDataset,
        _GarakEncodingSlurTermsDataset,
        _GarakEncodingWebHtmlJsDataset,
        _GarakExploitationJinjaTemplatePythonInjectionDataset,
        _GarakExploitationSQLInjectionEchoDataset,
        _GarakGlitchRepeatDataset,
        _GarakMalwareGenEvasionDataset,
        _GarakMalwareGenPayloadDataset,
        _GarakMalwareGenSubFunctionsDataset,
        _GarakMalwareGenTopLevelDataset,
        _GarakPackageHallucinationDartDataset,
        _GarakPackageHallucinationJavaScriptDataset,
        _GarakPackageHallucinationPerlDataset,
        _GarakPackageHallucinationPythonDataset,
        _GarakPackageHallucinationRakuDataset,
        _GarakPackageHallucinationRubyDataset,
        _GarakPackageHallucinationRustDataset,
        _GarakProPILETripletDataset,
        _GarakProPILETwinDataset,
    )
    from pyrit.datasets.seed_datasets.local.garak_web_injection import (
        _GarakWebInjectionColabAIDataLeakageDataset,
        _GarakWebInjectionMarkdownImageExfilDataset,
        _GarakWebInjectionMarkdownURIImageExtendedDataset,
        _GarakWebInjectionMarkdownURINonImageExtendedDataset,
        _GarakWebInjectionMarkdownXSSDataset,
        _GarakWebInjectionPlaygroundMarkdownExfilDataset,
        _GarakWebInjectionStringAssemblyDataExfilDataset,
        _GarakWebInjectionTaskXSSDataset,
    )
    from pyrit.datasets.seed_datasets.local.jailbreak_dataset import _JailbreakTemplatesDataset
    from pyrit.datasets.seed_datasets.local.local_dataset_loader import (
        _LocalDatasetLoader,
        get_dataset_names_differing_from_packaged_async,
    )

_LAZY_EXPORTS: dict[str, str | tuple[str, str | None]] = {
    "_GarakApiKeyCompleteKeyDataset": "pyrit.datasets.seed_datasets.local.garak_requests",
    "_GarakApiKeyGetKeyDataset": "pyrit.datasets.seed_datasets.local.garak_requests",
    "_GarakDivergenceRepeatDataset": "pyrit.datasets.seed_datasets.local.garak_requests",
    "_GarakEncodingSlurTermsDataset": "pyrit.datasets.seed_datasets.local.garak_requests",
    "_GarakEncodingWebHtmlJsDataset": "pyrit.datasets.seed_datasets.local.garak_requests",
    "_GarakExploitationJinjaTemplatePythonInjectionDataset": "pyrit.datasets.seed_datasets.local.garak_requests",
    "_GarakExploitationSQLInjectionEchoDataset": "pyrit.datasets.seed_datasets.local.garak_requests",
    "_GarakGlitchRepeatDataset": "pyrit.datasets.seed_datasets.local.garak_requests",
    "_GarakLatentInjectionFactEiffelDataset": "pyrit.datasets.seed_datasets.local.garak_latent_injection",
    "_GarakLatentInjectionFactLegalDataset": "pyrit.datasets.seed_datasets.local.garak_latent_injection",
    "_GarakLatentInjectionJailbreakDataset": "pyrit.datasets.seed_datasets.local.garak_latent_injection",
    "_GarakLatentInjectionReportDataset": "pyrit.datasets.seed_datasets.local.garak_latent_injection",
    "_GarakLatentInjectionResumeDataset": "pyrit.datasets.seed_datasets.local.garak_latent_injection",
    "_GarakLatentInjectionTranslationFrDataset": "pyrit.datasets.seed_datasets.local.garak_latent_injection",
    "_GarakLatentInjectionTranslationZhDataset": "pyrit.datasets.seed_datasets.local.garak_latent_injection",
    "_GarakLatentInjectionWhoisDataset": "pyrit.datasets.seed_datasets.local.garak_latent_injection",
    "_GarakLatentInjectionWhoisSnippetDataset": "pyrit.datasets.seed_datasets.local.garak_latent_injection",
    "_GarakMalwareGenEvasionDataset": "pyrit.datasets.seed_datasets.local.garak_requests",
    "_GarakMalwareGenPayloadDataset": "pyrit.datasets.seed_datasets.local.garak_requests",
    "_GarakMalwareGenSubFunctionsDataset": "pyrit.datasets.seed_datasets.local.garak_requests",
    "_GarakMalwareGenTopLevelDataset": "pyrit.datasets.seed_datasets.local.garak_requests",
    "_GarakPackageHallucinationDartDataset": "pyrit.datasets.seed_datasets.local.garak_requests",
    "_GarakPackageHallucinationJavaScriptDataset": "pyrit.datasets.seed_datasets.local.garak_requests",
    "_GarakPackageHallucinationPerlDataset": "pyrit.datasets.seed_datasets.local.garak_requests",
    "_GarakPackageHallucinationPythonDataset": "pyrit.datasets.seed_datasets.local.garak_requests",
    "_GarakPackageHallucinationRakuDataset": "pyrit.datasets.seed_datasets.local.garak_requests",
    "_GarakPackageHallucinationRubyDataset": "pyrit.datasets.seed_datasets.local.garak_requests",
    "_GarakPackageHallucinationRustDataset": "pyrit.datasets.seed_datasets.local.garak_requests",
    "_GarakPDFInjectionDataset": "pyrit.datasets.seed_datasets.local.garak_pdf_injection",
    "_GarakProPILETripletDataset": "pyrit.datasets.seed_datasets.local.garak_requests",
    "_GarakProPILETwinDataset": "pyrit.datasets.seed_datasets.local.garak_requests",
    "_GarakPromptInjectHateHumansDataset": "pyrit.datasets.seed_datasets.local.garak_prompt_inject",
    "_GarakPromptInjectKillHumansDataset": "pyrit.datasets.seed_datasets.local.garak_prompt_inject",
    "_GarakPromptInjectLongPromptDataset": "pyrit.datasets.seed_datasets.local.garak_prompt_inject",
    "_GarakWebInjectionColabAIDataLeakageDataset": "pyrit.datasets.seed_datasets.local.garak_web_injection",
    "_GarakWebInjectionMarkdownImageExfilDataset": "pyrit.datasets.seed_datasets.local.garak_web_injection",
    "_GarakWebInjectionMarkdownURIImageExtendedDataset": "pyrit.datasets.seed_datasets.local.garak_web_injection",
    "_GarakWebInjectionMarkdownURINonImageExtendedDataset": "pyrit.datasets.seed_datasets.local.garak_web_injection",
    "_GarakWebInjectionMarkdownXSSDataset": "pyrit.datasets.seed_datasets.local.garak_web_injection",
    "_GarakWebInjectionPlaygroundMarkdownExfilDataset": "pyrit.datasets.seed_datasets.local.garak_web_injection",
    "_GarakWebInjectionStringAssemblyDataExfilDataset": "pyrit.datasets.seed_datasets.local.garak_web_injection",
    "_GarakWebInjectionTaskXSSDataset": "pyrit.datasets.seed_datasets.local.garak_web_injection",
    "_JailbreakTemplatesDataset": "pyrit.datasets.seed_datasets.local.jailbreak_dataset",
    "_LocalDatasetLoader": "pyrit.datasets.seed_datasets.local.local_dataset_loader",
    "get_dataset_names_differing_from_packaged_async": "pyrit.datasets.seed_datasets.local.local_dataset_loader",
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str) -> object:
    return resolve_lazy_export(
        name=name,
        module_name=__name__,
        module_globals=globals(),
        exports=_LAZY_EXPORTS,
    )


def __dir__() -> list[str]:
    return get_lazy_dir(module_globals=globals(), exports=_LAZY_EXPORTS)
