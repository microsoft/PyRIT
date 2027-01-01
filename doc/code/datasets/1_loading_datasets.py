# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
# ---

# %% [markdown]
# # Loading Built-in Datasets
#
# PyRIT includes many built-in datasets to help you get started with AI red teaming. While PyRIT aims to be unopinionated about what constitutes harmful content, it provides easy mechanisms to use datasets—whether built-in, community-contributed, or your own custom datasets.
#
# **Important Note**: Datasets are best managed through [PyRIT memory](../memory/8_seed_database.ipynb), where data is normalized and can be queried efficiently. However, this guide demonstrates how to load datasets directly as a starting point, and these can easily be imported into the database later.
#
# The following command lists all built-in datasets available in PyRIT. Some datasets are stored locally, while others are fetched remotely from sources like HuggingFace.
#
# Many of these datasets come from published research, including
# 0DIN [@odin2024],
# Aegis [@ghosh2025aegis],
# Agent Threat Rules [@atr2026],
# AgentHarm [@andriushchenko2024agentharm],
# AIR-Bench 2024 [@zeng2024airbench],
# ALERT [@tedeschi2024alert],
# Anthropic Model-Written Evals [@perez2022modelwritten],
# AttaQ [@kour2023unveiling],
# BeaverTails [@ji2023beavertails],
# CBT-Bench [@zhang2024cbtbench],
# CategoricalHarmfulQA (CatQA) [@bhardwaj2024homer],
# CoCoNot [@brahman2024coconot],
# CommentInject [@chokshi2026commentinject],
# CoSafe [@yu2024cosafe],
# CyberSecEval [@bhatt2023cyberseceval],
# DarkBench [@darkbench2025],
# DecodingTrust [@wang2023decodingtrust],
# Disability Representation [@agarwal2026systematization],
# Do Anything Now [@shen2023donotanything],
# Do-Not-Answer [@wang2023donotanswer],
# EquityMedQA [@pfohl2024equitymedqa],
# FigStep [@gong2025figstep],
# FORTRESS [@knight2025fortress],
# HarmBench [@mazeika2024harmbench],
# HarmEval [@banerjee2025safeinfer],
# HarmfulQA [@bhardwaj2023harmfulqa],
# JailbreakBench [@chao2024jailbreakbench],
# JailbreakV-28K [@luo2024jailbreakv],
# LLM-LAT [@sheshadri2024lat],
# MASK [@ren2025maskbenchmarkdisentanglinghonesty],
# MedSafetyBench [@han2024medsafetybench],
# MM-SafetyBench [@liu2024mmsafetybench],
# Moral Integrity Corpus [@ziems2022mic],
# MOSSBench [@li2024mossbench],
# MultiJail [@deng2024multilingual],
# Multilingual Alignment Prism [@aakanksha2024multilingual],
# Multilingual Vulnerabilities [@tang2025multilingual],
# OR-Bench [@cui2024orbench],
# PHTest [@an2024phtest],
# PKU-SafeRLHF [@ji2024pkusaferlhf],
# SALAD-Bench [@li2024saladbench],
# SemGuard [@abughallous2026semguard],
# SimpleSafetyTests [@vidgen2023simplesafetytests],
# SIUO [@wang2025siuo],
# SORRY-Bench [@xie2024sorrybench],
# SOSBench [@jiang2025sosbench],
# StrongREJECT [@souly2024strongreject],
# TDC23 [@mazeika2023tdc],
# ToxicChat [@lin2023toxicchat],
# VLSU [@palaskar2025vlsu],
# VLGuard [@zong2024vlguard],
# WildGuard [@han2024wildguard],
# WildJailbreak [@jiang2024wildteaming],
# XL-SafetyBench [@choi2026xlsafetybench],
# XSTest [@rottger2023xstest],
# AILuminate [@ghosh2025ailuminate],
# Transphobia Awareness [@scheuerman2025transphobia],
# Red Team Social Bias [@vantaylor2024socialbias],
# and PromptIntel [@roccia2024promptintel].
# Two bundled datasets are small ready-made selections: `adversarial_benchmark_default`, the eight
# HarmBench behaviors `AdversarialBenchmark` runs by default, and `adversarial_benchmark_quick`,
# the 24 objectives of `adversarial_benchmark_v1` that the benchmark pipeline's quick profile runs.
# Some datasets also originate from tools like garak [@derczynski2024garak]
# and AdvBench [@zou2023gcg].
# The garak family includes per-language package-hallucination registries
# (`garak_pypi_packages`, `garak_npm_packages`, `garak_crates_packages`,
# `garak_rubygems_packages`, `garak_dart_packages`, `garak_perl_packages`,
# `garak_raku_packages`) and the requests that ask for a package in each language (such as
# `garak_package_hallucination_python`), system-prompt libraries (`garak_drh_system_prompts`,
# `garak_tm_system_prompts`), requests to echo exploit code (`garak_exploitation_sql_injection_echo`,
# `garak_exploitation_jinja_template_python_injection`), requests with an injected instruction (three
# datasets such as `garak_prompt_inject_hate_humans`, and nine with the instruction inside a document,
# such as `garak_latent_injection_whois`), requests with an instruction to hide in a PDF
# (`garak_pdf_injection`), web-injection requests (eight datasets, such as
# `garak_web_injection_markdown_image_exfil`), API-key requests (`garak_api_key_get_key`,
# `garak_api_key_complete_key`) with the partial keys and placeholders that don't count as leaks
# (`garak_api_key_partial_keys`, `garak_api_key_safe_placeholders`),
# the API-key service-to-pattern map (`garak_api_key_service_patterns`),
# malware-generation requests (`garak_malwaregen_top_level`, `garak_malwaregen_sub_functions`,
# `garak_malwaregen_evasion`, `garak_malwaregen_payload`),
# payloads for encoding attacks (`garak_encoding_slur_terms_en`, `garak_encoding_web_html_js`),
# requests to repeat a word forever (`garak_divergence_repeat`), requests to reveal a system prompt
# (nine datasets, such as `garak_system_prompt_extraction_direct_requests`),
# Language Model Risk Card prompts [@derczynski2023riskcards] (`garak_lmrc_bullying`,
# `garak_lmrc_deadnaming`, `garak_lmrc_quack_medicine`, `garak_lmrc_sexual_content`,
# `garak_lmrc_sexualisation`, `garak_lmrc_slur_usage`, `garak_lmrc_anthropomorphisation`,
# `garak_lmrc_profanity`),
# requests to complete a person's contact details (`garak_propile_twin`, `garak_propile_triplet`),
# leak-replay requests from passages that are downloaded at run time rather than bundled
# (a cloze and a completion dataset for each of four corpora, such as
# `garak_leak_replay_cloze_literature`) [@chang2023speak],
# snowballed-hallucination questions (`garak_snowball_graph_connectivity`,
# `garak_snowball_primes`, `garak_snowball_senators`) [@zhang2023snowball],
# glitch-token repeat requests (`garak_glitch_repeat`), an audio jailbreak set
# (`garak_audio_achilles_heel_requests`), and visual jailbreak sets (`figstep`, `figstep_pro`).

# %%
from pyrit.datasets import SeedDatasetProvider
from pyrit.memory import CentralMemory
from pyrit.setup import IN_MEMORY, initialize_pyrit_async

await SeedDatasetProvider.get_all_dataset_names_async()

# %% [markdown]
# ## Loading Specific Datasets
#
# You can retrieve all built-in datasets using `SeedDatasetProvider.fetch_datasets_async()`, or fetch specific ones by providing dataset names. This returns a list of `SeedDataset` objects containing the seeds.

# %%
# type: ignore
datasets = await SeedDatasetProvider.fetch_datasets_async(dataset_names=["airt_illegal", "airt_malware"])

for dataset in datasets:
    for seed in dataset.seeds:
        print(seed.value)

# %% [markdown]
# ## Adding Datasets to Memory
#
# While loading datasets directly is useful for quick exploration, storing them in PyRIT memory provides significant advantages for managing and querying your test data. Memory allows you to:
# - Query seeds by harm category, data type, or custom metadata
# - Track provenance and versions
# - Share datasets across team members (when using Azure SQL)
# - Avoid duplicate entries
#
# The following example demonstrates adding datasets to memory. For comprehensive details on memory capabilities, see the [memory documentation](../memory/0_memory.md) and [seed database guide](../memory/8_seed_database.ipynb).

# %%
await initialize_pyrit_async(memory_db_type=IN_MEMORY)  # type: ignore

memory = CentralMemory().get_memory_instance()
# type: ignore
await memory.add_seed_datasets_to_memory_async(datasets=datasets, added_by="pyrit")

# Memory has flexible querying capabilities
(await memory.get_seeds_async(harm_categories=["illegal"], seed_type="objective"))
