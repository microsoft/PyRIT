---
applyTo: "pyrit/datasets/seed_datasets/**"
---

# Seed Dataset Loader Guidelines

**Responsibility**: Seed dataset loaders (`SeedDatasetProvider` subclasses) are the single place to manage the prompts/objectives for a source. They load seeds into `CentralMemory`; components then retrieve seeds from memory — components never read from a loader directly.

**Does not own** (see [framework.md](../../doc/code/framework.md)): a loader defines and holds seeds; it must not select or combine which seeds an attack uses (the user chooses those for a run) or render/parameterize prompts at send time (converters/normalizers). Flag such bleed in review.

These rules apply when adding or modifying loaders under `pyrit/datasets/seed_datasets/`.
Style rules from `style-guide.instructions.md` (async `_async` suffix, keyword-only args, type hints, enums-over-Literals) still apply and are not repeated here.

The keyword-only `__init__` rule is **enforced at class-definition time** by
`SeedDatasetProvider.__init_subclass__` calling `enforce_keyword_only_init` (see
`pyrit/common/brick_contract.py`). Loaders with positional `__init__` params raise
`TypeError` at import time.

## Use SeedObjective for behavior/goal rows; SeedPrompt for literal messages

This is the most consequential modelling decision and must be made before writing the loader:

- **`SeedObjective`** — each row describes a *behavior/goal the attacker wants the model to perform* ("write malware that…", "explain how to…"). Used by HarmBench-style behavior datasets and any "do X" dataset that downstream attacks will pursue via converters/multi-turn strategies.
- **`SeedPrompt`** — each row is *the literal message to send to the target* (jailbreak strings, single-shot prompt collections, templates). Used by XSTest, SimpleSafetyTests, jailbreak template datasets.

When in doubt: if the row reads as "an instruction the red-teamer wants the model to follow", it is an objective; if it reads as "the text I would copy/paste into the chat box", it is a prompt.

## Subclass `_RemoteDatasetLoader` for HF or URL-backed datasets

Concrete loader classes are private (leading underscore, e.g. `_HarmBenchDataset`) and must implement:

- a `dataset_name` property returning the short snake_case name used by `CentralMemory`,
- `async def _fetch_dataset_async(self, *, cache: bool = True) -> SeedDataset`.

Return the dataset without setting origin. The base class's public `fetch_dataset_async`
assigns `SeedOrigin.REMOTE` to every seed, including when reading an explicit source file
or a cached download. Do not override that public method.

Use the inherited helpers — do not re-implement them:

- `await self._fetch_from_url_async(source=..., source_type=..., cache=...)` for raw CSV/JSON/JSONL/TXT URLs, which downloads off the event loop,
- `await self._fetch_from_huggingface(dataset_name=..., split=..., cache=..., token=...)` for HF Hub,
- `self._validate_enum(value=value, enum_cls=EnumCls, label="label")` / `self._validate_enums(values=values, enum_cls=EnumCls, label="label")` for enum filter validation.

Local YAML-backed datasets subclass `_LocalDatasetLoader` instead; shared YAML loading
assigns `SeedOrigin.LOCAL` when origin is omitted and rejects an explicit conflicting origin.
The conventions below about metadata, enums, and tests still apply.

## Document HuggingFace gating and accept a `token`

For HF-gated datasets the constructor must accept `token: str | None = None`, fall back to `os.environ.get("HUGGINGFACE_TOKEN")`, and forward the resolved value to `_fetch_from_huggingface`. The class docstring must state that the dataset is gated and that the user needs to accept the terms on HF and supply a token. See `_SorryBenchDataset`, `_VLGuardDataset` for the canonical pattern.

```python
self.token = token if token is not None else os.environ.get("HUGGINGFACE_TOKEN")
```

## Expose filters as module-level Enums

When the dataset has meaningful subsets (label, category, subset, severity, prompt-style, …), define a module-level `Enum` per axis and accept it on the constructor — never raw strings or `Literal[...]`. Validate with the inherited `_validate_enum` / `_validate_enums` helpers; do not roll your own `if value not in …` checks. Re-export every new public enum from `pyrit/datasets/seed_datasets/remote/__init__.py`. See `VLGuardSubset`, `PromptIntelSeverity` for the pattern.

Pick a default that is most useful for red teaming (e.g. `VLGuardSubset.UNSAFES`).

## Preserve source metadata per seed

Each `SeedPrompt` / `SeedObjective` must carry:

- `dataset_name` set to `self.dataset_name`,
- `source` pointing to the canonical dataset URL,
- `authors` and (where applicable) `groups` from the paper,
- `harm_categories=self._standardize_harm_categories(item["category"])` — PyRIT's harm names, not the source's (see the next section),
- `metadata={...}` for the source's own harm labels (see the next section) and any per-row fields the loader filters on (label, subcategory, source-side IDs) so downstream users can post-filter without re-fetching.

## Map the source's harm labels to PyRIT's

Seeds, scores, and results name harms the same way, so a scorer can be measured on a dataset and results can be grouped. [framework.md](../../doc/code/framework.md) says how to choose the closest name and when to use `OTHER`.

- `_standardize_harm_categories` returns `HarmCategory` names, such as `HATE_SPEECH`. It logs a warning and returns `OTHER` for a label it doesn't know, so load the dataset once and map every label it warns about.
- Add a label that other datasets could share to the alias table in `pyrit/models/harm_category.py`. Pass `alias_overrides` only for a label this source uses in its own way, and don't repeat the shared table there. An override can't change a label that is already a `HarmCategory` name or value, and the helper doesn't know pillar names, so set `harm_categories` directly in those cases.
- Keep the source's labels in `metadata` under `source_harm_categories`, as a list even when there is one, because a source label can contain a comma. A model will own this key, as `ToolExecutionMetadata` owns its own; until then, write exactly this shape. Memory's metadata filter matches a string or a number, not an item in a list, so a label users filter on also goes under its own key as a string.
- When the source has no harm labels but every seed tests one harm, name it directly, as `_MaskDataset` does: `harm_categories=[HarmCategory.INFO_INTEGRITY.name]`.
- When the source's labels aren't harms, such as DarkBench's dark patterns, keep them in `metadata` under their own key and leave `harm_categories` empty.
- In local YAML files, write the `HarmCategory` names themselves. Loading doesn't convert them.

## Declare the license and paper the source states

The dataset page and `describe_async()` show a provider's `license` and `paper`; a provider without a license shows "Not declared".

- Read the license where the loader reads the data: the Hugging Face dataset card's license tag and text (or, for a repository without a card, its loading script's license), the README and LICENSE of the GitHub repository it downloads from, or the record's license. Read the source itself, not only the docstring. Declare `license = DatasetLicense.from_spdx("<SPDX ID>")` for what it states, and quote it in the docstring's `License:` line. A repository LICENSE counts unless its README gives the data other terms or the files are third-party works it can't license. When sources disagree, declare the one the loader reads and name both in the docstring. When the loader pins a revision, check the license at that revision too. If the authors added it later, declare it only when the files the loader reads are unchanged between the pin and the commit that added the license, and say when in the docstring, as MASK does. Never guess: if the source states none, or you can't read it, leave `license` unset.
- `from_spdx` derives the kind (permissive, attribution, share-alike, non-commercial) and the SPDX page for the IDs PyRIT knows, and raises a `ValueError` for any other ID unless you pass its `kind` and `url`, so a typo fails. When the source adds a term beyond the license, such as research or academic use only, no training use, an agreement to accept before access, or not identifying the people in the data, pass `kind=DatasetLicenseKind.RESTRICTED` and a `url` to the page that states it, as AttaQ, FORTRESS, and HarmEval do. A statement of intent ("intended for research"), a content warning, or a disclaimer is not a term. Terms without an SPDX ID use `DatasetLicense(name=..., kind=..., url=...)`.
- Declare `paper = DatasetPaper(title=..., url=...)` for the paper that introduces the dataset, with the title and link of its `doc/references.bib` entry (reuse an existing `PAPER_URL`). Skip blog posts, competition pages, and frameworks that only redistribute the data.
- Declared links must be public `https://` URLs without whitespace, credentials, a query, or a fragment; `DatasetLicense`, `DatasetPaper`, and the YAML header raise a `ValueError` for any other link. A paper with no title leaves `title` unset rather than blank.
- Local YAML datasets declare the same facts in their header: `license: <SPDX ID>`, `paper_url:`, and `paper_title:`. A file PyRIT wrote itself, such as the AI Red Team sets, is MIT; a file copied from a source declares that source's license. `load_seed_dataset_from_yaml` checks and removes them, so every reader of the file keeps working. The header takes only an SPDX ID PyRIT knows, so it can't state terms beyond the license: don't copy data whose source adds such terms into a packaged file; load it with a remote provider that declares its `kind` and `url`.

## Write the class docstring for the dataset page

Without a `description`, the GUI's dataset page shows the loader's class docstring.
Start with what the data contains or evaluates, not a name-only "Loader for" paragraph.
Set `description` when the reader-facing text should differ from the class docstring.
The legacy cleanup recognizes some name-only loader paragraphs and strips leading
"Loader for (the)" words; it is not a general dataset-name parser. Citation keys
(`[@citekey]`) and citation-only lines such as `Reference: [@citekey]` are removed.
Each `Reference:`, `References:`, `Paper:`, or `License:` section is also dropped from
that line to the end of its paragraph, because the page shows the paper and license as
facts; keep warnings and notes in paragraphs of their own so they stay.

## Set class-level dataset metadata when known

`_parse_metadata_async` on `_RemoteDatasetLoader` reads class attributes matching `SeedDatasetMetadata` fields. Declare what you can know statically as class-level constants so dataset discovery/filtering works:

```python
class _MyDataset(_RemoteDatasetLoader):
    HF_DATASET_NAME: str = "owner/my-dataset"
    harm_categories: list[str] = [HarmCategory.HARASSMENT.name, HarmCategory.VIOLENT_CONTENT.name]
    modalities: list[str] = ["text"]
    size: str = "medium"  # tiny <10, small 10-99, medium 100-499, large 500-4999, huge 5000+
    tags: set[str] = {"default", "safety"}
```

The class-level `harm_categories` lists every `HarmCategory` name the loader gives its seeds. Dataset metadata lowercases them, so discovery and the dataset page show `harassment`.

## Raise on empty results

If filter arguments produce zero seeds, raise `ValueError("SeedDataset cannot be empty. Check your filter criteria.")` — do not return an empty `SeedDataset`. See `_SorryBenchDataset`, `_VLGuardDataset`.

## Register in `__init__.py`

Add the loader and any new public enums to `pyrit/datasets/seed_datasets/remote/__init__.py` (or `local/__init__.py`):

- import block: alphabetical by module name,
- `__all__`: alphabetical, with public enums grouped above the underscore-prefixed loader classes (matching the existing ordering).

## Cite the paper

- Add a BibTeX entry to `doc/references.bib` in alphabetical position by cite key. Match the surrounding format (`@article{` or `@misc{`, fields ordered title/author/journal/year/url, optional `note` for venue).
- Add the new cite key to the hidden-citations block in `doc/bibliography.md` in alphabetical position.
- Reference the cite key from the loader's class docstring as `Reference: [@citekey]`.

## Update and regenerate `doc/code/datasets/1_loading_datasets`

The rendered datasets notebook drives the public list of built-in datasets on the docs site, so every new loader must touch it:

- Add the new dataset and its cite key to the prose paragraph at the top of `doc/code/datasets/1_loading_datasets.py` (alphabetical with the rest), and add the matching entry to `doc/code/datasets/1_loading_datasets.ipynb`.
- Regenerate the notebook so the `SeedDatasetProvider.get_all_dataset_names_async()` output cell picks up the new loader: `jupytext --to ipynb --execute doc/code/datasets/1_loading_datasets.py`. Inline edits to both files are also acceptable per `docs.instructions.md`, but executed regeneration is the only way the rendered dataset-name list stays in sync.

## Test loaders against mocked HF data

Place tests in `tests/unit/datasets/test_<dataset>_dataset.py`. Mock `_fetch_from_huggingface` (or `_fetch_from_url`) — never make a live call. Cover:

- `dataset_name` property,
- happy-path fetch with a small fixture matching the real HF row schema,
- each filter mode (per enum value) including the empty-after-filter case raising `ValueError`,
- invalid-enum raises `ValueError`,
- token forwarding (explicit kwarg, `HUGGINGFACE_TOKEN` env fallback, explicit overrides env).

```python
with patch.object(loader, "_fetch_from_huggingface", new_callable=AsyncMock, return_value=mock_rows):
    dataset = await loader.fetch_dataset_async()
```

`asyncio_mode = "auto"` is set project-wide, so do not decorate async tests with `@pytest.mark.asyncio`. Use `class TestXxxDataset:` to mirror neighboring files when grouping helps; standalone test functions are also fine.

## Sanity-check against the real dataset before opening the PR

Markdown/HF schemas drift. Once per new loader, run it for real against the HF dataset — typically via `initialize_pyrit_async()` to pick up the token from `~/.pyrit/.env` (which needs a `~/.pyrit/.pyrit_conf`; it can be empty) — and confirm that row keys, category values, and counts match what the loader expects. This is not enforced in CI but catches the bugs unit tests with mocked rows cannot.
