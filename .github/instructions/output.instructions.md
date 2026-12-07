---
applyTo: "pyrit/output/**"
---

# PyRIT Output Module — Coding & Review Guidelines

For full architecture documentation, usage examples, and extension guides, see [doc/code/output/0_output.py](../../../doc/code/output/0_output.py).

This file covers the rules for **writing and reviewing** code in `pyrit/output/`.

**Does not own** (see [framework.md](../../doc/code/framework.md)): deciding *what* to render or *when*. Components hand results to output; format classes only turn data into strings and must never fetch data, touch `CentralMemory`, or call `print()` directly (that's isolated to leaf printer classes). Flag such bleed in review.

## Critical Rules

### Output goes through the sink — never call `print()` directly

All rendering methods return `str`. The inherited `write_async` calls `render_async` then `_write_async(content)`. No bare `print()` calls anywhere in the output module except inside `StdoutSink`.

When reviewing: reject any `print()` call outside `StdoutSink`.

### Data fetching belongs in leaf classes only

Format classes (`PrettyAttackResultPrinter`, `MarkdownAttackResultPrinter`) must not import or reference `CentralMemory`. Only `*MemoryPrinter` leaf classes and the builders and sources that gather a report's input, such as `build_finding_selection_async` (`finding_report/selection.py`) and `MemoryConversationSource`, read memory; publishers never do.

When reviewing: reject any `CentralMemory` import in a non-leaf file (`pretty.py`, `markdown.py`, `json.py`).

### Sinks must use async I/O

Sink implementations must not block the event loop. Use `asyncio.to_thread()` or native async libraries for I/O operations. `FileSink` uses a `threading.Lock` inside its worker thread to prevent concurrent write races, including when one sink is reused across event loops.

When reviewing: reject synchronous `open()`, `write()`, or network calls inside a sink's `write_async`.

## Three-Layer Hierarchy

Every printer domain follows this structure. Do not mix responsibilities across layers. Finding report builders and [publishers](#publishers) aren't printers and sit outside it.

| Layer | File | Responsibility | May import CentralMemory? |
|-------|------|---------------|---------------------------|
| **Base** | `base.py` | Abstract data-fetching methods + abstract `render_async` | No |
| **Format** | `pretty.py`, `markdown.py`, `json.py` | Implements `render_async`, returns `str` | No |
| **Leaf** | Same file as format (e.g., `PrettyAttackResultMemoryPrinter`) | Implements data methods via CentralMemory; forwarding `render_async` | Yes |

### File names = output format

- `pretty.py` — ANSI-colored human-readable
- `markdown.py` — Markdown
- `json.py` — structured JSON

### Memory leaf classes must work with zero args

```python
printer = PrettyAttackResultMemoryPrinter()  # defaults: StdoutSink, matching sub-printers
await printer.write_async(result)
```

Pass `sink=` to redirect output. Pass sub-printers only to override defaults.

### Convenience functions live in `helpers.py`

Every new domain printer **must** have a corresponding convenience function added to `helpers.py`. This is the primary entry point most callers use.

```python
from pyrit.output.helpers import output_attack_async

await output_attack_async(result, format="pretty")
```

`helpers.py` resolves `format` → printer class, `sink` → Sink, and calls `write_async`.

When reviewing: if a new domain printer is added without a helper function, request one.

## Publishers

Finding publishers (`pyrit/output/finding_publisher/`) write findings to another system and return what they created. They aren't printers: they have no sink and no `helpers.py` function, and they never touch `CentralMemory`. Callers pass a `FindingSelection` from `build_finding_selection_async`, and pass `publish_async` a `link_for` when evidence should link back. The planner lays the selection out with `build_finding_report`, so each item's evidence matches the exports.

- Subclass `FindingPublisher` and implement all four abstract members: `info` (the destination input's label and hint), `_open_destination_async`, `_create_item_async`, and `_build_identifier`, which records every setting that shapes the items and never a label or credential. The base class owns planning, value checks, the plan digest, the create loop, outcome accounting and the run summary; don't rebuild them in a subclass.
- Use async I/O, and keep every request within a timeout and the caller's `deadline`.
- Once the base calls `_create_item_async`, every outcome goes in the result and only cancellation escapes. Raise `FindingPublishCreateError` with `outcome_unknown=False` only when nothing was sent or the response proves nothing was created, and never retry a create that might have succeeded.
- Never log tokens, names, emails, titles, field values or the service's message text. An unexpected (unclassified) error keeps its traceback (`exc_info=True`), its only diagnostic, but PyRIT's own credentials never reach a log or an error.

When reviewing: reject a subclass that overrides `preview_async`, `publish_async` or the create loop.
