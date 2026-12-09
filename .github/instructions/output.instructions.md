---
applyTo: "pyrit/output/**"
---

# PyRIT Output Module — Coding & Review Guidelines

For full architecture documentation, usage examples, and extension guides, see [doc/code/output/0_output.py](../../../doc/code/output/0_output.py).

This file covers the rules for **writing and reviewing** code in `pyrit/output/`.

**Does not own** (see [framework.md](../../doc/code/framework.md)): deciding *what* to render or *when*. Components hand results to output; format classes only turn data into strings, or bytes for a binary document, and must never fetch data, touch `CentralMemory`, or call `print()` directly. Memory access is isolated to leaf printer classes and to the sources and builders that gather a report's input. Flag such bleed in review.

## Critical Rules

### Output goes through the sink — never call `print()` directly

All rendering methods return `str`. The inherited `write_async` calls `render_async` then `_write_async(content)`. No bare `print()` calls anywhere in the output module except inside `StdoutSink`.

When reviewing: reject any `print()` call outside `StdoutSink`.

### Data fetching belongs in leaf printers and input builders

Format classes (`PrettyAttackResultPrinter`, `MarkdownAttackResultPrinter`) must not import or reference `CentralMemory`. Only `*MemoryPrinter` leaf classes and the builders and sources that gather a report's input, such as `build_finding_selection_async` (`finding_report/selection.py`) and `MemoryConversationSource`, read memory.

When reviewing: reject any `CentralMemory` import in a non-leaf file (`pretty.py`, `markdown.py`, `json.py`).

### Sinks must use async I/O

Sink implementations must not block the event loop. Use `asyncio.to_thread()` or native async libraries for I/O operations. `FileSink` uses a `threading.Lock` inside its worker thread to prevent concurrent write races, including when one sink is reused across event loops.

When reviewing: reject synchronous `open()`, `write()`, or network calls inside a sink's `write_async`.

## Three-Layer Hierarchy

Every printer domain follows this structure. Do not mix responsibilities across layers. Finding report builders aren't printers and sit outside it.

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

## Finding Report Formats

`FindingReportFormat` (`finding_report/format.py`) is the format layer for finding reports. Its concrete methods own the layout: section order, labels, "Part of", retired values, "none attached", "Evidence unavailable", and step numbering, which is a layout option. `MarkdownFindingReportFormat`, `HtmlFindingReportFormat`, and `WordFindingReportFormat` implement only the markup hooks and escape every authored text. Links come from `build_finding_report`, which keeps only absolute `http` and `https` links, so formats don't check them again. Each render works on a fresh copy, so one format instance can serve concurrent calls.

Text documents go through printers and sinks: `MarkdownFindingReportPrinter` wraps the Markdown format. Binary documents, such as Word's `.docx` bytes, are returned to the caller, because a sink takes only `str`. The text formats also render one finding without chosen field keys, one section, or one value (`render_finding`, `render_part`, `render_value`) for destinations that split a finding across fields.

When reviewing: reject finding report layout, labels, or escaping written outside `FindingReportFormat` and its subclasses, such as in the backend or a publisher. A difference between destinations belongs in a layout option, not a copy of the layout.
