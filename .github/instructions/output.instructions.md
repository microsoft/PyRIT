---
applyTo: "pyrit/output/**"
---

# PyRIT Output Module — Coding & Review Guidelines

For full architecture documentation, usage examples, and extension guides, see [doc/code/output/0_output.py](../../../doc/code/output/0_output.py).

This file covers the rules for **writing and reviewing** code in `pyrit/output/`.

**Does not own** (see [framework.md](../../doc/code/framework.md)): deciding *what* to render or *when*. Components hand results to output; format classes only turn data into strings, or bytes for a binary document, and must never fetch data, touch `CentralMemory`, or call `print()` directly. Memory access is isolated to leaf printer classes and to the sources and builders that gather a report's input. Flag such bleed in review.

## Critical Rules

### Output goes through the sink — never call `print()` directly

Printer rendering methods return `str`. The inherited `write_async` calls `render_async` then `_write_async(content)`. No bare `print()` calls anywhere in the output module except inside `StdoutSink`.

When reviewing: reject any `print()` call outside `StdoutSink`.

### Data fetching belongs in leaf printers and input builders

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

## Finding Report Formats

`FindingReportFormat` (`finding_report/format.py`) is the format layer for finding reports. Its `render_report` owns the layout: section order, labels, "Part of", retired values, "none attached", "Evidence unavailable", and numbered path steps. `MarkdownFindingReportFormat`, `HtmlFindingReportFormat`, and `WordFindingReportFormat` implement only the markup hooks and escape every authored text. `FindingReportEvidence` raises `ValueError` for a link that isn't an absolute `http` or `https` URL with a host, without control characters or surrounding whitespace, so formats don't check links again. Each render works on a fresh copy, so one format instance can serve concurrent calls.

Text documents go through printers and sinks: `MarkdownFindingReportPrinter` and `HtmlFindingReportPrinter` wrap their formats, and `output_finding_report_async` reaches both through `format="markdown"` or `format="html"`. Binary documents, such as Word's `.docx` bytes, are returned to the caller, because a sink takes only `str`. The text formats, `MarkdownFindingReportFormat` and `HtmlFindingReportFormat`, subclass `TextFindingReportFormat`, which also renders one finding without the fields whose `FindingReportField.key` is in `omit` (`render_finding`) and one escaped value (`render_value`), for publishers that split a finding across fields. Word renders whole reports only, so it isn't a `TextFindingReportFormat`.

When reviewing: reject finding report layout, labels, or escaping written outside `FindingReportFormat` and its subclasses, such as in the backend or a publisher. A difference between formats belongs in the markup hooks, not a copy of the layout.

## Publishers

Work-item publishers (`pyrit/output/work_item_publisher/`) create one item per finding in a tracker, such as Azure DevOps, Jira, GitHub Issues, or Linear, and return what they created and every finding's outcome. They aren't printers or sinks: they have no sink and no `helpers.py` function, and they never touch `CentralMemory`. Whole documents go through sinks instead. Callers pass a `FindingSelection` from `build_finding_selection_async`, and pass `publish_async` a `link_for` when evidence should link back. The planner lays the selection out with `build_finding_report`, so each item's evidence matches the exports.

- Subclass `WorkItemPublisher[ContextT]` and implement `info` (the tracker's display name, and the destination input's label and hint, which surfaces show), `item_format`, `_open_destination_async`, `_create_item_async`, and `_build_identifier`. Override `_check_plan` and `_destination_field_errors` only for the destination's own rules. Publishing is flat by default: every finding goes to the top of the destination, and a sub-finding's body names its parent. Turn `nest_sub_findings` on only for a destination that handles nested items. `ContextT` is what `_open_destination_async` hands `_create_item_async`, so never check `isinstance` on it.
- `item_format` is the `TextFindingReportFormat` that the destination's rich text takes, such as `HtmlFindingReportFormat` or `MarkdownFindingReportFormat`. The class declares it; a deployment doesn't choose it.
- Take a `WorkItemFieldMap` and pass it to the base. It sends every field and cascade level key, `severity` included, to a native `WorkItemField` (`CHOICE`, `TEXT`, or `RICH_TEXT`), the `body`, or `unmapped_keys`, which always means "deliberately not published". The `body` is a required `RICH_TEXT` field and takes every key that is neither mapped nor unmapped, with the paths, evidence, "Part of", and retired values, so a new field can't drop. `check_fields` is concrete and checks the map's keys and kinds for every publisher; add only the destination's rules in `_destination_field_errors`, and never override `check_fields` or let a field drop silently.
- The base renders every `RICH_TEXT` value with `item_format.render_value` and the body with `item_format.render_finding`, leaving out mapped and unmapped keys, and passes the finished `WorkItemContent` to `_create_item_async`, and to `_check_plan` for each planned item. Write and check those values as given. A subclass writes no markup and doesn't escape text.
- `FindingReportEvidence` rejects a link that isn't an absolute `http` or `https` URL, so `build_finding_report` raises `ValueError` when `link_for` returns one. `publish_async` plans before it opens the destination, so that error propagates before any I/O and nothing is created. `preview_async` takes no `link_for`.
- `_create_item_async` gets `parent_external_id=None` for the top level of the destination, which may be a repository rather than an existing item. Write `_publish_note`, which names the requester, the run ID, and the finding ID, into every item, as the destination allows, such as a history entry or a comment; never build the note in a subclass.
- `_build_identifier` records every setting that shapes the items, including `field_map.identifier_params`, and never a label or credential.
- The base owns planning, value checks, the plan digest, rendering, the create loop, outcome accounting, and the run summary; never rebuild them in a subclass. Use async I/O, and keep every request within a timeout and the caller's `deadline`.
- Once the base calls `_create_item_async`, every outcome goes in the result and only cancellation escapes, except that running out of time before the first item is created raises `WorkItemPublishDeadlineError`. Raise that error only before sending anything. Raise `WorkItemPublishCreateError` with `outcome_unknown=False` only when nothing was sent or the response proves nothing was created, and never retry a create that might have succeeded.
- Never log tokens, names, emails, titles, field values, or the service's message text. An unexpected (unclassified) error keeps its traceback (`exc_info=True`) in the log, and the result's failure message names only its type, never its text. PyRIT's own credentials never reach a log or an error.

When reviewing: reject a subclass that overrides `preview_async`, `publish_async`, `check_fields`, or the create loop, writes markup or escapes text itself, or copies another publisher's mapping or rendering instead of moving it into shared code.
