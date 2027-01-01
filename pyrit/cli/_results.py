# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
View resolution, ``--limit`` policy, and attack selection for the
``scenario-results`` command.

Rendering is delegated to ``pyrit.output`` (the scenario, attacks, and conversation
printers); this module holds only the CLI-side flag policy (attack selection is
shared via ``pyrit.output._derivation.select_attacks``).
``ScenarioResultView`` lives in ``pyrit.cli._cli_args`` so the argument parsers can
reference it cheaply.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from pyrit.cli._cli_args import ScenarioResultView

if TYPE_CHECKING:
    from pyrit.output import Sink

#: Default cap on how many attacks the transcript-fetching views (``conversations``
#: and ``full``) render when the user gives neither ``--attack-result-ids`` nor
#: ``--limit``. Unlike ``attacks`` (a single embedded read), these make a per-attack
#: message fetch, so an unbounded run could pull many transcripts.
_DEFAULT_HEAVY_VIEW_LIMIT = 5


def resolve_view(*, view: ScenarioResultView | None) -> ScenarioResultView:
    """
    Resolve an optional ``--view`` value to a concrete view.

    Args:
        view (ScenarioResultView | None): The parsed view, or ``None`` when the
            flag was omitted.

    Returns:
        ScenarioResultView: The explicit view, defaulting to ``OVERVIEW``.
    """
    return view if view is not None else ScenarioResultView.OVERVIEW


def apply_view_limit_policy(
    *,
    view: ScenarioResultView,
    limit: int | None,
    attack_result_ids: list[str] | None = None,
) -> int | None:
    """
    Apply the ``--limit`` policy for the chosen *view*.

    Each view treats ``--limit`` differently, so the policy is centralized here
    (rather than in a renderer) so every output format honors the same effective
    limit:

    - ``overview`` has no per-attack list, so a ``--limit`` is a no-op: warn and
      drop it.
    - ``attacks`` is a single embedded read, so it honors ``--limit`` verbatim
      and has no default cap (silent truncation would hide data).
    - ``conversations`` / ``full`` make a per-attack message fetch, so when the
      user scopes neither the attacks (``--attack-result-ids``) nor the count
      (``--limit``), fall back to ``_DEFAULT_HEAVY_VIEW_LIMIT`` and say so, to
      avoid accidentally pulling every transcript in a large run.

    Args:
        view (ScenarioResultView): The resolved view.
        limit (int | None): The requested row cap, if any.
        attack_result_ids (list[str] | None): The attacks the user scoped to, if
            any. Only consulted for the transcript views' default-limit fallback.
            Defaults to None.

    Returns:
        int | None: The effective limit (``None`` means "no cap").
    """
    if view is ScenarioResultView.OVERVIEW:
        if limit is not None:
            # Advisory notices go to stderr so stdout stays a single valid document (e.g. --format json).
            print("Note: --limit has no effect with --view overview; ignoring it.", file=sys.stderr)
        return None
    if view in (ScenarioResultView.CONVERSATIONS, ScenarioResultView.FULL):
        if limit is None and attack_result_ids is None:
            print(
                f"Note: no --attack-result-ids or --limit given; showing at most "
                f"{_DEFAULT_HEAVY_VIEW_LIMIT} conversations. Pass --limit or "
                "--attack-result-ids to see more.",
                file=sys.stderr,
            )
            return _DEFAULT_HEAVY_VIEW_LIMIT
        return limit
    return limit


def warn_if_view_ignored_by_html(*, view: ScenarioResultView | None) -> None:
    """
    Warn when an explicit ``--view`` is discarded because ``--format html`` always
    renders the full report.

    ``html`` is not a rendering of a *view* — it is a fixed complete report — so any
    ``--view`` other than ``full`` is silently ignored. The parser defaults ``--view``
    to ``None``, so an explicit value is distinguishable from an omitted one.

    Args:
        view (ScenarioResultView | None): The raw parsed ``--view``, or ``None`` when omitted.
    """
    if view is not None and view is not ScenarioResultView.FULL:
        print(
            f"Note: --view {view.value} is ignored with --format html; rendering the full report.",
            file=sys.stderr,
        )


#: Formats that ``--output`` can write to a file. Pretty is terminal-oriented
#: (redirect with ``> file`` instead).
_FILE_OUTPUT_FORMATS = frozenset({"json", "markdown", "html"})

_MARKDOWN_SUPPORTED_VIEWS = frozenset({ScenarioResultView.OVERVIEW, ScenarioResultView.ATTACKS})


def validate_format_for_view(*, output_format: str, view: ScenarioResultView) -> None:
    """
    Validate that *output_format* supports the requested *view*.

    Args:
        output_format (str): The resolved ``--format`` value.
        view (ScenarioResultView): The resolved ``--view`` value.

    Raises:
        ValueError: If *output_format* is ``"markdown"`` and *view* is not
            ``overview`` or ``attacks``.
    """
    if output_format == "markdown" and view not in _MARKDOWN_SUPPORTED_VIEWS:
        raise ValueError(
            f"--format markdown is supported only for --view overview and --view attacks, not --view {view.value}."
        )


def resolve_output_sink(*, output_path: str | None, output_format: str) -> Sink | None:
    """
    Resolve ``--output`` to a file sink, or ``None`` for stdout.

    Args:
        output_path (str | None): The ``--output`` path, or None when omitted.
        output_format (str): The resolved ``--format`` value.

    Returns:
        Sink | None: A ``FileSink`` for *output_path*, ``StdoutSink`` for ``"markdown"``
            when *output_path* is None (so CLI output never routes to IPython rich display),
            or None to use the default (stdout).

    Raises:
        ValueError: If ``html`` is requested without ``--output``, a file destination is
            requested for a terminal-oriented format, or its parent directory does not exist.
    """
    if output_format == "html" and output_path is None:
        raise ValueError("--format html writes a report file and requires --output PATH.")
    if output_path is None:
        if output_format == "markdown":
            from pyrit.output import StdoutSink

            return StdoutSink()
        return None
    if output_format not in _FILE_OUTPUT_FORMATS:
        raise ValueError(
            f"--output writes a document file and requires --format json, markdown, or html, not {output_format!r}. "
            "For pretty output, redirect with '> file' instead."
        )
    from pathlib import Path

    from pyrit.output import FileSink

    path = Path(output_path)
    if not path.parent.exists():
        raise ValueError(f"--output directory does not exist: {path.parent}")
    return FileSink(path=path)
