# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Lightweight CLI helpers shared between the backend launcher (``pyrit_backend``)
and the thin REST CLI (``pyrit_scan`` / ``pyrit_shell``).

This module intentionally has no heavy pyrit imports so it can be loaded by
either entry point without dragging in unrelated subsystems.
"""

from __future__ import annotations

import argparse
import io
import logging
import sys
from typing import Any

CONFIG_FILE_HELP = (
    "Path to a YAML configuration file. Allows specifying database, initializers (with args), "
    "initialization scripts, and env files. CLI arguments override config file values. "
    "If not specified, ~/.pyrit/.pyrit_conf is loaded if it exists."
)


def replace_unencodable_stdout() -> None:
    """
    Print a placeholder for characters stdout can't encode instead of raising ``UnicodeEncodeError``.

    On Windows before Python 3.15, stdout redirected to a file or pipe uses the ANSI code page (such as
    cp1252), which has no emoji, box-drawing or most non-Latin characters. ``StdoutSink`` already falls
    back this way; this covers plain ``print`` calls too. An error handler chosen through
    ``PYTHONIOENCODING`` that can't raise for these characters is kept.
    """
    stdout = sys.stdout
    if isinstance(stdout, io.TextIOWrapper) and stdout.errors in ("strict", "surrogateescape"):
        stdout.reconfigure(errors="replace")


def validate_log_level(*, log_level: str) -> int:
    """
    Validate a log level string and convert it to a ``logging`` constant.

    Args:
        log_level: Log level string (case-insensitive).

    Returns:
        Validated log level as a ``logging`` module constant (e.g. ``logging.WARNING``).

    Raises:
        ValueError: If ``log_level`` is not one of DEBUG/INFO/WARNING/ERROR/CRITICAL.
    """
    valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
    level_upper = log_level.upper()
    if level_upper not in valid_levels:
        raise ValueError(f"Invalid log level: {log_level}. Must be one of: {', '.join(valid_levels)}")
    return logging.getLevelNamesMapping()[level_upper]


def validate_log_level_argparse(value: Any) -> int:
    """
    Argparse-compatible wrapper around ``validate_log_level``.

    Adapts the keyword-only validator to argparse's positional ``type=`` calling
    convention and converts ``ValueError`` to ``argparse.ArgumentTypeError``.

    Args:
        value: Log level string supplied by argparse.

    Returns:
        Validated log level as a ``logging`` module constant.

    Raises:
        argparse.ArgumentTypeError: If ``value`` is not a valid log level.
    """
    try:
        return validate_log_level(log_level=value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
