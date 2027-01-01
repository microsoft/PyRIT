# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Set PyRIT's version in every file that stores it.

Usage:
    python -m build_scripts.set_version 1.3.0
    python -m build_scripts.set_version 1.4.0.dev0
"""

import argparse
import re
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent

_VERSION = re.compile(r"(?:0|[1-9]\d*)(?:\.(?:0|[1-9]\d*)){2}(?:\.dev\d+)?", re.ASCII)

# For each file, what precedes PyRIT's own version and how often it occurs. Dependencies can have the same version.
_LOCATIONS = {
    "pyrit/_version.py": (r'^__version__ = "', 1),
    "pyproject.toml": (r'^version = "', 1),
    "uv.lock": (r'^\[\[package\]\]\s+name = "pyrit"\s+version = "', 1),
    "frontend/package.json": (r'"name": "pyrit-frontend",\s+"version": "', 1),
    "frontend/package-lock.json": (r'"name": "pyrit-frontend",\s+"version": "', 2),
}


def set_version(*, version: str, root: Path = REPOSITORY_ROOT) -> None:
    """
    Write a version to every file that stores PyRIT's version, or to none of them.

    Args:
        version (str): The version in Python form, such as ``1.3.0`` or ``1.4.0.dev0``.
        root (Path): The repository root.

    Raises:
        ValueError: If the version is malformed or a file does not store the version as expected.
    """
    if not _VERSION.fullmatch(version):
        raise ValueError(f"Invalid version {version!r}: expected X.Y.Z or X.Y.Z.devN.")

    contents: dict[Path, str] = {}
    for name, (prefix, expected) in _LOCATIONS.items():
        # npm writes 1.4.0.dev0 as 1.4.0-dev.0.
        file_version = version.replace(".dev", "-dev.") if name.startswith("frontend/") else version
        path = root / name
        contents[path], found = re.subn(
            rf'({prefix})[^"]+', rf"\g<1>{file_version}", path.read_text(encoding="utf-8"), flags=re.MULTILINE
        )
        if found != expected:
            raise ValueError(f"{name}: expected PyRIT's version {expected} time(s), found {found}.")

    for path, content in contents.items():
        path.write_text(content, encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    """
    Run the command-line entry point.

    Args:
        argv (list[str] | None): Command-line arguments. Defaults to ``sys.argv``.

    Returns:
        int: 0 on success, 1 if no file was changed because of an error.
    """
    parser = argparse.ArgumentParser(description="Set PyRIT's version in every file that stores it.")
    parser.add_argument("version", help="X.Y.Z for a release, or X.Y.Z.dev0 for main")
    args = parser.parse_args(argv)
    try:
        set_version(version=args.version)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"Set the version to {args.version} in {', '.join(_LOCATIONS)}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
