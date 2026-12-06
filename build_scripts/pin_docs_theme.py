# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
"""Pin the MyST site theme in a checked-out documentation configuration."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

_VERSIONS = Path(__file__).resolve().parent.parent / ".github" / "docs-versions.yml"
_IMMUTABLE_BOOK_THEME_URL = re.compile(r"https://github\.com/myst-templates/book-theme/archive/[0-9a-f]{40}\.zip")
_BOOK_THEME_LINE = re.compile(r"^(?P<indent>[ \t]*)template:[ \t]*book-theme[ \t]*$", re.MULTILINE)


def pin_docs_theme(*, config_path: Path, template: str) -> None:
    if not _IMMUTABLE_BOOK_THEME_URL.fullmatch(template):
        raise ValueError("template must be a myst-templates/book-theme archive URL pinned to a full commit SHA")
    content = config_path.read_text(encoding="utf-8")
    updated, replacements = _BOOK_THEME_LINE.subn(rf"\g<indent>template: {template}", content)
    if replacements != 1:
        raise ValueError(f"{config_path}: expected exactly one unpinned 'template: book-theme', found {replacements}")
    config_path.write_text(updated, encoding="utf-8")


def template_for(*, versions_path: Path, slug: str) -> str:
    """Return the theme template that the versions file pins for a documentation version."""
    # --template runs before dependencies are installed, so only this path may need PyYAML.
    import yaml

    versions = yaml.safe_load(versions_path.read_text(encoding="utf-8"))["versions"]
    templates = [version["template"] for version in versions if version["slug"] == slug]
    if len(templates) != 1:
        raise ValueError(f"{versions_path}: expected exactly one version with slug '{slug}', found {len(templates)}")
    return templates[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Path to the checked-out doc/myst.yml file.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--template", help="Immutable book-theme archive URL.")
    source.add_argument("--slug", help="Version in --versions whose template to pin, e.g. latest.")
    parser.add_argument("--versions", type=Path, default=_VERSIONS, help="Versions file that --slug is looked up in.")
    args = parser.parse_args(argv)

    try:
        template = args.template or template_for(versions_path=args.versions, slug=args.slug)
        pin_docs_theme(config_path=args.config, template=template)
    except (FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
