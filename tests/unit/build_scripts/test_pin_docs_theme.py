# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
"""Tests for build_scripts/pin_docs_theme.py."""

from pathlib import Path

import pytest

from build_scripts import pin_docs_theme

PINNED_TEMPLATE = "https://github.com/myst-templates/book-theme/archive/23f2df5493e23dfb1d9433c8aa64c87beb4232a3.zip"


def test_pin_docs_theme_replaces_only_site_template(tmp_path: Path) -> None:
    config = tmp_path / "myst.yml"
    config.write_text(
        "project:\n  exports:\n    - format: pdf\n      template: plain_latex_book\nsite:\n  template: book-theme\n",
        encoding="utf-8",
    )

    pin_docs_theme.pin_docs_theme(config_path=config, template=PINNED_TEMPLATE)

    assert config.read_text(encoding="utf-8") == (
        "project:\n"
        "  exports:\n"
        "    - format: pdf\n"
        "      template: plain_latex_book\n"
        "site:\n"
        f"  template: {PINNED_TEMPLATE}\n"
    )


@pytest.mark.parametrize(
    "template",
    [
        "book-theme",
        "https://github.com/myst-templates/book-theme/archive/main.zip",
        "https://github.com/myst-templates/book-theme/archive/23f2df5.zip",
    ],
)
def test_pin_docs_theme_rejects_mutable_or_abbreviated_template(*, tmp_path: Path, template: str) -> None:
    config = tmp_path / "myst.yml"
    config.write_text("site:\n  template: book-theme\n", encoding="utf-8")

    with pytest.raises(ValueError, match="pinned to a full commit SHA"):
        pin_docs_theme.pin_docs_theme(config_path=config, template=template)


def test_pin_docs_theme_requires_one_unpinned_site_template(tmp_path: Path) -> None:
    config = tmp_path / "myst.yml"
    config.write_text(f"site:\n  template: {PINNED_TEMPLATE}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="expected exactly one unpinned"):
        pin_docs_theme.pin_docs_theme(config_path=config, template=PINNED_TEMPLATE)


def test_main_pins_the_template_of_a_version_in_the_versions_file(tmp_path: Path) -> None:
    config = tmp_path / "myst.yml"
    config.write_text("site:\n  template: book-theme\n", encoding="utf-8")
    versions = tmp_path / "docs-versions.yml"
    versions.write_text(
        f"versions:\n  - slug: latest\n    template: {PINNED_TEMPLATE}\n  - slug: old\n    template: book-theme\n",
        encoding="utf-8",
    )

    assert pin_docs_theme.main(["--config", str(config), "--versions", str(versions), "--slug", "latest"]) == 0

    assert config.read_text(encoding="utf-8") == f"site:\n  template: {PINNED_TEMPLATE}\n"


def test_main_fails_for_a_version_missing_from_the_versions_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / "myst.yml"
    config.write_text("site:\n  template: book-theme\n", encoding="utf-8")
    versions = tmp_path / "docs-versions.yml"
    versions.write_text(f"versions:\n  - slug: latest\n    template: {PINNED_TEMPLATE}\n", encoding="utf-8")

    assert pin_docs_theme.main(["--config", str(config), "--versions", str(versions), "--slug", "missing"]) == 1

    assert "expected exactly one version with slug 'missing', found 0" in capsys.readouterr().err
    assert config.read_text(encoding="utf-8") == "site:\n  template: book-theme\n"


def test_latest_template_in_the_repository_versions_file_is_pinnable() -> None:
    template = pin_docs_theme.template_for(versions_path=pin_docs_theme._VERSIONS, slug="latest")

    assert pin_docs_theme._IMMUTABLE_BOOK_THEME_URL.fullmatch(template)
