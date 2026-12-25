# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Scanner and shell read the dataset flags the same way."""

import pytest

from pyrit.cli._cli_args import build_seed_group_query_fields, parse_list_targets_arguments, parse_run_arguments
from pyrit.cli.pyrit_scan import _build_run_request, parse_args
from pyrit.models import Parameter, SeedGroupQuery


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        ("", None),
        ("--datasets a b", SeedGroupQuery(dataset_names=["a", "b"])),
        ("--datasets garak:web", SeedGroupQuery(dataset_names=["garak:web"])),
        ("--max-objectives 7", SeedGroupQuery(max_seed_groups=7)),
        ("--max-objectives all", SeedGroupQuery(max_seed_groups="all")),
        ("--max-objectives default", SeedGroupQuery(max_seed_groups=None)),
        ("--dataset-filters data_types=text,image_path", SeedGroupQuery(data_types=["text", "image_path"])),
        (
            "--datasets a --max-objectives 3 --dataset-filters harm_categories=cyber",
            SeedGroupQuery(dataset_names=["a"], max_seed_groups=3, harm_categories=["cyber"]),
        ),
    ],
)
def test_scanner_and_shell_build_the_same_query(flags: str, expected: SeedGroupQuery | None) -> None:
    parsed = parse_args(["run", "test", "--target", "target", *flags.split()])
    request = _build_run_request(parsed_args=parsed, scenario_name="test")
    shell = build_seed_group_query_fields(parse_run_arguments(args_string=f"test {flags}"))
    assert request.seed_groups == shell.get("seed_groups") == expected
    assert ("seed_groups" in request.model_fields_set) == bool(flags)


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        ("--dataset-names harmbench", "--dataset-names was replaced by --datasets NAME"),
        ("--max-dataset-size 4", "--max-dataset-size was replaced by --max-objectives N"),
        ("--max-total 4", "--max-total was renamed to --max-objectives."),
        ("--max-per-dataset 2", "--max-per-dataset was removed. Use --max-objectives N"),
        ("--max-per-dataset", "--max-per-dataset was removed. Use --max-objectives N"),
        ("--max-dataset-size=5", "--max-dataset-size was replaced by --max-objectives N"),
        ("--datasets harmbench:5", "Use '--datasets harmbench', and '--max-objectives N' for the whole run"),
        ("--datasets harmbench:all", "Use '--datasets harmbench', and '--max-objectives N' for the whole run"),
        ("--max-objectives 0", "positive"),
        ("--max-objectives -1", "positive"),
        ("--dataset-filters authors=me", "Unknown dataset filter 'authors'"),
    ],
)
def test_scanner_and_shell_refuse_bad_and_removed_dataset_flags(
    *, flags: str, message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        parse_args(["run", "test", "--target", "target", *flags.split()])
    assert message in " ".join(capsys.readouterr().err.split())
    with pytest.raises(ValueError, match=message.replace("(", r"\(")):
        parse_run_arguments(args_string=f"test {flags}")


def test_shell_does_not_suggest_a_removed_flag() -> None:
    with pytest.raises(ValueError, match="Valid arguments") as error:
        parse_run_arguments(args_string="test --bogus 1")
    assert "--max-objectives" in str(error.value)
    assert "--max-per-dataset" not in str(error.value)


def test_scanner_and_shell_refuse_a_removed_flag_a_scenario_declares(capsys: pytest.CaptureFixture[str]) -> None:
    declared = [Parameter(name="max_dataset_size", description="Its own.", param_type=int)]
    with pytest.raises(SystemExit):
        parse_args(["run", "test", "--target", "target", "--max-dataset-size", "3"])
    assert "--max-dataset-size was replaced" in capsys.readouterr().err
    with pytest.raises(ValueError, match="--max-dataset-size was replaced"):
        parse_run_arguments(args_string="test --max-dataset-size 3", declared_params=declared)


def test_shell_list_targets_gives_no_run_advice_for_a_removed_flag() -> None:
    with pytest.raises(ValueError, match="Unknown argument: --max-per-dataset"):
        parse_list_targets_arguments(args_string="--max-per-dataset 3")


def test_scanner_and_shell_refuse_a_dataset_named_twice() -> None:
    parsed = parse_args(["run", "test", "--target", "target", "--datasets", "name", "name"])
    with pytest.raises(ValueError, match="name"):
        _build_run_request(parsed_args=parsed, scenario_name="test")
    with pytest.raises(ValueError, match="name"):
        build_seed_group_query_fields(parse_run_arguments(args_string="test --datasets name name"))


def test_scanner_and_shell_refuse_the_removed_dataset_fetch_flag() -> None:
    parsed = parse_args(["run", "test", "--target", "target", "--dataset-fetch", "always"])
    # The scanner refuses unknown arguments once it knows the scenario's own flags.
    assert parsed._unknown_args == ["--dataset-fetch", "always"]
    with pytest.raises(ValueError, match="--dataset-fetch"):
        parse_run_arguments(args_string="test --dataset-fetch always")
