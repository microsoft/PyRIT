# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from collections.abc import Awaitable, Callable, Generator, Sequence
from typing import Any, TypeVar

from pyrit.common.task_utils import gather_with_cleanup_async
from pyrit.prompt_target.common.prompt_target import PromptTarget

_BatchResult = TypeVar("_BatchResult")


def _get_chunks(*args: Sequence[Any], batch_size: int) -> Generator[list[Sequence[Any]], None, None]:
    """
    Split provided lists into chunks of specified batch size.

    Args:
        *args: Arguments to chunk; each argument should be a list
        batch_size (int): Batch size

    Yields:
        list: Lists of chunked items.

    Raises:
        ValueError: When no arguments are provided or when arguments have different lengths.
    """
    if len(args) == 0:
        raise ValueError("No arguments provided to chunk.")
    for arg in args[1:]:
        if len(arg) != len(args[0]):
            raise ValueError("All arguments must have the same length.")
    for i in range(0, len(args[0]), batch_size):
        yield [arg[i : i + batch_size] for arg in args]


def _validate_batch_size(batch_size: int) -> None:
    """
    Validate that the batch size is a positive integer.

    ``range`` treats a negative step as an empty range, so a negative batch size would
    otherwise run no tasks and return no results without any error.

    Args:
        batch_size (int): Batch size

    Raises:
        ValueError: When the batch size is not an integer of at least 1.
    """
    # bool is an int subclass, so True would otherwise be accepted as a batch size of 1.
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be an integer of at least 1, got {batch_size!r}.")


def _validate_rate_limit_parameters(*, prompt_target: PromptTarget | None, batch_size: int) -> None:
    """
    Validate the constraints between Rate Limit (Requests Per Minute) and batch size.

    Args:
        prompt_target (PromptTarget): Target to validate
        batch_size (int): Batch size

    Raises:
        ValueError: When rate limit RPM is specified for the target and batching is not adjusted to 1.
    """
    exc_message = "Batch size must be configured to 1 for the target requests per minute value to be respected."
    if prompt_target and prompt_target._max_requests_per_minute and batch_size != 1:
        raise ValueError(exc_message)


async def batch_task_async(
    *,
    prompt_target: PromptTarget | None = None,
    batch_size: int,
    items_to_batch: Sequence[Sequence[Any]],
    task_func: Callable[..., Awaitable[_BatchResult]],
    task_arguments: list[str],
    **task_kwargs: Any,
) -> list[_BatchResult]:
    """
    Perform provided task in batches and validate parameters using helpers.

    A failed or cancelled task stops later batches and cancels and drains unfinished
    tasks in its batch before propagating. Completed results and side effects remain.

    Args:
        prompt_target(PromptTarget): Target to validate
        batch_size (int): Batch size
        items_to_batch (list[list[Any]]): Lists of items to batch
        task_func (Callable): Task to perform in batches
        task_arguments (list[str]): Name of arguments to assign lists of items to
        **task_kwargs: Any other keyword arguments that task needs

    Returns:
        list[_BatchResult]: One ``task_func`` result per batched item, in input order.

    Raises:
        ValueError: When the batch size is not an integer of at least 1.
        ValueError: When no items to batch are provided.
        ValueError: When number of lists of items to batch does not match number of task arguments.
    """
    responses: list[_BatchResult] = []

    _validate_batch_size(batch_size)
    _validate_rate_limit_parameters(prompt_target=prompt_target, batch_size=batch_size)

    if len(items_to_batch) == 0 or len(items_to_batch[0]) == 0:
        raise ValueError("No items to batch.")

    if len(items_to_batch) != len(task_arguments):
        raise ValueError("Number of lists of items to batch must match number of task arguments.")

    for task_args in _get_chunks(*items_to_batch, batch_size=batch_size):
        tasks = []
        for batch_index in range(len(task_args[0])):
            for arg_index, task_argument in enumerate(task_arguments):
                task_kwargs[task_argument] = task_args[arg_index][batch_index]
            tasks.append(task_func(**task_kwargs))

        batch_results = await gather_with_cleanup_async(tasks)
        responses.extend(batch_results)

    return responses
