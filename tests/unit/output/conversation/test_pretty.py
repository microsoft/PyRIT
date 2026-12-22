# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from unittest.mock import MagicMock

from colorama import Fore

from pyrit.output.conversation.pretty import PrettyConversationPrinter


def _printer() -> PrettyConversationPrinter:
    return PrettyConversationPrinter(source=MagicMock(), enable_colors=True)


def test_render_wrapped_text_applies_color_by_keyword() -> None:
    rendered = _printer()._render_wrapped_text("hello\nworld", color=Fore.BLUE)

    assert Fore.BLUE in rendered
    assert "hello" in rendered
    assert "world" in rendered
