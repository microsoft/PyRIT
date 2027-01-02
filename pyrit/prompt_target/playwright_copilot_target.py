# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import logging
import re
import time
from contextlib import suppress
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from pyrit.memory import data_serializer_factory
from pyrit.models import ComponentIdentifier, Message, MessagePiece, PromptDataType, construct_response_from_request
from pyrit.prompt_target.common.prompt_target import PromptTarget
from pyrit.prompt_target.common.target_capabilities import TargetCapabilities
from pyrit.prompt_target.common.target_configuration import TargetConfiguration

logger = logging.getLogger(__name__)

# Avoid errors for users who don't have playwright installed
if TYPE_CHECKING:
    from playwright.async_api import Page  # type: ignore[ty:import-not-found]
else:
    Page = None


class CopilotType(Enum):
    """Enumeration of Copilot interface types."""

    CONSUMER = "consumer"
    M365 = "m365"


@dataclass
class CopilotSelectors:
    """Selectors for different elements in the Copilot interface."""

    input_selector: str
    send_button_selector: str
    ai_messages_selector: str
    ai_messages_group_selector: str
    text_content_selector: str
    plus_button_dropdown_selector: str
    file_picker_selector: str
    chat_mode_selector: str | None = None
    stop_button_selector: str | None = None


class PlaywrightCopilotTarget(PromptTarget):
    """
    PlaywrightCopilotTarget uses Playwright to interact with Microsoft Copilot web UI.

    This target handles both text and image inputs, automatically navigating the Copilot
    interface including the dropdown menu for image uploads.

    Both Consumer and M365 Copilot responses can contain text and images. When multimodal
    content is detected, the target will return multiple response pieces with appropriate
    data types.

    The unified Copilot page can open in Cowork, its agent mode. The target switches a new
    conversation to Chat, and Copilot remembers that choice for the signed-in account.

    Parameters:
        page (Page): The Playwright page object to use for interaction.
        copilot_type (CopilotType): The type of Copilot interface (Consumer or M365).
    """

    # Constants for timeouts and retry logic
    MAX_WAIT_TIME_SECONDS: int = 300
    RESPONSE_COMPLETE_WAIT_MS: int = 3000
    POLL_INTERVAL_MS: int = 2000
    RETRY_ATTEMPTS: int = 5
    RETRY_DELAY_MS: int = 500
    ATTACHMENT_READY_TIMEOUT_MS: int = 60_000

    # Wait time constants for image loading
    MIN_IMAGE_WAIT_SECONDS: int = 3
    MAX_IMAGE_WAIT_SECONDS: int = 15
    IMAGE_STABILITY_ITERATIONS: int = 3

    # Supported data types
    SUPPORTED_DATA_TYPES = {"text", "image_path"}
    _DEFAULT_CONFIGURATION: TargetConfiguration = TargetConfiguration(
        capabilities=TargetCapabilities(
            supports_multi_turn=True,
            supports_multi_message_pieces=True,
            input_modalities=frozenset(
                {
                    frozenset(["text"]),
                    frozenset(["text", "image_path"]),
                }
            ),
            output_modalities=frozenset(
                {
                    frozenset(["text"]),
                    frozenset(["image_path"]),
                    frozenset(["text", "image_path"]),
                }
            ),
        )
    )

    # Placeholder text constants
    PLACEHOLDER_GENERATING_RESPONSE: str = "generating response"
    PLACEHOLDER_GENERATING: str = "generating"
    PLACEHOLDER_THINKING: str = "thinking"

    # DOM selector constants
    SELECTOR_IFRAME: str = "iframe"
    SELECTOR_IMAGE: str = "img"
    ARIA_LABEL_THUMBNAIL: str = 'button[aria-label*="Thumbnail"] img'

    # HTML attribute constants
    ATTR_SRC: str = "src"
    ATTR_ID: str = "id"

    # Image data URL prefix
    IMAGE_DATA_URL_PREFIX: str = "data:image/"

    # URL identifiers
    M365_URL_IDENTIFIER: str = "m365"
    UNIFIED_COPILOT_HOST: str = "copilot.cloud.microsoft"
    UNIFIED_M365_HOST: str = "m365.cloud.microsoft"

    # Login requirement message
    LOGIN_REQUIRED_HEADER: str = "Sign in for the full experience"

    def __init__(
        self,
        *,
        page: "Page",
        copilot_type: CopilotType = CopilotType.CONSUMER,
        custom_configuration: TargetConfiguration | None = None,
    ) -> None:
        """
        Initialize the Playwright Copilot target.

        Args:
            page (Page): The Playwright page object for browser interaction.
            copilot_type (CopilotType): The type of Copilot to interact with.
                Defaults to CopilotType.CONSUMER.
            custom_configuration (TargetConfiguration, Optional): Override the default configuration for
                this target instance. Defaults to None.

        Raises:
            RuntimeError: If the Playwright page is not initialized.
            ValueError: If the page URL doesn't match the specified copilot_type.
        """
        super().__init__(custom_configuration=custom_configuration)
        self._page = page
        self._type = copilot_type

        if not page:
            raise RuntimeError(
                "Playwright page is not initialized. "
                "Please pass a Page object when initializing PlaywrightCopilotTarget."
            )

        if not self._is_unified_copilot_url(page.url):
            if self.M365_URL_IDENTIFIER in page.url and copilot_type != CopilotType.M365:
                raise ValueError("The provided page URL indicates M365 Copilot, but the type is set to consumer.")
            if self.M365_URL_IDENTIFIER not in page.url and copilot_type == CopilotType.M365:
                raise ValueError("The provided page URL does not indicate M365 Copilot, but the type is set to m365.")

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the identifier with Copilot-specific parameters.

        Returns:
            ComponentIdentifier: The identifier for this target instance.
        """
        return self._create_identifier(
            params={
                "copilot_type": self._type.value,
            },
        )

    def _get_selectors(self) -> CopilotSelectors:
        """
        Get the appropriate selectors for the current Copilot type.

        Returns:
            CopilotSelectors: The selectors for the Copilot interface.
        """
        if self._is_unified_copilot_url(self._page.url):
            return self._get_unified_selectors()
        if self._type == CopilotType.CONSUMER:
            return self._get_legacy_consumer_selectors()
        return self._get_m365_selectors()

    def _get_unified_selectors(self) -> CopilotSelectors:
        """
        Get selectors for the unified Consumer and M365 Copilot interface.

        Returns:
            CopilotSelectors: The selectors for the unified Copilot interface.
        """
        reply_selector = '[role="article"][aria-labelledby^="copilot-response-"]'
        return CopilotSelectors(
            input_selector='span[role="textbox"][contenteditable="true"][aria-label="Message Copilot"]',
            send_button_selector='button[aria-label="Send"]',
            ai_messages_selector=(
                'div[data-testid="copilot-message-div"], div[role="article"][aria-labelledby^="copilot-message-"], '
                f"{reply_selector}"
            ),
            ai_messages_group_selector=(
                'div[data-testid="copilot-message-reply-div"], '
                'div[role="article"][aria-labelledby^="copilot-message-"] > div[id^="copilot-message-"], '
                f"{reply_selector}"
            ),
            # Take each outermost block of a reply once, without its "Copilot said" heading and reasoning steps.
            text_content_selector=(
                f"p:not(:scope{reply_selector} *), "
                f":scope{reply_selector} :is(h1, h2, h3, h4, h5, h6, p, ul, ol, table, blockquote, pre)"
                ':not([id$="-said"], details *, :is(ul, ol, table, blockquote, pre) *)'
            ),
            plus_button_dropdown_selector=(
                'button[data-testid="PlusMenuButton"], '
                'button[aria-label="Add and manage sources"], '
                'button[aria-label="Add attachments"], '
                'button[aria-label="Add content"]'
            ),
            file_picker_selector='span.fui-MenuItem__content:has-text("Upload images and files")',
            chat_mode_selector='button[role="radio"][data-mode="chat"]',
            stop_button_selector='button[aria-label="Stop generating"]',
        )

    def _get_legacy_consumer_selectors(self) -> CopilotSelectors:
        """
        Get selectors for the legacy Consumer Copilot interface.

        Returns:
            CopilotSelectors: The selectors for the legacy Consumer Copilot interface.
        """
        return CopilotSelectors(
            input_selector="#userInput",
            send_button_selector='button[data-testid="submit-button"]',
            ai_messages_selector='div[data-content="ai-message"]',
            ai_messages_group_selector=r'[data-content="ai-message"] > div > div.group\/ai-message-item',
            text_content_selector="p > span",
            plus_button_dropdown_selector='button[aria-label="Open"]',
            file_picker_selector='button[aria-label="Add images or files"]',
        )

    def _get_m365_selectors(self) -> CopilotSelectors:
        """
        Get selectors for legacy and unified M365 Copilot interfaces.

        Returns:
            CopilotSelectors: The selectors for M365 Copilot interfaces.
        """
        unified_selectors = self._get_unified_selectors()
        return CopilotSelectors(
            input_selector=unified_selectors.input_selector,
            send_button_selector=f'{unified_selectors.send_button_selector}, button[type="submit"]',
            ai_messages_selector=unified_selectors.ai_messages_selector,
            ai_messages_group_selector=(
                f"{unified_selectors.ai_messages_group_selector}, "
                'div[data-testid="copilot-message-div"] > div > div > div > div > div > div > div > div > div > div'
            ),
            text_content_selector=unified_selectors.text_content_selector,
            plus_button_dropdown_selector=unified_selectors.plus_button_dropdown_selector,
            file_picker_selector=unified_selectors.file_picker_selector,
            chat_mode_selector=unified_selectors.chat_mode_selector,
            stop_button_selector=unified_selectors.stop_button_selector,
        )

    def _is_unified_copilot_url(self, url: str) -> bool:
        """Return whether the URL uses the unified Copilot host."""
        return (urlparse(url).hostname or "").lower() == self.UNIFIED_COPILOT_HOST

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        """
        Send a message to Microsoft Copilot and return the response.

        Args:
            normalized_conversation (list[Message]): The full conversation
                (history + current message) after running the normalization
                pipeline. The current message is the last element.

        Returns:
            list[Message]: A list containing the response from Copilot.

        Raises:
            RuntimeError: If an error occurs during interaction.
        """
        message = normalized_conversation[-1]

        try:
            response_content = await self._interact_with_copilot_async(message)
        except Exception as e:
            raise RuntimeError(f"An error occurred during interaction: {str(e)}") from e

        # For response construction, we'll use the first piece as reference
        request_piece = message.message_pieces[0]

        if isinstance(response_content, str):
            # Single text response (backward compatibility)
            response_entry = construct_response_from_request(
                request=request_piece, response_text_pieces=[response_content]
            )
        else:
            # Multimodal response with text and/or images
            response_message_pieces = []
            for piece_data, piece_type in response_content:
                response_piece = MessagePiece(
                    role="assistant",
                    original_value=piece_data,
                    conversation_id=request_piece.conversation_id,
                    original_value_data_type=piece_type,
                    converted_value_data_type=piece_type,
                    prompt_metadata=request_piece.prompt_metadata,
                    response_error="none",
                )
                response_message_pieces.append(response_piece)

            response_entry = Message(message_pieces=response_message_pieces)

        return [response_entry]

    async def _interact_with_copilot_async(self, message: Message) -> str | list[tuple[str, PromptDataType]]:
        """
        Interact with Microsoft Copilot interface to send multimodal prompts.

        Args:
            message: The message containing text and/or image pieces to send.

        Returns:
            str | list[tuple[str, PromptDataType]]: The response content from Copilot,
                either as a single text string or a list of (data, data_type) tuples.
        """
        selectors = self._get_selectors()
        await self._select_chat_mode_async(selectors)
        if any(piece.converted_value_data_type == "text" for piece in message.message_pieces):
            await self._clear_text_input_async(input_selector=selectors.input_selector)

        # Handle multimodal input - process all pieces in the request
        for piece in message.message_pieces:
            if piece.converted_value_data_type == "text":
                await self._send_text_async(text=piece.converted_value, input_selector=selectors.input_selector)
            elif piece.converted_value_data_type == "image_path":
                await self._upload_image_async(piece.converted_value)

        return await self._wait_for_response_async(selectors)

    async def _select_chat_mode_async(self, selectors: CopilotSelectors) -> None:
        """
        Switch the page to Chat if it opened in another mode.

        The mode toggle is only shown before the first message of a conversation.

        Args:
            selectors (CopilotSelectors): The selectors for the Copilot interface.
        """
        if selectors.chat_mode_selector is None:
            return

        # The toggle is part of the input area, so once either is shown the page has loaded
        await self._page.locator(f"{selectors.input_selector}, {selectors.chat_mode_selector}").first.wait_for()
        chat_mode_button = self._page.locator(selectors.chat_mode_selector)
        if await chat_mode_button.count() > 0:
            # Click it even if it looks selected, since the page can still change mode while it loads
            await chat_mode_button.click()

    async def _wait_for_response_async(self, selectors: CopilotSelectors) -> str | list[tuple[str, PromptDataType]]:
        """
        Wait for Copilot's response and extract the text and/or images.

        Args:
            selectors (CopilotSelectors): The selectors for the Copilot interface.

        Returns:
            str | list[tuple[str, PromptDataType]]: The response content from Copilot,
                either as a single text string or a list of (data, data_type) tuples.

        Raises:
            TimeoutError: If waiting for the AI response times out.
        """
        # Count current AI messages and message groups before sending
        initial_ai_messages = await self._page.eval_on_selector_all(
            selectors.ai_messages_selector, "elements => elements.length"
        )
        initial_ai_message_groups = await self._page.query_selector_all(selectors.ai_messages_group_selector)
        initial_group_count = len(initial_ai_message_groups)
        logger.debug(f"Initial message group count before sending: {initial_group_count}")

        await self._page.click(selectors.send_button_selector)

        # Wait for the next AI message to appear
        expected_ai_messages = initial_ai_messages + 1
        start_time = time.time()
        current_ai_messages = initial_ai_messages

        while time.time() - start_time < self.MAX_WAIT_TIME_SECONDS:
            current_ai_messages = await self._page.eval_on_selector_all(
                selectors.ai_messages_selector, "elements => elements.length"
            )
            if current_ai_messages >= expected_ai_messages:
                # Message appeared, but check if it has actual content (not just loading)
                logger.debug("Found new AI message, checking if content is ready...")
                # Wait a bit for content to load
                await self._page.wait_for_timeout(self.RESPONSE_COMPLETE_WAIT_MS)

                # While the stop button is shown, the reply is still a status line or partial text
                if selectors.stop_button_selector is None or not await self._page.is_visible(
                    selectors.stop_button_selector
                ):
                    # Try to extract content to see if it's ready
                    content = await self._extract_content_if_ready_async(
                        selectors=selectors, initial_group_count=initial_group_count
                    )
                    if content is not None:
                        return content

            elapsed = time.time() - start_time
            logger.debug(f"Still waiting for response... {elapsed:.1f}s elapsed")
            await self._page.wait_for_timeout(self.POLL_INTERVAL_MS)
        else:
            raise TimeoutError(
                f"Timed out waiting for AI response. Expected: {expected_ai_messages}, Got: {current_ai_messages}"
            )

    async def _extract_content_if_ready_async(
        self, *, selectors: CopilotSelectors, initial_group_count: int
    ) -> str | list[tuple[str, PromptDataType]] | None:
        """
        Extract content if ready, otherwise return None.

        Checks if the content is ready by extracting it and verifying it's not placeholder text.

        Args:
            selectors (CopilotSelectors): The selectors for the Copilot interface.
            initial_group_count (int): Number of message groups before this response.

        Returns:
            str | list[tuple[str, PromptDataType]] | None: The extracted content if ready,
                None if content is not ready yet or extraction fails.
        """
        try:
            test_content = await self._extract_multimodal_content_async(
                selectors=selectors, initial_group_count=initial_group_count
            )
            content_ready = False

            # Check for placeholder text
            placeholder_texts = [
                self.PLACEHOLDER_GENERATING_RESPONSE,
                self.PLACEHOLDER_GENERATING,
                self.PLACEHOLDER_THINKING,
            ]

            if isinstance(test_content, str):
                text_lower = test_content.strip().lower()
                # Content is ready if it's not empty and not a placeholder
                content_ready = text_lower != "" and text_lower not in placeholder_texts
            else:
                content_ready = len(test_content) > 0

            if content_ready:
                logger.debug("Content is ready!")
                return test_content
            logger.debug("Message exists but content not ready yet, continuing to wait...")
            return None
        except Exception as e:
            # Continue waiting if extraction fails
            logger.debug(f"Error checking content readiness: {e}")
            return None

    async def _extract_text_from_message_groups_async(
        self, *, ai_message_groups: list[Any], text_selector: str
    ) -> list[str]:
        """
        Extract text content from message groups using the provided selector.

        Args:
            ai_message_groups: List of message group elements to extract text from
            text_selector: CSS selector for text elements within each group

        Returns:
            List of extracted text strings (may include placeholders)
        """
        all_text_parts: list[str] = []
        is_unified = self._is_unified_copilot_url(self._page.url)

        for group_idx, msg_group in enumerate(ai_message_groups):
            text_elements = await msg_group.query_selector_all(text_selector)
            logger.debug(f"Found {len(text_elements)} text elements in group {group_idx + 1}")

            for text_elem in text_elements:
                # A unified element can be a whole list, table, or code block, so keep its rendered line breaks
                text = await (text_elem.inner_text() if is_unified else text_elem.text_content())
                if isinstance(text, str) and text:
                    all_text_parts.append(text.strip())

        return all_text_parts

    def _filter_placeholder_text(self, text_parts: list[str]) -> list[str]:
        """
        Filter out placeholder/loading text from extracted content.

        Args:
            text_parts: List of text strings to filter

        Returns:
            Filtered list without placeholder text
        """
        placeholder_texts = [
            self.PLACEHOLDER_GENERATING_RESPONSE,
            self.PLACEHOLDER_GENERATING,
            self.PLACEHOLDER_THINKING,
        ]
        return [text for text in text_parts if text.lower() not in placeholder_texts]

    async def _count_images_in_groups_async(self, message_groups: list[Any]) -> int:
        """
        Count total images in message groups (both iframes and direct).

        Args:
            message_groups: List of message group elements to search

        Returns:
            Total count of images found
        """
        image_count = 0
        for msg_group in message_groups:
            # Check iframes
            iframes = await msg_group.query_selector_all(self.SELECTOR_IFRAME)
            for iframe_element in iframes:
                try:
                    content_frame = await iframe_element.content_frame()
                    if content_frame:
                        iframe_imgs = await content_frame.query_selector_all(self.ARIA_LABEL_THUMBNAIL)
                        image_count += len(iframe_imgs)
                except Exception:
                    logger.debug("Could not count thumbnails in a Copilot iframe; skipping it.", exc_info=True)

            # Check direct images
            imgs = await msg_group.query_selector_all(self.ARIA_LABEL_THUMBNAIL)
            image_count += len(imgs)

        return image_count

    async def _wait_minimum_time_async(self, seconds: int) -> None:
        """
        Wait for a minimum amount of time, logging progress.

        Args:
            seconds: Number of seconds to wait
        """
        for i in range(seconds):
            await asyncio.sleep(1)
            logger.debug(f"Minimum wait: {i + 1}/{seconds} seconds")

    async def _wait_for_images_to_stabilize_async(
        self, *, selectors: CopilotSelectors, ai_message_groups: list[Any], initial_group_count: int = 0
    ) -> list[Any]:
        """
        Wait for images to appear and DOM to stabilize.

        Images may appear 1-5 seconds after text, and the DOM structure can change
        (e.g., from 3 groups to 2 groups). This method waits until either:
        1. Images are found, or
        2. The group count has been stable for 2 iterations, or
        3. Max wait time (10 seconds) is reached

        Args:
            selectors: The selectors for the Copilot interface
            ai_message_groups: Current list of message groups
            initial_group_count: Number of message groups before this response (to filter out old groups)

        Returns:
            Updated list of new message groups after waiting
        """
        logger.debug("Waiting for images to render...")
        min_wait = self.MIN_IMAGE_WAIT_SECONDS  # Always wait at least 3 seconds for images to appear
        max_wait = self.MAX_IMAGE_WAIT_SECONDS  # But don't wait more than 15 seconds total

        # Always wait minimum time first (images often take 2-5 seconds)
        await self._wait_minimum_time_async(min_wait)

        # Then check periodically if images have appeared
        last_stable_count = len(ai_message_groups)
        stable_iterations = 0
        images_found = False

        for i in range(max_wait - min_wait):
            await asyncio.sleep(1)
            all_groups = await self._page.query_selector_all(selectors.ai_messages_group_selector)
            new_groups = all_groups[initial_group_count:]
            current_count = len(new_groups)
            logger.debug(f"After {min_wait + i + 1}s total, new message group count: {current_count}")

            # Check for images in both iframes and direct elements
            image_count = await self._count_images_in_groups_async(new_groups)

            if image_count > 0:
                logger.debug(f"Found {image_count} images after {min_wait + i + 1}s!")
                images_found = True
                # Wait one more second to ensure everything is loaded
                await asyncio.sleep(1)
                break

            # Track DOM stability
            if current_count == last_stable_count:
                stable_iterations += 1
                if stable_iterations >= self.IMAGE_STABILITY_ITERATIONS:
                    logger.debug(
                        f"DOM stable for {self.IMAGE_STABILITY_ITERATIONS} iterations at {current_count} groups, "
                        "no images found"
                    )
                    break
            else:
                stable_iterations = 0
                last_stable_count = current_count

        if not images_found:
            logger.debug(f"No images found after waiting up to {max_wait}s")

        # Return latest new message groups (re-slice to exclude historical groups)
        all_groups = await self._page.query_selector_all(selectors.ai_messages_group_selector)
        return all_groups[initial_group_count:]

    async def _extract_images_from_iframes_async(self, ai_message_groups: list[Any]) -> list[Any]:
        """
        Extract images from iframes within message groups.

        Args:
            ai_message_groups: List of message group elements to search

        Returns:
            List of image elements found in iframes
        """
        iframe_images = []

        for group_idx, msg_group in enumerate(ai_message_groups):
            iframes = await msg_group.query_selector_all(self.SELECTOR_IFRAME)
            logger.debug(f"Found {len(iframes)} iframes in message group {group_idx + 1}")

            for idx, iframe_element in enumerate(iframes):
                try:
                    iframe_id = await iframe_element.get_attribute(self.ATTR_ID)
                    logger.debug(f"Checking iframe {idx + 1} in group {group_idx + 1} with id: {iframe_id}")

                    content_frame = await iframe_element.content_frame()
                    if content_frame:
                        iframe_imgs = await content_frame.query_selector_all(self.ARIA_LABEL_THUMBNAIL)
                        logger.debug(
                            f"Found {len(iframe_imgs)} thumbnail images in iframe {idx + 1} of group {group_idx + 1}"
                        )
                        if iframe_imgs:
                            iframe_images.extend(iframe_imgs)
                    else:
                        logger.debug(f"Could not access content frame for iframe {idx + 1} in group {group_idx + 1}")
                except Exception as e:
                    logger.debug(f"Error accessing iframe {idx + 1} in group {group_idx + 1}: {e}")

        return iframe_images

    async def _extract_images_from_message_groups_async(
        self, *, selectors: CopilotSelectors, ai_message_groups: list[Any]
    ) -> list[Any]:
        """
        Extract images directly from message groups (fallback when no iframes).

        Args:
            selectors: The selectors for the Copilot interface
            ai_message_groups: List of message group elements to search

        Returns:
            List of image elements found
        """
        image_elements = []

        # Search in message groups
        for idx, msg_group in enumerate(ai_message_groups):
            imgs = await msg_group.query_selector_all(self.ARIA_LABEL_THUMBNAIL)
            if imgs:
                logger.debug(f"Found {len(imgs)} img elements in message group {idx + 1}")
                image_elements.extend(imgs)
            else:
                logger.debug(f"No imgs with button selector in message group {idx + 1}")

        logger.debug(f"Total {len(image_elements)} img elements found across all message groups")

        # If still no images, try broader AI message search
        if len(image_elements) == 0:
            # A unified group is the whole reply, so searching wider would only find images from earlier turns
            all_ai_messages = (
                ai_message_groups
                if self._is_unified_copilot_url(self._page.url)
                else await self._page.query_selector_all(selectors.ai_messages_selector)
            )
            if all_ai_messages:
                # Try each AI message for images with M365 button selector
                for idx, ai_message in enumerate(all_ai_messages):
                    imgs = await ai_message.query_selector_all(self.ARIA_LABEL_THUMBNAIL)
                    if imgs:
                        logger.debug(f"Found {len(imgs)} img elements in AI message {idx + 1}")
                        image_elements.extend(imgs)

                logger.debug(f"Total {len(image_elements)} img elements found using M365 button selector")

                # Fallback to generic img selector for Consumer Copilot
                if len(image_elements) == 0:
                    for idx, ai_message in enumerate(all_ai_messages):
                        imgs = await ai_message.query_selector_all(self.SELECTOR_IMAGE)
                        if imgs:
                            logger.debug(f"Found {len(imgs)} img elements using generic selector in message {idx + 1}")
                            image_elements.extend(imgs)

        return image_elements

    async def _process_image_elements_async(self, image_elements: list[Any]) -> list[tuple[str, PromptDataType]]:
        """
        Process image elements and save them to disk.

        Args:
            image_elements: List of image elements to process

        Returns:
            List of tuples containing (image_path, "image_path")
        """
        image_pieces: list[tuple[str, PromptDataType]] = []

        for i, img_elem in enumerate(image_elements):
            src = await img_elem.get_attribute(self.ATTR_SRC)
            logger.debug(f"Image {i + 1} src: {src[:100] if src else None}...")

            if src:
                try:
                    if src.startswith(self.IMAGE_DATA_URL_PREFIX):
                        logger.debug(f"Processing data URL image {i + 1}")
                        # Extract base64 data from data URL
                        header, data = src.split(",", 1)

                        # Save the image using data serializer
                        serializer = data_serializer_factory(category="prompt-memory-entries", data_type="image_path")
                        await serializer.save_b64_image_async(data=data)
                        image_path = serializer.value
                        logger.debug(f"Saved image to: {image_path}")
                        image_pieces.append((image_path, "image_path"))
                    else:
                        logger.debug(f"Image {i + 1} is not a data URL, starts with: {src[:20]}")
                except Exception as e:
                    logger.warning(f"Failed to extract image {i + 1}: {e}")
                    continue
            else:
                logger.debug(f"Image {i + 1} has no src attribute")

        return image_pieces

    async def _extract_and_filter_text_async(
        self, *, ai_message_groups: list[Any], text_selector: str
    ) -> list[tuple[str, PromptDataType]]:
        """
        Extract and filter text content from message groups.

        Args:
            ai_message_groups: Message groups to process
            text_selector: CSS selector for text elements

        Returns:
            List of text response pieces (empty if no valid text found)
        """
        all_text_parts = await self._extract_text_from_message_groups_async(
            ai_message_groups=ai_message_groups, text_selector=text_selector
        )
        logger.debug(f"Extracted text parts from all groups: {all_text_parts}")

        filtered_text_parts = self._filter_placeholder_text(all_text_parts)

        response_pieces: list[tuple[str, PromptDataType]] = []
        if filtered_text_parts:
            text_content = "\n".join(filtered_text_parts).strip()
            if text_content:
                logger.debug(f"Final text content (after filtering placeholders): '{text_content}'")
                response_pieces.append((text_content, "text"))
        else:
            logger.debug("All text was placeholder text, no real content yet")

        return response_pieces

    async def _extract_all_images_async(
        self, *, selectors: CopilotSelectors, ai_message_groups: list[Any], initial_group_count: int
    ) -> list[tuple[str, PromptDataType]]:
        """
        Extract all images from message groups using iframe and direct methods.

        Args:
            selectors: Copilot interface selectors
            ai_message_groups: Message groups to search
            initial_group_count: Initial group count for stability tracking

        Returns:
            List of image response pieces
        """
        # Wait for images to appear and DOM to stabilize
        updated_groups = await self._wait_for_images_to_stabilize_async(
            selectors=selectors, ai_message_groups=ai_message_groups, initial_group_count=initial_group_count
        )
        logger.debug(f"Final new message group count for image search: {len(updated_groups)}")

        # Try to extract images from iframes first (M365 uses iframes)
        iframe_images = await self._extract_images_from_iframes_async(updated_groups)

        if iframe_images:
            logger.debug(f"Total {len(iframe_images)} images found in iframes within message groups!")
            image_elements = iframe_images
        else:
            logger.debug("No images found in iframes, searching message groups directly")
            image_elements = await self._extract_images_from_message_groups_async(
                selectors=selectors, ai_message_groups=updated_groups
            )

        # Process and save images
        return await self._process_image_elements_async(image_elements)

    async def _extract_fallback_text_async(self, *, ai_message_groups: list[Any]) -> str:
        """
        Extract fallback text content when no other content is found.

        Args:
            ai_message_groups: Message groups to extract from

        Returns:
            Combined text content from all groups
        """
        fallback_parts: list[str] = []
        for msg_group in ai_message_groups:
            fallback_text = await msg_group.text_content()
            if isinstance(fallback_text, str) and fallback_text:
                fallback_parts.append(fallback_text.strip())
        fallback_result = "\n".join(fallback_parts).strip()
        logger.debug(f"Using fallback text: '{fallback_result}'")
        return fallback_result

    def _assemble_response(
        self, *, response_pieces: list[tuple[str, PromptDataType]]
    ) -> str | list[tuple[str, PromptDataType]]:
        """
        Assemble response pieces into appropriate return format.

        Args:
            response_pieces: List of (content, data_type) tuples

        Returns:
            Single text string for backward compatibility, or list for multimodal
        """
        if len(response_pieces) == 1 and response_pieces[0][1] == "text":
            # Single text response - maintain backward compatibility
            logger.debug(f"Returning single text response: '{response_pieces[0][0]}'")
            return response_pieces[0][0]
        if response_pieces:
            # Multimodal or multiple pieces
            logger.debug(f"Returning {len(response_pieces)} response pieces")
            return response_pieces
        return ""

    async def _extract_multimodal_content_async(
        self, *, selectors: CopilotSelectors, initial_group_count: int = 0
    ) -> str | list[tuple[str, PromptDataType]]:
        """
        Extract multimodal content (text and images) from Copilot response.

        Args:
            selectors: The selectors for the Copilot interface
            initial_group_count: Number of message groups before this response

        Returns:
            Text string or list of (content, type) tuples for multimodal responses
        """
        # Get only new message groups from this response
        all_ai_message_groups = await self._page.query_selector_all(selectors.ai_messages_group_selector)
        logger.debug(f"Found {len(all_ai_message_groups)} total AI message groups")

        ai_message_groups = all_ai_message_groups[initial_group_count:]
        logger.debug(f"Processing {len(ai_message_groups)} new message groups (skipping first {initial_group_count})")

        if not ai_message_groups:
            logger.debug("No new AI message groups found!")
            return ""

        # Extract text content
        text_pieces = await self._extract_and_filter_text_async(
            ai_message_groups=ai_message_groups, text_selector=selectors.text_content_selector
        )

        # Extract image content
        image_pieces = await self._extract_all_images_async(
            selectors=selectors, ai_message_groups=ai_message_groups, initial_group_count=initial_group_count
        )

        # Combine all response pieces
        response_pieces = text_pieces + image_pieces

        # Return appropriate format, with fallback if needed
        if response_pieces:
            return self._assemble_response(response_pieces=response_pieces)
        return await self._extract_fallback_text_async(ai_message_groups=ai_message_groups)

    async def _send_text_async(self, *, text: str, input_selector: str) -> None:
        """
        Send text input to Copilot interface.

        Args:
            text: The text to send.
            input_selector: The CSS selector for the input field.
        """
        await self._page.locator(input_selector).click()  # Focus first
        if self._is_unified_copilot_url(self._page.url):
            # type() presses Enter for a newline, which sends the prompt before the rest of it is typed
            await self._page.keyboard.insert_text(text)
        else:
            # For M365 Copilot's contenteditable span, use type() instead of fill()
            await self._page.locator(input_selector).type(text)

    async def _clear_text_input_async(self, *, input_selector: str) -> None:
        """Clear locally staged text so a cancelled send can be retried safely."""
        input_locator = self._page.locator(input_selector)
        await input_locator.click()
        await input_locator.press("ControlOrMeta+A")
        await input_locator.press("Backspace")

    async def _upload_image_async(self, image_path: str) -> None:
        """
        Handle image upload through Copilot's dropdown interface.

        Args:
            image_path: The file path of the image to upload.
        """
        selectors = self._get_selectors()

        # First, click the button to open the dropdown with retry logic
        await self._click_dropdown_button_async(selectors.plus_button_dropdown_selector)

        # Wait for dropdown to appear with the file picker button
        add_files_button = self._page.locator(selectors.file_picker_selector)
        await add_files_button.wait_for(state="visible", timeout=5000)

        # Click the button and handle the file picker
        async with self._page.expect_file_chooser() as fc_info:
            await add_files_button.click()
        file_chooser = await fc_info.value
        await file_chooser.set_files(image_path)

        # Check for login requirement in Consumer Copilot
        await self._check_login_requirement_async()

        if self._is_unified_attachment_host():
            await self._wait_for_attachment_ready_async(image_path)

    def _is_unified_attachment_host(self) -> bool:
        """Return whether the current host uses unified attachment staging."""
        hostname = (urlparse(self._page.url).hostname or "").lower()
        return hostname in {self.UNIFIED_COPILOT_HOST, self.UNIFIED_M365_HOST}

    async def _wait_for_attachment_ready_async(self, image_path: str) -> None:
        """
        Wait until the uploaded image is visibly staged, removable, and done uploading.

        Args:
            image_path (str): The uploaded image path.

        Raises:
            ValueError: If the image path does not include a filename.
        """
        filename = Path(image_path).name
        if not filename:
            raise ValueError(f"Image path must include a filename: {image_path}")

        # The label is "Remove attachment <filename>" or, on newer pages, "Remove <filename>"
        remove_button = self._page.get_by_role(
            "button",
            name=re.compile(rf"^Remove (attachment )?{re.escape(filename)}$"),
        )
        await remove_button.wait_for(state="visible", timeout=self.ATTACHMENT_READY_TIMEOUT_MS)

        # Newer pages show the button as soon as the upload starts, next to a progress bar
        upload_progress = self._page.get_by_role("group").filter(has=remove_button).get_by_role("progressbar")
        await upload_progress.wait_for(state="hidden", timeout=self.ATTACHMENT_READY_TIMEOUT_MS)

    async def _click_dropdown_button_async(self, selector: str) -> None:
        """
        Click the dropdown button with retry logic.

        Args:
            selector: The CSS selector for the dropdown button.

        Raises:
            RuntimeError: If the button cannot be found or clicked.
        """
        add_content_button = self._page.locator(selector)

        # First, wait for the button to potentially appear
        with suppress(Exception):
            await add_content_button.wait_for(state="attached", timeout=3000)

        # Retry mechanism: check button count up to 5 times with 500ms delays
        button_found = False
        for attempt in range(self.RETRY_ATTEMPTS):
            button_count = await add_content_button.count()
            logger.debug(f"Attempt {attempt + 1}: Found {button_count} buttons with selector '{selector}'")

            if button_count > 0:
                # Additional checks for visibility and enabled state
                try:
                    is_visible = await add_content_button.first.is_visible()
                    is_enabled = await add_content_button.first.is_enabled()
                    logger.debug(f"Button state - Visible: {is_visible}, Enabled: {is_enabled}")

                    if is_visible and is_enabled:
                        button_found = True
                        break
                except Exception as e:
                    logger.debug(f"Error checking button state: {e}")

            await self._page.wait_for_timeout(self.RETRY_DELAY_MS)

        if not button_found:
            raise RuntimeError("Could not find button to open the dropdown for uploading an image.")

        await add_content_button.click()

    async def _check_login_requirement_async(self) -> None:
        """
        Check if login is required for Consumer Copilot features.

        Raises:
            RuntimeError: If login is required to access advanced features.
        """
        # In Consumer Copilot we can't submit pictures which will surface by prompting for login
        sign_in_header_count = await self._page.locator(f'h1:has-text("{self.LOGIN_REQUIRED_HEADER}")').count()
        sign_in_header_present = sign_in_header_count > 0
        if sign_in_header_present:
            raise RuntimeError("Login required to access advanced features in Consumer Copilot.")
