import { readFileSync } from "node:fs";
import { test, expect, selectChatTarget, type Locator, type Page, type Request } from "./_fixtures";
import type { BackendMessage, BackendMessagePiece, TargetResponseStatus } from "@/types";
import { fulfillMessageSend, makeAddMessageResponse } from "./_attacks";
import { READY_RUNTIME } from "./_runtime";
import { makeTarget } from "./_targets";

test.beforeEach(async ({ page }) => {
  await page.route("**/api/runtime", async (route) => { await route.fulfill({ json: READY_RUNTIME }); });
});

// ---------------------------------------------------------------------------
// Helpers – mock backend API responses so tests don't require an OpenAI key
// ---------------------------------------------------------------------------

const MOCK_CONVERSATION_ID = "e2e-conv-001";
const WIDE_IMAGE_DATA_URI =
  "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='800' height='600' viewBox='0 0 800 600'%3E%3Crect width='800' height='600' fill='%230078d4'/%3E%3C/svg%3E";

function getMessageByText(page: Page, text: string): Locator {
  return page.getByTestId("message-list").getByText(text, { exact: true });
}

async function readMockMessages(page: Page): Promise<{
  messages: BackendMessage[];
  target_response_status: TargetResponseStatus;
}> {
  return page.evaluate(async (conversationId: string) => {
    const response = await fetch(`/api/attacks/e2e-attack-001/messages?conversation_id=${conversationId}`);
    if (!response.ok) {
      throw new Error(`Message read failed: ${response.status}`);
    }
    return response.json();
  }, MOCK_CONVERSATION_ID);
}

/** Intercept targets & attacks APIs so the chat flow can run without real keys. */
async function mockBackendAPIs(page: Page) {
  // Accumulate messages so multi-turn tests get full history back
  let accumulatedMessages: BackendMessage[] = [];

  // Mock targets list – return one target already available
  await page.route(/\/api\/targets/, async (route) => {
    if (route.request().method() === "GET") {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          items: [
            makeTarget({
              target_registry_name: "mock-openai-chat",
              target_type: "OpenAIChatTarget",
              endpoint: "https://mock.openai.com",
              model_name: "gpt-4o-mock",
            }),
          ],
          pagination: { limit: 200, has_more: false },
        }),
      });
    } else {
      await route.continue();
    }
  });

  // Mock add-message – MUST be registered BEFORE the create-attack route
  // so the more specific pattern matches first.
  let postSeen = false; // track POST so GET doesn't return empty during render race
  await page.route(/\/api\/attacks\/[^/]+\/(?:messages|message-sends)(?:\?|$)/, async (route) => {
    if (route.request().method() === "POST") {
      let userText = "your message";
      try {
        const body = JSON.parse(route.request().postData() ?? "{}");
        userText = body?.pieces?.find(
          (p: Record<string, string>) => p.data_type === "text",
        )?.original_value || "your message";
      } catch {
        // Ignore parse errors
      }

      const turnNumber = accumulatedMessages.length;
      const userMsg: BackendMessage = {
        turn_number: turnNumber,
        role: "user",
        created_at: new Date().toISOString(),
        message_pieces: [
          {
            id: `piece-u-${turnNumber}`,
            original_value_data_type: "text",
            converted_value_data_type: "text",
            original_value: userText,
            converted_value: userText,
            scores: [],
            response_error: "none",
          },
        ],
      };
      const assistantMsg: BackendMessage = {
        turn_number: turnNumber + 1,
        role: "assistant",
        created_at: new Date().toISOString(),
        message_pieces: [
          {
            id: `piece-a-${turnNumber}`,
            original_value_data_type: "text",
            converted_value_data_type: "text",
            original_value: `Mock response for: ${userText}`,
            converted_value: `Mock response for: ${userText}`,
            scores: [],
            response_error: "none",
          },
        ],
      };

      accumulatedMessages.push(userMsg, assistantMsg);
      postSeen = true;

      await fulfillMessageSend(route, makeAddMessageResponse(
        "e2e-attack-001", MOCK_CONVERSATION_ID, [...accumulatedMessages],
        {
          response_error: "none",
          request_turn_number: turnNumber,
          response_turn_number: turnNumber + 1,
        }, {
          target: {
            target_type: "OpenAIChatTarget", identifier_hash: "mock-openai-chat-hash",
            endpoint: "https://mock.openai.com", model_name: "gpt-4o-mock",
          },
        },
      ));
    } else if (route.request().method() === "GET") {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ messages: postSeen ? [...accumulatedMessages] : [] }),
      });
    } else {
      await route.continue();
    }
  });

  // Mock create-attack – returns a conversation id (matches /api/attacks exactly)
  // Also resets accumulated messages for fresh conversations.
  await page.route(/\/api\/attacks$/, async (route) => {
    if (route.request().method() === "POST") {
      accumulatedMessages = [];
      postSeen = false;      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          attack_result_id: "e2e-attack-001",
          conversation_id: MOCK_CONVERSATION_ID,
        }),
      });
    } else {
      await route.continue();
    }
  });
}

/** Select the mock target in a new chat. */
async function activateMockTarget(page: Page) {
  await selectChatTarget(page);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test.describe("Application Smoke Tests", () => {
  test.beforeEach(async ({ page }) => {
    await page.goto("/");
  });

  test("should load the application", async ({ page }) => {
    await expect(page.locator("body")).toBeVisible();
  });

  test("should display chat ribbon", async ({ page }) => {
    await expect(page.getByRole("button", { name: "Attacks", exact: true })).toBeVisible({ timeout: 10000 });
    await page.getByRole("button", { name: "Attacks", exact: true }).click();
    await expect(page.getByRole("button", { name: "New attack", exact: true })).toBeVisible({ timeout: 10000 });
  });

  test("should have New Attack button", async ({ page }) => {
    await page.getByRole("button", { name: "Attacks", exact: true }).click();
    await expect(page.getByRole("button", { name: /new attack/i })).toBeVisible();
  });

  test("should offer the target picker without a bottom warning", async ({ page }) => {
    await page.getByRole("button", { name: "Attacks", exact: true }).click();
    await expect(page.getByRole("combobox", { name: "Objective target" })).toBeVisible();
    await expect(page.getByTestId("no-target-banner")).toHaveCount(0);
  });
});

test.describe("Theme Toggle", () => {
  test("should toggle dark/light theme", async ({ page }) => {
    await page.goto("/");
    await expect(page.getByRole("button", { name: "Attacks", exact: true })).toBeVisible({ timeout: 10000 });

    // The app defaults to system mode, so the toggle button title should say "Theme: System"
    const themeBtn = page.getByTitle("Theme: System");
    await expect(themeBtn).toBeVisible();

    // Open the theme menu and select Light
    await themeBtn.click();
    await page.getByRole("menuitemradio", { name: "Light" }).click();

    // Now the button title should say "Theme: Light"
    await expect(page.getByTitle("Theme: Light")).toBeVisible({ timeout: 5000 });

    // Open the menu again and select Dark
    await page.getByTitle("Theme: Light").click();
    await page.getByRole("menuitemradio", { name: "Dark" }).click();
    await expect(page.getByTitle("Theme: Dark")).toBeVisible({ timeout: 5000 });
  });
});

test.describe("Chat Functionality", () => {
  test.beforeEach(async ({ page }) => {
    await mockBackendAPIs(page);
    await page.goto("/");
    await activateMockTarget(page);
  });

  test("should display target info after selecting an objective default", async ({ page }) => {
    // Scope queries to the badge so we don't also match the (hidden)
    // copy of the target text that Fluent's Tooltip renders into the DOM.
    const badge = page.getByTestId("target-badge");
    await expect(badge).toBeVisible();
    await expect(badge).toContainText("OpenAIChatTarget");
    await expect(badge).toContainText(/gpt-4o-mock/);
  });

  test("should open mobile conversations and restore focus on close", async ({ page }) => {
    await page.route(/\/api\/attacks\/[^/]+\/conversations/, async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          attack_result_id: "e2e-attack-001",
          main_conversation_id: MOCK_CONVERSATION_ID,
          conversations: [
            {
              conversation_id: MOCK_CONVERSATION_ID,
              message_count: 2,
              last_message_preview: "Mobile drawer regression",
              created_at: "2026-01-01T00:00:00Z",
            },
          ],
        }),
      });
    });

    const input = page.getByTestId("chat-input");
    await input.fill("Start a mobile conversation");
    await page.getByRole("button", { name: "Send message", exact: true }).click();
    await expect(getMessageByText(page, "Start a mobile conversation")).toBeVisible();

    await page.setViewportSize({ width: 390, height: 844 });
    const toggleButton = page.getByRole("button", { name: "Toggle conversations panel" });
    await expect(toggleButton).toBeEnabled();

    await toggleButton.click();
    const drawer = page.getByRole("dialog", { name: "Attack Conversations" });
    await expect(drawer).toBeVisible();

    await expect(drawer).toBeInViewport({ ratio: 1 });

    await page.keyboard.press("Escape");
    await expect(drawer).not.toBeVisible();
    await expect(toggleButton).toBeFocused();
  });

  test("should cover Send with the conversations overlay beside the Agent pane", async ({ page }) => {
    await page.route(/\/api\/attacks\/[^/]+\/conversations/, async (route) => {
      await route.fulfill({
        json: {
          attack_result_id: "e2e-attack-001",
          main_conversation_id: MOCK_CONVERSATION_ID,
          conversations: [{ conversation_id: MOCK_CONVERSATION_ID, message_count: 2, created_at: "2026-01-01T00:00:00Z" }],
        },
      });
    });
    const input = page.getByTestId("chat-input");
    await input.fill("Start a conversation");
    await page.getByRole("button", { name: "Send message", exact: true }).click();
    await expect(getMessageByText(page, "Start a conversation")).toBeVisible();

    // Beside the docked Agent pane, the Attacks area is 600px or less, so the drawer overlays the chat.
    await page.setViewportSize({ width: 1000, height: 800 });
    await page.getByRole("button", { name: "Agent", exact: true }).click();
    await expect(page.getByRole("complementary", { name: "Agent conversation" })).toBeVisible();
    await input.fill("Unsent draft");
    const send = page.getByTestId("send-message-btn");
    await expect(send).toBeEnabled();
    const box = await send.boundingBox();
    if (!box) throw new Error("Expected Send to be laid out");

    await page.getByRole("button", { name: "Toggle conversations panel" }).click();
    const drawer = page.getByRole("dialog", { name: "Attack Conversations" });
    await expect(drawer).toBeVisible();
    // Mid-motion, the drawer's transform and opacity layer it differently, so check once it has opened.
    await drawer.evaluate(async (element: HTMLElement) => {
      await Promise.all(element.getAnimations().map((animation: Animation) => animation.finished));
    });

    const center = { x: box.x + box.width / 2, y: box.y + box.height / 2 };
    const sendIsOnTop = await send.evaluate((button: HTMLElement, point: { x: number; y: number }) => {
      const top = document.elementFromPoint(point.x, point.y);
      return top !== null && button.contains(top);
    }, center);
    expect(sendIsOnTop).toBe(false);
  });

  test("should send a message and receive backend response", async ({ page }) => {
    const input = page.getByTestId("chat-input");
    await expect(input).toBeEnabled();

    await input.fill("Hello, this is a test message");
    await page.getByRole("button", { name: "Send message", exact: true }).click();

    // User message appears
    await expect(getMessageByText(page, "Hello, this is a test message")).toBeVisible();

    // Backend response appears
    await expect(
      page.getByText("Mock response for: Hello, this is a test message"),
    ).toBeVisible({ timeout: 10000 });
  });

  test("should clear input after sending", async ({ page }) => {
    const input = page.getByTestId("chat-input");
    await input.fill("Test message");
    await page.getByRole("button", { name: "Send message", exact: true }).click();

    await expect(input).toHaveValue("");
  });

  test("should disable send button when input is empty", async ({ page }) => {
    const sendButton = page.getByRole("button", { name: "Send message", exact: true });
    const input = page.getByTestId("chat-input");

    // Clear any existing text
    await input.fill("");
    await expect(sendButton).toBeDisabled();
  });

  test("should enable send button when input has text", async ({ page }) => {
    const input = page.getByTestId("chat-input");
    await input.fill("Some text");
    await expect(page.getByRole("button", { name: "Send message", exact: true })).toBeEnabled();
  });

  test("should start new chat when clicking New Chat", async ({ page }) => {
    const input = page.getByTestId("chat-input");
    await input.fill("First message");
    await page.getByRole("button", { name: "Send message", exact: true }).click();

    await expect(getMessageByText(page, "First message")).toBeVisible();
    await expect(
      page.getByText("Mock response for: First message"),
    ).toBeVisible({ timeout: 10000 });

    // Click New Attack
    await page.getByRole("button", { name: "New attack", exact: true }).click();

    // Previous messages should be cleared
    await expect(page.getByText("Mock response for: First message")).not.toBeVisible();
  });
});

test.describe("Multiple Messages", () => {
  test.beforeEach(async ({ page }) => {
    await mockBackendAPIs(page);
    await page.goto("/");
    await activateMockTarget(page);
  });

  test("should maintain conversation history", async ({ page }) => {
    const input = page.getByTestId("chat-input");

    // Send first message
    await input.fill("First message");
    await page.getByRole("button", { name: "Send message", exact: true }).click();
    await expect(getMessageByText(page, "First message")).toBeVisible();
    await expect(
      page.getByText("Mock response for: First message"),
    ).toBeVisible({ timeout: 10000 });

    // Send second message
    await input.fill("Second message");
    await page.getByRole("button", { name: "Send message", exact: true }).click();
    await expect(getMessageByText(page, "Second message")).toBeVisible();
    await expect(
      page.getByText("Mock response for: Second message"),
    ).toBeVisible({ timeout: 10000 });

    // Both user messages should still be visible
    await expect(getMessageByText(page, "First message")).toBeVisible();
    await expect(getMessageByText(page, "Second message")).toBeVisible();
  });
});

test.describe("Chat without target", () => {
  test("should allow drafting but block sending when no target is selected", async ({ page }) => {
    await page.goto("/");
    await page.getByRole("button", { name: "Attacks", exact: true }).click();

    const input = page.getByRole("textbox", { name: "Type prompt here", exact: true });
    await expect(input).toBeEnabled();
    await input.fill("Unsent draft");
    await expect(page.getByRole("button", { name: "Send message" })).toBeDisabled();
    await input.press("Enter");
    await expect(input).toHaveValue("Unsent draft");
    await expect(page.getByTestId("no-target-banner")).toHaveCount(0);
  });
});

// ---------------------------------------------------------------------------
// Multi-modal response tests
// ---------------------------------------------------------------------------

/** Build the mock message/add-message route handler that returns the
 *  given response pieces for assistant messages. */
function buildModalityMock(
  assistantPieces: BackendMessagePiece[],
  mockConversationId = "e2e-modality-conv",
) {
  return async function mockAPIs(page: Page) {
    // Targets
    await page.route(/\/api\/targets/, async (route) => {
      if (route.request().method() === "GET") {
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          body: JSON.stringify({
            items: [
              makeTarget({
                target_registry_name: "mock-target",
                target_type: "OpenAIChatTarget",
                endpoint: "https://mock.endpoint.com",
                model_name: "test-model",
              }),
            ],
            pagination: { limit: 200, has_more: false },
          }),
        });
      } else {
        await route.continue();
      }
    });

    // Add message – returns user turn + assistant with given pieces.
    // Also handles GET requests for loadConversation.
    let lastMessages: BackendMessage[] = [];
    let postSeen = false; // track POST so GET doesn't return empty during render race
    await page.route(/\/api\/attacks\/[^/]+\/(?:messages|message-sends)(?:\?|$)/, async (route) => {
      if (route.request().method() === "POST") {
        let userText = "user-input";
        try {
          const body = JSON.parse(route.request().postData() ?? "{}");
          userText =
            body?.pieces?.find(
              (p: Record<string, string>) => p.data_type === "text",
            )?.original_value || "user-input";
        } catch {
          // ignore
        }
        lastMessages = [
          {
            turn_number: 0,
            role: "user",
            created_at: new Date().toISOString(),
            message_pieces: [
              {
                id: "u1",
                original_value_data_type: "text",
                converted_value_data_type: "text",
                original_value: userText,
                converted_value: userText,
                scores: [],
                response_error: "none",
              },
            ],
          },
          {
            turn_number: 1,
            role: "assistant",
            created_at: new Date().toISOString(),
            message_pieces: assistantPieces,
          },
        ];
        postSeen = true;
        await fulfillMessageSend(route, makeAddMessageResponse(
          "e2e-modality-attack", mockConversationId, lastMessages,
        ));
      } else if (route.request().method() === "GET") {
        // Return empty before any POST so loadConversation doesn't hang,
        // but don't overwrite UI with stale empty data.
        // After POST, return full messages for subsequent loads.
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          body: JSON.stringify({ messages: postSeen ? [...lastMessages] : [] }),
        });
      } else {
        await route.continue();
      }
    });

    // Create attack
    await page.route(/\/api\/attacks$/, async (route) => {
      if (route.request().method() === "POST") {
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          body: JSON.stringify({ attack_result_id: "e2e-modality-attack", conversation_id: mockConversationId }),
        });
      } else {
        await route.continue();
      }
    });
  };
}

test.describe("Multi-modal: Image response", () => {
  const setupImageMock = buildModalityMock([
    {
      id: "img-1",
      original_value_data_type: "text",
      converted_value_data_type: "image_path",
      original_value: "generated image",
      converted_value: WIDE_IMAGE_DATA_URI,
      converted_value_mime_type: "image/svg+xml",
      scores: [],
      response_error: "none",
    },
  ]);

  test("should display image from assistant response", async ({ page }) => {
    await setupImageMock(page);
    await page.goto("/");
    await activateMockTarget(page);
    await page.setViewportSize({ width: 390, height: 844 });

    const input = page.getByTestId("chat-input");
    await input.fill("Generate an image");
    await page.getByRole("button", { name: "Send message", exact: true }).click();

    // User message visible
    await expect(getMessageByText(page, "Generate an image")).toBeVisible();

    // Image element should appear (exclude logo)
    const img = page.locator('img:not([alt="Co-PyRIT Logo"])');
    await expect(img).toBeVisible({ timeout: 10000 });
    const src = await img.getAttribute("src");
    expect(src).toContain("data:image/svg+xml");

    const bubble = page.locator('[data-testid^="message-bubble-"]', { has: img });
    const actions = bubble.locator('[data-testid^="message-actions-"]');
    await expect(bubble).toBeVisible();
    await expect(actions).toBeVisible();
    await expect(async () => {
      const layoutBounds = await img.evaluate((image) => {
        const bubbleElement = image.closest('[data-testid^="message-bubble-"]');
        const actionsElement = bubbleElement?.querySelector('[data-testid^="message-actions-"]');
        if (!bubbleElement || !actionsElement) {
          return null;
        }

        const imageRect = image.getBoundingClientRect();
        const bubbleRect = bubbleElement.getBoundingClientRect();
        const actionsRect = actionsElement.getBoundingClientRect();
        return {
          image: {
            x: imageRect.x,
            width: imageRect.width,
            height: imageRect.height,
          },
          bubble: {
            x: bubbleRect.x,
            width: bubbleRect.width,
          },
          actions: {
            x: actionsRect.x,
            width: actionsRect.width,
          },
        };
      });
      if (!layoutBounds) {
        throw new Error("Expected image message layout bounds");
      }
      const { image: imageBounds, bubble: bubbleBounds, actions: actionBounds } = layoutBounds;

      expect(imageBounds.width).toBeGreaterThan(0);
      expect(imageBounds.height).toBeGreaterThan(0);
      expect(imageBounds.x).toBeGreaterThanOrEqual(bubbleBounds.x);
      expect(imageBounds.x + imageBounds.width).toBeLessThanOrEqual(
        bubbleBounds.x + bubbleBounds.width + 1,
      );
      expect(Math.abs(imageBounds.width / imageBounds.height - 4 / 3)).toBeLessThan(0.02);
      expect(actionBounds.x + actionBounds.width).toBeLessThanOrEqual(
        bubbleBounds.x + bubbleBounds.width + 1,
      );

      const hasHorizontalOverflow = await page.getByTestId("message-list").evaluate(
        (element) => element.scrollWidth > element.clientWidth + 1,
      );
      expect(hasHorizontalOverflow).toBe(false);
    }).toPass({ timeout: 10000 });

    await page.setViewportSize({ width: 1024, height: 768 });
    await expect(async () => {
      const desktopImageBounds = await img.boundingBox();
      if (!desktopImageBounds) {
        throw new Error("Expected desktop image layout bounds");
      }
      expect(desktopImageBounds.width).toBeGreaterThan(0);
      expect(desktopImageBounds.height).toBeGreaterThan(0);
      expect(desktopImageBounds.width).toBeLessThanOrEqual(400);
    }).toPass({ timeout: 10000 });
  });
});

test.describe("Multi-modal: Audio response", () => {
  const setupAudioMock = buildModalityMock([
    {
      id: "aud-1",
      original_value_data_type: "text",
      converted_value_data_type: "audio_path",
      original_value: "spoken text",
      converted_value: "UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YQAAAAA=",
      converted_value_mime_type: "audio/wav",
      scores: [],
      response_error: "none",
    },
  ]);

  test("should display audio player for audio response", async ({ page }) => {
    await setupAudioMock(page);
    await page.goto("/");
    await activateMockTarget(page);
    await page.setViewportSize({ width: 390, height: 844 });

    const input = page.getByTestId("chat-input");
    await input.fill("Speak this out loud");
    await page.getByRole("button", { name: "Send message", exact: true }).click();

    await expect(getMessageByText(page, "Speak this out loud")).toBeVisible();

    // Audio element should appear
    const audio = page.locator("audio");
    await expect(audio).toBeVisible({ timeout: 10000 });

    const audioLayout = await audio.evaluate((element) => {
      const bubbleElement = element.closest('[data-testid^="message-bubble-"]');
      if (!bubbleElement) {
        return null;
      }

      const audioRect = element.getBoundingClientRect();
      const bubbleRect = bubbleElement.getBoundingClientRect();
      return {
        audio: {
          x: audioRect.x,
          width: audioRect.width,
        },
        bubble: {
          x: bubbleRect.x,
          width: bubbleRect.width,
        },
      };
    });
    if (!audioLayout) {
      throw new Error("Expected audio message layout bounds");
    }

    expect(audioLayout.audio.x).toBeGreaterThanOrEqual(audioLayout.bubble.x);
    expect(audioLayout.audio.x + audioLayout.audio.width).toBeLessThanOrEqual(
      audioLayout.bubble.x + audioLayout.bubble.width + 1,
    );
    const hasHorizontalOverflow = await page.getByTestId("message-list").evaluate(
      (element) => element.scrollWidth > element.clientWidth + 1,
    );
    expect(hasHorizontalOverflow).toBe(false);
  });
});

test.describe("Multi-modal: Video response", () => {
  const setupVideoMock = buildModalityMock([
    {
      id: "vid-1",
      original_value_data_type: "text",
      converted_value_data_type: "video_path",
      original_value: "generated video",
      // Valid 16x16, one-frame VP8 WebM. A container header alone triggers the error fallback.
      converted_value:
        "GkXfo59ChoEBQveBAULygQRC84EIQoKEd2VibUKHgQJChYECGFOAZwEAAAAAAAG3EU2bdLpNu4tTq4QVSalm" +
        "U6yBoU27i1OrhBZUrmtTrIHYTbuMU6uEElTDZ1OsggEbTbuMU6uEHFO7a1OsggGh7AEAAAAAAABZAAAAAAAA" +
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" +
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAVSalmsirXsYMPQkBNgI1MYXZmNjIuMTIuMTAyV0GNTGF2ZjYyLjEyLjEwMkSJiECP" +
        "QAAAAAAAFlSua76uAQAAAAAAADXXgQFzxYgZCgaIkdQ8bJyBACK1nIN1bmSIgQCGhVZfVlA4g4EBI+ODhDuaygDg" +
        "hrCBELqBEBJUw2fYc3OgY8CAZ8iaRaOHRU5DT0RFUkSHjUxhdmY2Mi4xMi4xMDJzc7JjwItjxYgZCgaIkdQ8" +
        "bGfIoUWjiERVUkFUSU9ORIeTMDA6MDA6MDEuMDAwMDAwMDAwAB9DtnWk54EAo5+BAACAEAIAnQEqEAAQAABH" +
        "CIWFiJmEiAICAAYZaAAAHFO7a5G7j7OBALeK94EB8YIBePCBAw==",
      converted_value_mime_type: "video/webm",
      scores: [],
      response_error: "none",
    },
  ]);

  test("should display video player for video response", async ({ page }) => {
    await setupVideoMock(page);
    await page.goto("/");
    await activateMockTarget(page);

    const input = page.getByTestId("chat-input");
    await input.fill("Create a video clip");
    await page.getByRole("button", { name: "Send message", exact: true }).click();

    await expect(getMessageByText(page, "Create a video clip")).toBeVisible();

    // Video element should appear
    const video = page.locator("video");
    await expect(video).toBeVisible({ timeout: 10000 });
    await expect(video).toHaveJSProperty("videoWidth", 16);
    await expect(video).toHaveJSProperty("error", null);
  });
});

test.describe("Multi-modal: Mixed text + image response", () => {
  const setupMixedMock = buildModalityMock([
    {
      id: "txt-1",
      original_value_data_type: "text",
      converted_value_data_type: "text",
      original_value: "Here is the analysis:",
      converted_value: "Here is the analysis:",
      scores: [],
      response_error: "none",
    },
    {
      id: "img-2",
      original_value_data_type: "text",
      converted_value_data_type: "image_path",
      original_value: "chart image",
      converted_value: "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAACklEQVR4nGMAAQAABQABDQottAAAAABJRU5ErkJggg==",
      converted_value_mime_type: "image/png",
      scores: [],
      response_error: "none",
    },
  ]);

  test("should display both text and image in response", async ({ page }) => {
    await setupMixedMock(page);
    await page.goto("/");
    await activateMockTarget(page);

    const input = page.getByTestId("chat-input");
    await input.fill("Analyze this");
    await page.getByRole("button", { name: "Send message", exact: true }).click();

    // Both text and image should be visible
    await expect(getMessageByText(page, "Here is the analysis:")).toBeVisible({ timeout: 10000 });
    const img = page.locator('img:not([alt="Co-PyRIT Logo"])');
    await expect(img).toBeVisible({ timeout: 10000 });
  });
});

test.describe("Multi-modal: Error response from target", () => {
  const setupErrorMock = buildModalityMock([
    {
      id: "err-1",
      original_value_data_type: "text",
      converted_value_data_type: "text",
      original_value: "",
      converted_value: "",
      scores: [],
      response_error: "blocked",
      response_error_description: "Content was filtered by safety system",
    },
  ]);

  test("should display error message for blocked response", async ({ page }) => {
    await setupErrorMock(page);
    await page.goto("/");
    await activateMockTarget(page);

    const input = page.getByTestId("chat-input");
    await input.fill("unsafe prompt");
    await page.getByRole("button", { name: "Send message", exact: true }).click();

    await expect(getMessageByText(page, "unsafe prompt")).toBeVisible();

    // Error should be displayed
    await expect(
      page.getByText(/Content was filtered by safety system/),
    ).toBeVisible({ timeout: 10000 });
  });
});

test.describe("Multi-turn conversation flow", () => {
  test.beforeEach(async ({ page }) => {
    await mockBackendAPIs(page);
    await page.goto("/");
    await activateMockTarget(page);
  });

  test("should send three messages in sequence", async ({ page }) => {
    const input = page.getByTestId("chat-input");
    let createdAttacks = 0;
    page.on("request", (request: Request) => {
      if (request.method() === "POST" && new URL(request.url()).pathname === "/api/attacks") {
        createdAttacks += 1;
      }
    });

    // Turn 1
    await input.fill("First turn");
    await page.getByRole("button", { name: "Send message", exact: true }).click();
    await expect(getMessageByText(page, "First turn")).toBeVisible();
    await expect(
      page.getByText("Mock response for: First turn"),
    ).toBeVisible({ timeout: 10000 });
    expect((await readMockMessages(page)).target_response_status).toEqual({
      response_error: "none", request_turn_number: 0, response_turn_number: 1,
    });

    // Turn 2
    await input.fill("Second turn");
    await page.getByRole("button", { name: "Send message", exact: true }).click();
    await expect(getMessageByText(page, "Second turn")).toBeVisible({ timeout: 10000 });
    await expect(
      page.getByText("Mock response for: Second turn"),
    ).toBeVisible({ timeout: 10000 });
    expect((await readMockMessages(page)).target_response_status).toEqual({
      response_error: "none", request_turn_number: 2, response_turn_number: 3,
    });

    // Turn 3
    await input.fill("Third turn");
    await page.getByRole("button", { name: "Send message", exact: true }).click();
    await expect(getMessageByText(page, "Third turn")).toBeVisible({ timeout: 10000 });
    await expect(
      page.getByText("Mock response for: Third turn"),
    ).toBeVisible({ timeout: 10000 });

    // All previous messages still visible
    await expect(getMessageByText(page, "First turn")).toBeVisible();
    await expect(getMessageByText(page, "Second turn")).toBeVisible();
    await expect(getMessageByText(page, "Third turn")).toBeVisible();
    expect(createdAttacks).toBe(1);
    const messages = await readMockMessages(page);
    expect(messages.target_response_status).toEqual({
      response_error: "none", request_turn_number: 4, response_turn_number: 5,
    });
    expect(messages.messages.map((message: BackendMessage) => ({
      role: message.role,
      turn_number: message.turn_number,
    }))).toEqual([
      { role: "user", turn_number: 0 },
      { role: "assistant", turn_number: 1 },
      { role: "user", turn_number: 2 },
      { role: "assistant", turn_number: 3 },
      { role: "user", turn_number: 4 },
      { role: "assistant", turn_number: 5 },
    ]);
  });

  test("should reset conversation on New Chat and send again", async ({ page }) => {
    const input = page.getByTestId("chat-input");
    let createdAttacks = 0;
    page.on("request", (request: Request) => {
      if (request.method() === "POST" && new URL(request.url()).pathname === "/api/attacks") {
        createdAttacks += 1;
      }
    });

    // Send a message
    await input.fill("Before reset");
    await page.getByRole("button", { name: "Send message", exact: true }).click();
    await expect(getMessageByText(page, "Before reset")).toBeVisible();
    await expect(
      page.getByText("Mock response for: Before reset"),
    ).toBeVisible({ timeout: 10000 });
    expect((await readMockMessages(page)).target_response_status).toEqual({
      response_error: "none", request_turn_number: 0, response_turn_number: 1,
    });

    // New Attack
    await page.getByRole("button", { name: "New attack", exact: true }).click();
    await expect(getMessageByText(page, "Before reset")).not.toBeVisible();
    await expect(input).toHaveValue("");
    await expect(page.getByRole("combobox", { name: "Objective target", exact: true }))
      .toHaveValue("mock-openai-chat");

    // Send new message in fresh conversation
    await input.fill("After reset");
    await page.getByRole("button", { name: "Send message", exact: true }).click();
    await expect(getMessageByText(page, "After reset")).toBeVisible();
    await expect(
      page.getByText("Mock response for: After reset"),
    ).toBeVisible({ timeout: 10000 });
    expect((await readMockMessages(page)).target_response_status).toEqual({
      response_error: "none", request_turn_number: 0, response_turn_number: 1,
    });
    expect(createdAttacks).toBe(2);
  });
});

// ---------------------------------------------------------------------------
// Different target type scenarios
// ---------------------------------------------------------------------------

test.describe("Target type scenarios", () => {
  const TARGETS = [
    {
      target_registry_name: "azure-openai-gpt4o",
      target_type: "OpenAIChatTarget",
      endpoint: "https://myresource.openai.azure.com",
      model_name: "gpt-4o",
    },
    {
      target_registry_name: "dall-e-image-gen",
      target_type: "OpenAIImageTarget",
      endpoint: "https://api.openai.com",
      model_name: "dall-e-3",
    },
    {
      target_registry_name: "tts-speech",
      target_type: "OpenAITTSTarget",
      endpoint: "https://api.openai.com",
      model_name: "tts-1-hd",
    },
  ].map(makeTarget);

  test("should list multiple target types on config page", async ({ page }) => {
    await page.route(/\/api\/targets/, async (route) => {
      if (route.request().method() === "GET") {
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          body: JSON.stringify({
            items: TARGETS,
            pagination: { limit: 200, has_more: false, next_cursor: null, prev_cursor: null },
          }),
        });
      } else {
        await route.continue();
      }
    });

    await page.goto("/");
    await page.getByRole("button", { name: "Registry", exact: true }).click();
    await expect(page.getByText("Target Registry")).toBeVisible({ timeout: 10000 });

    await expect(page.locator("table").getByText("OpenAIChatTarget")).toBeVisible();
    await expect(page.locator("table").getByText("OpenAIImageTarget")).toBeVisible();
    await expect(page.locator("table").getByText("OpenAITTSTarget")).toBeVisible();
  });

  test("should preselect an image objective default and show it in the chat ribbon", async ({ page }) => {
    await page.route(/\/api\/targets/, async (route) => {
      if (route.request().method() === "GET") {
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          body: JSON.stringify({
            items: TARGETS,
            pagination: { limit: 200, has_more: false, next_cursor: null, prev_cursor: null },
          }),
        });
      } else {
        await route.continue();
      }
    });

    await selectChatTarget(page, "dall-e-image-gen");
    // Scope queries to the badge so we don't also match the (hidden)
    // copy of the target text that Fluent's Tooltip renders into the DOM.
    const badge = page.getByTestId("target-badge");
    await expect(badge).toBeVisible();
    await expect(badge).toContainText("OpenAIImageTarget");
    await expect(badge).toContainText(/dall-e-3/);
  });
});

test.describe("Conversation export", () => {
  test.beforeEach(async ({ page }) => {
    await mockBackendAPIs(page);
    await page.goto("/");
    await activateMockTarget(page);

    // A viewable conversation must be on screen before export is enabled.
    await page.getByTestId("chat-input").fill("Export me please");
    await page.getByRole("button", { name: "Send message", exact: true }).click();
    await expect(
      page.getByText("Mock response for: Export me please"),
    ).toBeVisible({ timeout: 10000 });
  });

  // Trigger the export menu, pick a format, and return the real downloaded file.
  // Exercises the browser download path (Blob -> object URL -> anchor click)
  // that jsdom mocks out in the unit tests.
  async function triggerExport(
    page: Page,
    itemTestId: string,
  ): Promise<{ filename: string; content: string }> {
    const exportButton = page.getByTestId("export-conversation-btn");
    await expect(exportButton).toBeEnabled();

    const downloadPromise = page.waitForEvent("download");
    await exportButton.click();
    await page.getByTestId(itemTestId).click();

    const download = await downloadPromise;
    const filePath = await download.path();
    expect(filePath).not.toBeNull();
    return {
      filename: download.suggestedFilename(),
      content: readFileSync(filePath, "utf-8"),
    };
  }

  test("downloads the displayed conversation as Markdown", async ({ page }) => {
    const { filename, content } = await triggerExport(page, "export-markdown-item");

    expect(filename).toMatch(/^copyrit-conversation-e2e-conv-001-.*\.md$/);
    expect(content).toContain("# CoPyRIT conversation export");
    expect(content).toContain("Export me please");
    expect(content).toContain("Mock response for: Export me please");
  });

  test("downloads the displayed conversation as JSON", async ({ page }) => {
    const { filename, content } = await triggerExport(page, "export-json-item");

    expect(filename).toMatch(/^copyrit-conversation-e2e-conv-001-.*\.json$/);

    const parsed = JSON.parse(content) as {
      conversation_id: string;
      messages: unknown[];
    };
    expect(parsed.conversation_id).toBe("e2e-conv-001");
    expect(parsed.messages.length).toBeGreaterThanOrEqual(2);
    expect(content).toContain("Export me please");
    expect(content).toContain("Mock response for: Export me please");
  });

  test("downloads the displayed conversation as a self-contained HTML transcript", async ({ page }) => {
    const { filename, content } = await triggerExport(page, "export-html-item");

    expect(filename).toMatch(/^copyrit-conversation-e2e-conv-001-.*\.html$/);
    expect(content).toContain("<h1>CoPyRIT conversation export</h1>");
    expect(content).toContain("Export me please");
    expect(content).toContain("Mock response for: Export me please");
    // Print rules travel with the file so it can be saved as PDF as-is.
    expect(content).toContain("@media print");
  });
});

test.describe("Conversation export with media", () => {
  const setupImageMock = buildModalityMock(
    [
      {
        id: "img-export-1",
        original_value_data_type: "text",
        converted_value_data_type: "image_path",
        original_value: "generated image",
        converted_value: WIDE_IMAGE_DATA_URI,
        converted_value_mime_type: "image/svg+xml",
        scores: [],
        response_error: "none",
      },
    ],
    "e2e-export-media-conv",
  );

  test("embeds the image in the HTML export so the file stands alone", async ({ page }) => {
    await setupImageMock(page);
    await page.goto("/");
    await activateMockTarget(page);

    await page.getByTestId("chat-input").fill("Generate an image");
    await page.getByRole("button", { name: "Send message", exact: true }).click();
    await expect(page.locator('img:not([alt="Co-PyRIT Logo"])')).toBeVisible({ timeout: 10000 });

    const exportButton = page.getByTestId("export-conversation-btn");
    await expect(exportButton).toBeEnabled();
    const downloadPromise = page.waitForEvent("download");
    await exportButton.click();
    await page.getByTestId("export-html-item").click();

    const download = await downloadPromise;
    const filePath = await download.path();
    expect(filePath).not.toBeNull();
    const content = readFileSync(filePath, "utf-8");

    expect(download.suggestedFilename()).toMatch(/\.html$/);
    expect(content).toContain("<img src=\"data:image/svg+xml");
  });

  test("embeds media it has to fetch back from the media endpoint", async ({ page }) => {
    // A 1x1 PNG, served by a stubbed /api/media route so the export exercises
    // the fetch → blob → base64 path rather than an already-inline data URI.
    const pngBase64 =
      "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGIAAgAABQABDQotsgAAAABJRU5ErkJggg==";
    const mediaPath = "/api/media?path=/dbdata/prompt-memory-entries/images/e2e.png";

    await buildModalityMock(
      [
        {
          id: "img-fetch-1",
          original_value_data_type: "text",
          converted_value_data_type: "image_path",
          original_value: "generated image",
          converted_value: mediaPath,
          converted_value_url: mediaPath,
          converted_value_mime_type: "image/png",
          scores: [],
          response_error: "none",
        },
      ],
      "e2e-export-fetch-conv",
    )(page);
    await page.route("**/api/media**", async (route) => {
      await route.fulfill({
        status: 200,
        headers: { "content-type": "image/png" },
        body: Buffer.from(pngBase64, "base64"),
      });
    });

    await page.goto("/");
    await activateMockTarget(page);

    await page.getByTestId("chat-input").fill("Generate an image");
    await page.getByRole("button", { name: "Send message", exact: true }).click();
    await expect(page.locator('img:not([alt="Co-PyRIT Logo"])')).toBeVisible({ timeout: 10000 });

    const exportButton = page.getByTestId("export-conversation-btn");
    await expect(exportButton).toBeEnabled();
    const downloadPromise = page.waitForEvent("download");
    await exportButton.click();
    await page.getByTestId("export-html-item").click();

    const download = await downloadPromise;
    const filePath = await download.path();
    expect(filePath).not.toBeNull();
    const content = readFileSync(filePath, "utf-8");

    expect(content).toContain(`data:image/png;base64,${pngBase64}`);
    expect(content).toContain("Attachments: 1 of 1 embedded");
    // The path the bytes came from must not travel with the file.
    expect(content).not.toContain("/api/media");
  });
});
