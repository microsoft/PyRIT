import { test, expect, selectChatTarget, type Locator, type Page } from "./_fixtures";
import { makeTarget, type FlatTarget } from "./_targets";
import { READY_RUNTIME } from "./_runtime";

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/** Return a mock targets list response. */
function mockTargetsList(items: FlatTarget[] = []) {
  return {
    status: 200,
    contentType: "application/json",
    body: JSON.stringify({
      items: items.map(makeTarget),
      pagination: { limit: 200, has_more: false, next_cursor: null, prev_cursor: null },
    }),
  };
}

const SAMPLE_TARGETS = [
  {
    target_registry_name: "target-chat-1",
    target_type: "OpenAIChatTarget",
    endpoint: "https://api.openai.com",
    model_name: "gpt-4o",
    capabilities: { supports_multi_turn: true },
  },
  {
    target_registry_name: "target-image-1",
    target_type: "OpenAIImageTarget",
    endpoint: "https://api.openai.com",
    model_name: "dall-e-3",
  },
];

const LONG_REGISTRY_NAME_A =
  "openai-production-eastus2-red-team-evaluation-primary-deployment";
const LONG_REGISTRY_NAME_B =
  "openai-production-eastus2-red-team-evaluation-secondary-deployment";

const LONG_NAME_TARGETS: FlatTarget[] = [
  {
    target_registry_name: LONG_REGISTRY_NAME_A,
    target_type: "OpenAIChatTarget",
    endpoint: "https://primary.openai.azure.com",
    model_name: "gpt-4o-responsive",
  },
  {
    target_registry_name: LONG_REGISTRY_NAME_B,
    target_type: "OpenAIChatTarget",
    endpoint: "https://secondary.openai.azure.com",
    model_name: "gpt-4o-responsive",
  },
];

const RESPONSIVE_VIEWPORTS = [
  { name: "mobile", width: 390, height: 844 },
  { name: "desktop", width: 1280, height: 800 },
] as const;

const FILTER_TARGETS: FlatTarget[] = [
  {
    target_registry_name: "filter-chat",
    target_type: "OpenAIChatTarget",
    capabilities: {
      supports_system_prompt: true,
      supported_input_modalities: ["text", "image_path"],
      supported_output_modalities: ["text"],
    },
  },
  {
    target_registry_name: "filter-responses",
    target_type: "OpenAIResponseTarget",
    capabilities: {
      supports_json_schema: true,
      supports_system_prompt: true,
      supported_input_modalities: ["text", "function_call_output"],
      supported_output_modalities: ["text"],
    },
  },
  {
    target_registry_name: "filter-speech",
    target_type: "OpenAITTSTarget",
    capabilities: {
      supported_input_modalities: ["text"],
      supported_output_modalities: ["audio_path"],
    },
  },
];

const TARGET_PICKER_CHOICES = [
  {
    targetType: "AzureMLChatTarget",
    displayName: "Azure Machine Learning chat",
    description: "A prompt target for Azure Machine Learning chat endpoints.",
    authModes: ["api_key", "identity"],
  },
  {
    targetType: "OpenAIChatTarget",
    displayName: "OpenAI chat",
    description: "Facilitates multimodal (image and text) input and text output generation.",
    authModes: ["api_key", "identity"],
  },
  {
    targetType: "OpenAICompletionTarget",
    displayName: "OpenAI text completion",
    description: "A prompt target for OpenAI completion endpoints.",
    authModes: ["api_key", "identity"],
  },
  {
    targetType: "OpenAIImageTarget",
    displayName: "OpenAI image",
    description: "A target for image generation or editing using OpenAI's image models.",
    authModes: ["api_key", "identity"],
  },
  {
    targetType: "OpenAIResponseTarget",
    displayName: "OpenAI Responses API",
    description: "Enables communication with endpoints that support the OpenAI Response API.",
    authModes: ["api_key", "identity"],
  },
  {
    targetType: "OpenAITTSTarget",
    displayName: "OpenAI text to speech",
    description: "A prompt target for OpenAI Text-to-Speech (TTS) endpoints.",
    authModes: ["api_key", "identity"],
  },
  {
    targetType: "OpenAIVideoTarget",
    displayName: "OpenAI video",
    description: "OpenAI Video Target using the OpenAI SDK for video generation.",
    authModes: ["api_key", "identity"],
  },
  {
    targetType: "RoundRobinTarget",
    displayName: "Weighted round robin",
    description: "A prompt target that distributes requests across multiple inner targets using weighted round-robin selection.",
    authModes: ["api_key"],
  },
] as const;

async function routeResponsiveTargetData(
  page: Page,
  targets: FlatTarget[]
): Promise<void> {
  await page.route(/\/api\/targets\/types(?:\?.*)?$/, async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        items: [
          {
            target_type: "OpenAIChatTarget",
            parameters: [],
            supported_auth_modes: ["api_key", "identity"],
          },
          {
            target_type: "RoundRobinTarget",
            parameters: [],
            supported_auth_modes: ["api_key"],
          },
        ],
      }),
    });
  });
  await page.route(/\/api\/targets(?:\?.*)?$/, async (route) => {
    await route.fulfill(mockTargetsList(targets));
  });
}

async function expectWithin(
  child: Locator,
  container: Locator
): Promise<void> {
  const childBox = await child.boundingBox();
  const containerBox = await container.boundingBox();
  if (!childBox || !containerBox) {
    throw new Error("Expected visible child and container bounds");
  }

  expect(childBox.x).toBeGreaterThanOrEqual(containerBox.x);
  expect(childBox.x + childBox.width).toBeLessThanOrEqual(
    containerBox.x + containerBox.width
  );
}

/** Navigate to the target registry. */
async function goToTargets(page: Page) {
  await page.goto("/");
  await page.getByRole("button", { name: "Registry", exact: true }).click();
  await expect(page.getByText("Target Registry")).toBeVisible({ timeout: 10000 });
}

async function selectTargetType(
  page: Page,
  dialog: Locator,
  targetType: string
): Promise<void> {
  const picker = dialog.getByRole("combobox", { name: "Target Type" });
  await expect(picker).toBeEnabled();
  await picker.click();
  await page.getByRole("option", {
    name: new RegExp(`Implementation: ${targetType}`),
  }).click();
}

async function checkFilterOptions(
  page: Page,
  filterName: string,
  optionNames: readonly string[]
): Promise<void> {
  await page.getByRole("combobox", { name: filterName, exact: true }).click();
  for (const optionName of optionNames) {
    await page.getByRole("menuitemcheckbox", { name: optionName, exact: true }).click();
  }
  await page.keyboard.press("Escape");
  await expect(page.getByRole("menuitemcheckbox")).toHaveCount(0);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test.beforeEach(async ({ page }) => {
  await page.route(/\/api\/runtime$/, async (route) => {
    await route.fulfill({ json: READY_RUNTIME });
  });
  await page.route(/\/api\/auth\/config$/, async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({ auth_enabled: false }),
    });
  });
});

test.describe("Target Registry Page", () => {
  test("should show loading state then target list", async ({ page }) => {
    await page.route(/\/api\/targets/, async (route) => {
      // Small delay to see spinner
      await new Promise((r) => setTimeout(r, 200));
      await route.fulfill(mockTargetsList(SAMPLE_TARGETS));
    });

    await goToTargets(page);

    // Table should appear with both targets
    await expect(page.getByText("gpt-4o", { exact: true })).toBeVisible({ timeout: 10000 });
    await expect(page.getByText("dall-e-3", { exact: true })).toBeVisible();
    await expect(page.locator("table").getByText("OpenAIChatTarget")).toBeVisible();
    await expect(page.locator("table").getByText("OpenAIImageTarget")).toBeVisible();
  });

  test("should show empty state when no targets exist", async ({ page }) => {
    await page.route(/\/api\/targets/, async (route) => {
      await route.fulfill(mockTargetsList([]));
    });

    await goToTargets(page);

    await expect(page.getByText("No Targets Configured")).toBeVisible();
    await expect(page.getByRole("button", { name: /create first target/i })).toBeVisible();
  });

  test("should show error state on API failure", async ({ page }) => {
    await page.route(/\/api\/targets/, async (route) => {
      await route.fulfill({ status: 500, body: "Internal Server Error" });
    });

    await goToTargets(page);

    await expect(page.getByText(/error/i)).toBeVisible({ timeout: 10000 });
  });

  test("should retain the adversarial default without an objective default control", async ({ page }) => {
    await page.route(/\/api\/targets/, async (route) => {
      await route.fulfill(mockTargetsList(SAMPLE_TARGETS));
    });

    await goToTargets(page);
    await expect(page.getByText("gpt-4o", { exact: true })).toBeVisible({ timeout: 10000 });

    const defaults = page.getByRole("region", { name: "Target defaults" });
    await expect(defaults.getByRole("combobox", { name: "Default objective target", exact: true })).toHaveCount(0);
    const adversarialDefault = defaults.getByRole("combobox", { name: "Default adversarial target", exact: true });
    await adversarialDefault.selectOption("target-chat-1");

    await expect(page.getByTestId("target-row-target-chat-1").getByText("Adversarial", { exact: true })).toBeVisible();
    await expect(adversarialDefault).toHaveValue("target-chat-1");
  });

  test("should open create target dialog", async ({ page }) => {
    await page.route(/\/api\/targets/, async (route) => {
      await route.fulfill(mockTargetsList([]));
    });

    await goToTargets(page);

    // Click the "New Target" button in the header
    await page.getByRole("button", { name: /new target/i }).click();

    // Dialog should open
    await expect(page.getByText("Create New Target")).toBeVisible();
    await expect(page.getByRole("button", { name: "Save Target" })).toBeVisible();
  });

  test("should update targets after a visible minute without a Refresh control", async ({ page }) => {
    await page.clock.install();
    // Start with initial targets, then after refresh show an additional one.
    // Using a flag-based approach avoids React StrictMode double-mount issues.
    let showExtra = false;
    await page.route(/\/api\/targets/, async (route) => {
      const base = [SAMPLE_TARGETS[0]];
      const items = showExtra ? [...base, SAMPLE_TARGETS[1]] : base;
      await route.fulfill(mockTargetsList(items));
    });

    await goToTargets(page);
    // First load shows one target
    await expect(page.getByText("gpt-4o", { exact: true })).toBeVisible({ timeout: 10000 });
    await expect(page.getByText("dall-e-3", { exact: true })).not.toBeVisible();

    showExtra = true;
    await expect(page.getByRole("button", { name: /^Refresh$/ })).toHaveCount(0);
    await page.clock.fastForward(60_000);

    // Second target should now appear
    await expect(page.getByText("dall-e-3", { exact: true })).toBeVisible({ timeout: 10000 });
  });

  test("should keep focus on Reset all filters after it clears them", async ({ page }) => {
    await routeResponsiveTargetData(page, FILTER_TARGETS);
    await goToTargets(page);
    await checkFilterOptions(page, "Filter by type:", ["OpenAIChatTarget"]);
    await expect(page.getByTestId("target-row-filter-speech")).toHaveCount(0);

    const reset = page.getByRole("button", { name: "Reset all filters", exact: true });
    await reset.focus();
    await page.keyboard.press("Enter");

    await expect(page.getByTestId("target-row-filter-speech")).toBeVisible();
    await expect(reset).toBeFocused();
    await expect(reset).toHaveAttribute("aria-disabled", "true");
  });
});

test.describe("Create Target Dialog", () => {
  test("should make all target choices distinguishable and keyboard navigable", async ({
    page,
  }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.route(/\/api\/targets\/types(?:\?.*)?$/, async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          items: TARGET_PICKER_CHOICES.map((choice) => ({
            target_type: choice.targetType,
            parameters: [],
            supported_auth_modes: choice.authModes,
            description: choice.description,
          })),
        }),
      });
    });
    await page.route(/\/api\/targets(?:\?.*)?$/, async (route) => {
      await route.fulfill(mockTargetsList([]));
    });

    await goToTargets(page);
    await page.getByRole("button", { name: /new target/i }).click();

    const dialog = page.getByRole("dialog");
    const picker = dialog.getByRole("combobox", { name: "Target Type" });
    await expect(picker).toBeEnabled();
    await picker.focus();
    await page.keyboard.press("Enter");

    const listbox = page.getByRole("listbox");
    await expect(listbox).toBeVisible();
    await expect(listbox.getByRole("option")).toHaveCount(8);
    for (const choice of TARGET_PICKER_CHOICES) {
      const option = listbox.getByRole("option", {
        name: new RegExp(`Implementation: ${choice.targetType}`),
      });
      await expect(option).toContainText(choice.displayName);
      await expect(option).toContainText(choice.targetType);
      await expect(option).toContainText(choice.description);
    }

    const listboxWidths = await listbox.evaluate((element) => ({
      clientWidth: element.clientWidth,
      scrollWidth: element.scrollWidth,
    }));
    expect(listboxWidths.scrollWidth).toBeLessThanOrEqual(listboxWidths.clientWidth);

    await page.keyboard.press("End");
    await page.keyboard.press("Enter");
    await expect(picker).toContainText("Weighted round robin");
    const selectedDetails = dialog.getByRole("region", {
      name: "Selected target details",
    });
    await expect(selectedDetails).toContainText("RoundRobinTarget");
    await expect(selectedDetails).toContainText("weighted round-robin selection");
    await expect(selectedDetails).toContainText("Supported authentication: API key");
  });

  test("should save a target through the dialog", async ({ page }) => {
    let createdTarget: FlatTarget | null = null;
    let createBody: Record<string, unknown> | null = null;

    await page.route(/\/api\/targets/, async (route) => {
      if (route.request().method() === "POST") {
        const body = JSON.parse(route.request().postData() ?? "{}");
        createBody = body;
        createdTarget = {
          target_registry_name: "new-target-1",
          target_type: body.type,
          endpoint: body.params?.endpoint,
          model_name: body.params?.model_name,
        };
        await route.fulfill({
          status: 201,
          contentType: "application/json",
          body: JSON.stringify(createdTarget),
        });
      } else {
        // GET — return the created target if available
        const items = createdTarget ? [createdTarget] : [];
        await route.fulfill(mockTargetsList(items));
      }
    });
    // Registered last, so it answers the type list instead of the route above.
    await page.route(/\/api\/targets\/types(?:\?.*)?$/, async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          items: [
            {
              target_type: "OpenAIChatTarget",
              parameters: [
                { name: "endpoint", type_name: "str", required: true, default: null },
                { name: "model_name", type_name: "str", required: true, default: null },
              ],
              supported_auth_modes: ["api_key", "identity", "none"],
              saveable_auth_modes: ["identity", "none"],
              not_saveable_reason: null,
            },
          ],
        }),
      });
    });
    // Also registered after the broad route, so the dialog's save check isn't taken for a create.
    await page.route(/\/api\/targets\/saveability$/, async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ not_saveable_reason: null }),
      });
    });

    await goToTargets(page);

    // Click "New Target" button
    await page.getByRole("button", { name: /new target/i }).click();
    await expect(page.getByText("Create New Target")).toBeVisible();

    // Fill form fields
    const dialog = page.locator('[role="dialog"]');

    // Select target type
    await selectTargetType(page, dialog, "OpenAIChatTarget");

    // Fill endpoint
    await dialog.getByPlaceholder("https://your-resource.openai.azure.com/").fill("https://my-endpoint.openai.azure.com/");

    // The picker must keep showing the selection once focus moves to another field
    await expect(dialog.getByRole("combobox", { name: "Target Type" })).toContainText(
      "OpenAI chat"
    );

    // Fill model name
    await dialog.getByPlaceholder("e.g. gpt-4o, my-deployment").fill("gpt-4o-test");

    await dialog.getByRole("button", { name: "Save Target" }).click();

    // Dialog should close and target should appear in the list
    await expect(page.getByText("Create New Target")).not.toBeVisible({ timeout: 5_000 });
    expect(createBody).toMatchObject({
      name: "openai_chat_gpt_4o_test",
      type: "OpenAIChatTarget",
      auth_mode: "identity",
      persist: true,
    });
    await expect(page.getByText("gpt-4o-test", { exact: true })).toBeVisible({ timeout: 10_000 });
    await expect(page.getByText("OpenAIChatTarget")).toBeVisible();
  });

  test("should require an endpoint and validate the identity host", async ({ page }) => {
    await page.route(/\/api\/targets\/types(?:\?.*)?$/, async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          items: [
            {
              target_type: "OpenAIChatTarget",
              parameters: [
                {
                  name: "endpoint",
                  type_name: "str",
                  required: true,
                  default: null,
                },
              ],
              supported_auth_modes: ["api_key", "identity"],
            },
          ],
        }),
      });
    });
    await page.route(/\/api\/targets(?:\?.*)?$/, async (route) => {
      await route.fulfill(mockTargetsList([]));
    });

    await goToTargets(page);

    // Open dialog
    await page.getByRole("button", { name: /new target/i }).click();
    await expect(page.getByText("Create New Target")).toBeVisible();

    const dialog = page.locator('[role="dialog"]');
    const createBtn = dialog.getByRole("button", { name: "Save Target" });
    await expect(createBtn).toBeDisabled();

    await selectTargetType(
      page,
      dialog,
      "OpenAIChatTarget"
    );

    // Every rendered endpoint field is required.
    await expect(createBtn).toBeDisabled();
    await dialog.getByPlaceholder("https://your-resource.openai.azure.com/").fill(
      "https://api.openai.com"
    );
    await expect(createBtn).toBeEnabled();

    // Identity authentication additionally requires a recognized Azure host.
    await dialog.getByRole("radio", { name: /Identity-based/ }).click();
    await expect(createBtn).toBeDisabled();

    await dialog.getByPlaceholder("https://your-resource.openai.azure.com/").fill(
      "https://test.openai.azure.com"
    );
    await expect(createBtn).toBeEnabled();
  });
});

test.describe("Responsive Target Registry", () => {
  test("should keep Hide under Show hidden targets while a wide table scrolls at laptop width", async ({
    page,
  }) => {
    await page.setViewportSize({ width: 1366, height: 768 });
    await routeResponsiveTargetData(page, LONG_NAME_TARGETS);
    await goToTargets(page);
    const region = page.getByTestId("target-table-scroll-region");
    const hide = page.getByTestId(`toggle-target-visibility-${LONG_REGISTRY_NAME_A}`);
    const showHidden = page.getByTestId("show-hidden-targets");
    const autoDetect = page.getByRole("button", { name: "Auto-detect capabilities" });
    await expect(hide).toBeVisible();

    const widths = await region.evaluate((element) => ({
      clientWidth: element.clientWidth,
      scrollWidth: element.scrollWidth,
    }));
    expect(widths.scrollWidth).toBeGreaterThan(widths.clientWidth);
    for (const scrollLeft of [0, widths.scrollWidth]) {
      await region.evaluate((element, left) => {
        element.scrollLeft = left;
      }, scrollLeft);
      for (const control of [autoDetect, showHidden, hide]) {
        await expectWithin(control, region);
      }
      const hideBox = await hide.boundingBox();
      const showHiddenBox = await showHidden.boundingBox();
      if (!hideBox || !showHiddenBox) {
        throw new Error("Expected visible Hide and Show hidden targets bounds");
      }
      // Hide sits in the column right under Show hidden targets.
      expect(hideBox.x).toBeGreaterThanOrEqual(showHiddenBox.x);
      expect(hideBox.x + hideBox.width).toBeLessThanOrEqual(showHiddenBox.x + showHiddenBox.width);
    }
  });

  for (const viewport of RESPONSIVE_VIEWPORTS) {
    test(`should contain configuration actions at ${viewport.name} width`, async ({
      page,
    }) => {
      await page.setViewportSize({
        width: viewport.width,
        height: viewport.height,
      });
      await routeResponsiveTargetData(page, LONG_NAME_TARGETS);
      await goToTargets(page);
      await expect(page.getByText("gpt-4o-responsive", { exact: true }).first()).toBeVisible();

      const config = page.getByTestId("target-config");
      const newTargetButton = page.getByRole("button", { name: /new target/i });
      await expect(newTargetButton).toBeVisible();
      await expectWithin(newTargetButton, config);

      const configWidth = await config.evaluate((element) => ({
        clientWidth: element.clientWidth,
        scrollWidth: element.scrollWidth,
      }));
      expect(configWidth.scrollWidth).toBeLessThanOrEqual(
        configWidth.clientWidth
      );

      await newTargetButton.click();
      await expect(page.getByRole("dialog")).toBeVisible();
    });

    test(`should contain long Round Robin selections at ${viewport.name} width`, async ({
      page,
    }) => {
      await page.setViewportSize({
        width: viewport.width,
        height: viewport.height,
      });
      await routeResponsiveTargetData(page, LONG_NAME_TARGETS);
      await goToTargets(page);
      await expect(page.getByText("gpt-4o-responsive", { exact: true }).first()).toBeVisible();

      await page.getByRole("button", { name: /new target/i }).click();
      const dialog = page.getByRole("dialog");
      await expect(dialog).toBeVisible();
      await selectTargetType(page, dialog, "RoundRobinTarget");

      const addTargetSelect = dialog.locator("select");
      await addTargetSelect.selectOption(LONG_REGISTRY_NAME_A);
      await addTargetSelect.selectOption(LONG_REGISTRY_NAME_B);

      const firstTargetName = dialog.getByLabel(
        `Selected target: ${LONG_REGISTRY_NAME_A} (gpt-4o-responsive)`
      );
      await expect(firstTargetName).toBeVisible();
      await firstTargetName.focus();
      await expect(page.getByRole("tooltip")).toContainText(
        LONG_REGISTRY_NAME_A
      );

      const form = page.getByTestId("create-target-form");
      const formWidths = await form.evaluate((element) => ({
        clientWidth: element.clientWidth,
        scrollWidth: element.scrollWidth,
      }));
      expect(formWidths.scrollWidth).toBeLessThanOrEqual(
        formWidths.clientWidth
      );
      const dialogWidths = await dialog.evaluate((element) => ({
        clientWidth: element.clientWidth,
        scrollWidth: element.scrollWidth,
      }));
      expect(dialogWidths.scrollWidth).toBeLessThanOrEqual(
        dialogWidths.clientWidth
      );

      await expectWithin(
        dialog.getByLabel(`Weight for ${LONG_REGISTRY_NAME_A}`),
        dialog
      );
      await expectWithin(
        dialog.getByRole("button", {
          name: `Remove ${LONG_REGISTRY_NAME_B}`,
        }),
        dialog
      );
    });

    test(`should fit and reset filter selections at ${viewport.name} width`, async ({
      page,
    }) => {
      await page.setViewportSize({
        width: viewport.width,
        height: viewport.height,
      });
      await routeResponsiveTargetData(page, FILTER_TARGETS);
      await goToTargets(page);
      await expect(page.getByTestId("target-row-filter-speech")).toBeVisible();

      const selections = [
        {
          filterName: "Filter by type:",
          optionNames: ["OpenAIChatTarget", "OpenAIResponseTarget"],
          summary: "Type: OpenAIChatTarget (+1)",
        },
        {
          filterName: "Filter by input:",
          optionNames: ["Function call output", "Image"],
          summary: "Inputs: Function call output (+1)",
        },
        {
          filterName: "Filter by capability:",
          optionNames: ["System Prompt", "JSON Schema"],
          summary: "Capabilities: System Prompt (+1)",
        },
      ] as const;
      for (const { filterName, optionNames } of selections) {
        await checkFilterOptions(page, filterName, optionNames);
      }
      await expect(page.getByTestId("target-row-filter-responses")).toBeVisible();
      await expect(page.getByTestId("target-row-filter-chat")).toHaveCount(0);

      for (const { filterName, summary } of selections) {
        const filter = page.getByRole("combobox", { name: filterName, exact: true });
        await expect(filter).toHaveValue(summary);
        const widths = await filter.evaluate((element) => ({
          clientWidth: element.clientWidth,
          scrollWidth: element.scrollWidth,
        }));
        expect(widths.scrollWidth).toBeLessThanOrEqual(widths.clientWidth);
      }

      await page.getByRole("button", { name: "Reset all filters", exact: true }).click();
      for (const { filterName, summary } of selections) {
        await expect(page.getByRole("combobox", { name: filterName, exact: true })).not.toHaveValue(summary);
      }
      await expect(page.getByTestId("target-row-filter-chat")).toBeVisible();

      const config = page.getByTestId("target-config");
      const configWidth = await config.evaluate((element) => ({
        clientWidth: element.clientWidth,
        scrollWidth: element.scrollWidth,
      }));
      expect(configWidth.scrollWidth).toBeLessThanOrEqual(
        configWidth.clientWidth
      );
    });
  }
});

test.describe("Target Config ↔ Chat Navigation", () => {
  test("should select a target in a new chat without a Registry objective default", async ({ page }) => {
    await page.route(/\/api\/targets/, async (route) => {
      await route.fulfill(mockTargetsList(SAMPLE_TARGETS));
    });

    await goToTargets(page);
    await expect(page.getByText("gpt-4o", { exact: true })).toBeVisible({ timeout: 10000 });

    await expect(page.getByRole("combobox", { name: "Default objective target", exact: true })).toHaveCount(0);
    await selectChatTarget(page, "target-chat-1");

    // Chat should show the selected target type. Scope to the badge to
    // avoid matching the (hidden) tooltip copy of the same text.
    const badge = page.getByTestId("target-badge");
    await expect(badge).toBeVisible();
    await expect(badge).toContainText("OpenAIChatTarget");
    await expect(badge).toContainText(/gpt-4o/);
  });

  test("should enable sending after a target is set", async ({ page }) => {
    await page.route(/\/api\/targets/, async (route) => {
      await route.fulfill(mockTargetsList(SAMPLE_TARGETS));
    });

    await page.goto("/");
    await page.getByRole("button", { name: "Attacks", exact: true }).click();
    const draft = page.getByRole("textbox", { name: "Type prompt here", exact: true });
    await expect(draft).toBeEnabled();
    await draft.fill("Draft without a target");
    await expect(page.getByRole("button", { name: "Send message" })).toBeDisabled();

    await page.getByRole("combobox", { name: "Objective target", exact: true }).selectOption("target-chat-1");
    const input = page.getByRole("textbox", { name: "Type prompt here", exact: true });
    await expect(input).toHaveValue("Draft without a target");
    await expect(page.getByRole("button", { name: "Send message", exact: true })).toBeEnabled();
  });
});
