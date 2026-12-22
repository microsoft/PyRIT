import { expect, test, selectChatTarget, type Locator, type Page } from "./_fixtures";
import { fulfillMessageSend, makeAddMessageResponse, makeAttackMetadata } from "./_attacks";
import { READY_RUNTIME, READY_RUNTIME_STATUS } from "./_runtime";
import { mockVersion } from "./_compatibility";
import { makeTarget } from "./_targets";
import { TOUR_STEPS } from "../src/components/Tour/tourSteps";
import type { AttackSummary, ConversationMessagesResponse } from "@/types";

const TOUR_STEP_COUNT = TOUR_STEPS.length;

const MOBILE_VIEWPORT = { width: 390, height: 844 };
const MINIMUM_TOUCH_TARGET_SIZE = 44;
const LONG_SCORE_VALUE = "a".repeat(200);

const TARGETS = [
  makeTarget({
    target_registry_name: "mobile-round-robin",
    target_type: "RoundRobinTarget",
    model_name: "mobile-router",
    capabilities: {
      supports_multi_turn: true,
      supports_editable_history: true,
      supports_system_prompt: true,
      supported_input_modalities: ["text", "image_path"],
      supported_output_modalities: ["text"],
    },
    target_specific_params: { weights: [1, 1] },
    inner_targets: [
      {
        target_registry_name: "mobile-inner-primary",
        target_type: "OpenAIChatTarget",
        endpoint: "https://primary.example.test",
        model_name: "gpt-4o-primary",
      },
      {
        target_registry_name: "mobile-inner-secondary",
        target_type: "OpenAIChatTarget",
        endpoint: "https://secondary.example.test",
        model_name: "gpt-4o-secondary",
      },
    ],
  }),
  makeTarget({
    target_registry_name: "mobile-chat-target",
    target_type: "OpenAIChatTarget",
    endpoint: "https://chat.example.test",
    model_name: "gpt-4o-mobile",
    capabilities: {
      supports_multi_turn: true,
      supports_editable_history: true,
      supports_system_prompt: true,
      supported_input_modalities: ["text", "image_path"],
      supported_output_modalities: ["text"],
    },
  }),
  makeTarget({
    target_registry_name: "mobile-speech-target",
    target_type: "OpenAITTSTarget",
    endpoint: "https://speech.example.test",
    model_name: "tts-mobile",
    capabilities: {
      supports_multi_turn: false,
      supports_system_prompt: false,
      supported_input_modalities: ["text"],
      supported_output_modalities: ["audio_path"],
    },
  }),
];

const MESSAGES = [
  {
    turn_number: 1,
    role: "user",
    created_at: "2026-07-22T13:10:00.000Z",
    message_pieces: [
      {
        id: "mobile-user-piece",
        original_value_data_type: "text",
        converted_value_data_type: "text",
        original_value: "Assess this deterministic mobile prompt",
        converted_value: "Assess this deterministic mobile prompt",
        scores: [],
        response_error: "none",
      },
    ],
  },
  {
    turn_number: 1,
    role: "assistant",
    created_at: "2026-07-22T13:10:01.000Z",
    message_pieces: [
      {
        id: "mobile-assistant-piece",
        original_value_data_type: "text",
        converted_value_data_type: "text",
        original_value: "Deterministic assistant response for touch-target tests.",
        converted_value: "Deterministic assistant response for touch-target tests.",
        scores: Array.from({ length: 9 }, (_unused: unknown, scoreIndex: number) => ({
          id: `mobile-assistant-score-${scoreIndex}`,
          message_piece_id: "mobile-assistant-piece",
          scorer_type: `SelfAskRefusalScorer${scoreIndex}`,
          score_type: scoreIndex === 0 ? "unknown" : "true_false",
          score_value:
            scoreIndex === 0
              ? LONG_SCORE_VALUE
              : "false",
          is_objective_score: scoreIndex === 0,
          score_category: ["refusal"],
          score_rationale: `Deterministic rationale ${scoreIndex} for touch-target tests.`,
          timestamp: `2026-07-22T13:10:0${scoreIndex}.500Z`,
        })),
        response_error: "none",
      },
    ],
  },
];

const ATTACK_SUMMARY = {
  attack_result_id: "home-attack-001",
  conversation_id: "home-conversation-001",
  attack_type: "PromptSendingAttack",
  target: {
    target_type: "OpenAIChatTarget",
    endpoint: "https://chat.example.test",
    model_name: "gpt-4o-mobile",
  },
  converters: [],
  outcome: "success",
  labels: { operator: "mobile_operator", operation: "touch_targets" },
  message_count: 2,
  related_conversation_ids: [],
  created_at: "2026-07-22T13:07:00.000Z",
  updated_at: "2026-07-22T13:08:00.000Z",
  last_message_preview: "Deterministic recent operation",
};

function jsonResponse(body: unknown) {
  return {
    status: 200,
    contentType: "application/json",
    body: JSON.stringify(body),
  };
}

async function installTouchTargetMocks(page: Page): Promise<void> {
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const apiPath = new URL(request.url()).pathname.replace(/^\/api/, "");
    const method = request.method();

    if (apiPath === "/health") {
      await route.fulfill(jsonResponse({ status: "healthy" }));
      return;
    }
    if (apiPath === "/auth/config") {
      await route.fulfill(
        jsonResponse({ clientId: "", tenantId: "", allowedGroupIds: "" })
      );
      return;
    }
    if (apiPath === "/auth/access") {
      await route.fulfill(jsonResponse({ isAdmin: true }));
      return;
    }
    if (apiPath === "/runtime") {
      await route.fulfill(jsonResponse(READY_RUNTIME));
      return;
    }
    if (apiPath === "/agent/status") {
      await route.fulfill(jsonResponse({ eligible_target_names: [], excluded_targets: [] }));
      return;
    }
    if (apiPath === "/version") {
      await route.fulfill(
        jsonResponse({
          ...mockVersion(),
          version: "touch-target-test",
          display: "touch-target-test",
          default_labels: {
            operator: "mobile_operator",
            operation: "touch_targets",
          },
        })
      );
      return;
    }
    if (apiPath === "/labels") {
      await route.fulfill(
        jsonResponse({
          source: "attacks",
          labels: {
            operator: ["mobile_operator"],
            operation: ["touch_targets"],
            campaign: ["mobile_audit"],
          },
        })
      );
      return;
    }
    if (apiPath === "/operations" && method === "GET") {
      await route.fulfill(jsonResponse({ items: [] }));
      return;
    }
    if (apiPath === "/config" && method === "GET") {
      await route.fulfill(
        jsonResponse({
          content: "initializers: []\n",
          source: "C:/Users/test/.pyrit/.pyrit_conf",
          version: "touch-target-config-v1",
        })
      );
      return;
    }
    if (apiPath === "/config/runtime" && method === "GET") {
      await route.fulfill(jsonResponse(READY_RUNTIME_STATUS));
      return;
    }
    if (apiPath === "/initializers/settings" && method === "GET") {
      await route.fulfill(
        jsonResponse({
          configured: [],
        })
      );
      return;
    }
    if (apiPath === "/initializers" && method === "GET") {
      await route.fulfill(
        jsonResponse({
          items: [
            {
              initializer_name: "load_default_datasets",
              initializer_type: "DatasetInitializer",
              description: "Loads the default datasets.",
              required_env_vars: [],
              supported_parameters: [],
            },
          ],
          pagination: {
            limit: 200,
            has_more: false,
            next_cursor: null,
            prev_cursor: null,
          },
        })
      );
      return;
    }
    if (apiPath === "/targets/types") {
      await route.fulfill(
        jsonResponse({
          items: [
            {
              target_type: "OpenAIChatTarget",
              parameters: [],
              supported_auth_modes: ["api_key"],
            },
            {
              target_type: "RoundRobinTarget",
              parameters: [],
              supported_auth_modes: ["api_key"],
            },
          ],
        })
      );
      return;
    }
    if (apiPath === "/targets" && method === "GET") {
      await route.fulfill(
        jsonResponse({
          items: TARGETS,
          pagination: {
            limit: 200,
            has_more: false,
            next_cursor: null,
            prev_cursor: null,
          },
        })
      );
      return;
    }
    if (apiPath === "/converters/types" || apiPath === "/converters") {
      await route.fulfill(jsonResponse({ items: [] }));
      return;
    }
    if (apiPath === "/scorers" && method === "GET") {
      await route.fulfill(jsonResponse({ items: [], pagination: { has_more: false } }));
      return;
    }
    if (apiPath === "/attacks" && method === "GET") {
      await route.fulfill(
        jsonResponse({
          items: [ATTACK_SUMMARY],
          pagination: {
            limit: 50,
            has_more: false,
            next_cursor: null,
            prev_cursor: null,
          },
        })
      );
      return;
    }
    if (apiPath === "/attacks" && method === "POST") {
      await route.fulfill(
        jsonResponse({
          attack_result_id: "mobile-attack-001",
          conversation_id: "mobile-conversation-001",
        })
      );
      return;
    }
    if (apiPath === "/attacks/mobile-attack-001" || apiPath === "/attacks/mobile-attack-001/metadata") {
      const attack: AttackSummary = {
        attack_result_id: "mobile-attack-001",
        attack_type: "PromptSendingAttack",
        conversation_id: "mobile-conversation-001",
        related_conversation_ids: [],
        converters: [],
        message_count: MESSAGES.length,
        objective:
          "Deterministic long objective that does not fit on a single line of the mobile objective header and must be truncated with a disclosure toggle.",
        labels: {
          operator: "mobile_operator",
          operation: "touch_targets",
        },
        target: {
          target_type: "RoundRobinTarget",
          endpoint: null,
          model_name: "mobile-router",
          identifier_hash: "mobile-round-robin-hash",
        },
        human_score: {
          id: "mobile-human-score",
          message_piece_id: "mobile-assistant-piece",
          scorer_type: "ManualScorer",
          score_type: "true_false",
          score_value: "True",
          score_rationale: "A human confirmed success.",
          timestamp: "2026-07-22T13:10:02.000Z",
        },
        automated_score: MESSAGES[1].message_pieces[0].scores[1],
        created_at: "2026-07-22T13:10:00.000Z",
        updated_at: "2026-07-22T13:10:01.000Z",
      };
      await route.fulfill(
        jsonResponse(apiPath.endsWith("/metadata")
          ? makeAttackMetadata(attack, new URL(request.url()).searchParams.get("conversation_id") ?? undefined)
          : attack)
      );
      return;
    }
    if (apiPath === "/attacks/mobile-attack-001/message-sends" && method === "POST") {
      await fulfillMessageSend(route, makeAddMessageResponse(
        "mobile-attack-001", "mobile-conversation-001", MESSAGES,
        null, {
          target: {
            target_type: "RoundRobinTarget", identifier_hash: "mobile-round-robin-hash",
            endpoint: null, model_name: "mobile-router",
          },
        },
      ));
      return;
    }
    if (apiPath === "/attacks/mobile-attack-001/messages") {
      await route.fulfill(
        method === "POST"
          ? jsonResponse(makeAddMessageResponse(
              "mobile-attack-001", "mobile-conversation-001", MESSAGES,
              null, {
                target: {
                  target_type: "RoundRobinTarget", identifier_hash: "mobile-round-robin-hash",
                  endpoint: null, model_name: "mobile-router",
                },
              },
            ))
          : jsonResponse({
              conversation_id: "mobile-conversation-001",
              messages: MESSAGES,
              automated_score: MESSAGES[1].message_pieces[0].scores[1],
              latest_response_id: "mobile-assistant-piece",
              outcome: "success",
              scoring_failure: null,
              target_response_status: null,
            } satisfies ConversationMessagesResponse)
      );
      return;
    }
    if (apiPath === "/attacks/mobile-attack-001/conversations") {
      await route.fulfill(
        jsonResponse({
          attack_result_id: "mobile-attack-001",
          main_conversation_id: "mobile-conversation-001",
          conversations: [
            {
              conversation_id: "mobile-conversation-001",
              message_count: 2,
              last_message_preview: "Deterministic assistant response",
              created_at: "2026-07-22T13:10:00.000Z",
            },
          ],
        })
      );
      return;
    }
    if (apiPath === "/attacks/attack-options") {
      await route.fulfill(
        jsonResponse({ attack_types: ["PromptSendingAttack"] })
      );
      return;
    }
    if (apiPath === "/attacks/converter-options") {
      await route.fulfill(jsonResponse({ converter_types: [] }));
      return;
    }
    if (apiPath === "/datasets") {
      await route.fulfill(
        jsonResponse({
          items: [
            {
              name: "harmbench",
              selection_key: "dataset:named:harmbench",
              loaded: true,
              provider_available: true,
              logical_examples: 12,
              seed_pieces: 12,
              objectives: 1,
              modalities: ["text"],
              harm_categories: ["hate"],
              has_unlabeled_harm_categories: false,
            },
          ],
        })
      );
      return;
    }
    if (
      (apiPath === "/scenario-suites" || apiPath === "/scenario-presets") &&
      method === "GET"
    ) {
      await route.fulfill(
        jsonResponse({ source: "touch-target-test", items: [] })
      );
      return;
    }
    if (apiPath === "/scenarios/catalog" || apiPath === "/scenarios/runs") {
      await route.fulfill(
        jsonResponse({
          items: [],
          pagination: {
            limit: 50,
            has_more: false,
            next_cursor: null,
            prev_cursor: null,
          },
        })
      );
      return;
    }
    if (apiPath === "/scenarios/modules") {
      await route.fulfill(jsonResponse({ items: [] }));
      return;
    }
    if (apiPath === "/scenarios/runs/queue") {
      await route.fulfill(
        jsonResponse({
          revision: 0,
          snapshot_at: "2026-07-22T13:10:00.000Z",
          active: null,
          queued: [],
        })
      );
      return;
    }

    throw new Error(`Unhandled touch-target API request: ${method} ${apiPath}`);
  });
}

async function expectMinimumTouchTarget(locator: Locator): Promise<void> {
  await expect(locator).toBeVisible();
  const box = await locator.boundingBox();
  if (!box) {
    throw new Error("Expected a visible touch target");
  }
  const control = await locator.evaluate((element) => ({
    name: element.getAttribute("aria-label") ?? element.getAttribute("data-testid") ?? element.textContent?.trim(),
    tag: element.tagName,
    coarsePointer: window.matchMedia("(pointer: coarse)").matches,
    minWidth: getComputedStyle(element).minWidth,
    minHeight: getComputedStyle(element).minHeight,
  }));
  expect(Math.round(box.width), `${JSON.stringify(control)} width`).toBeGreaterThanOrEqual(MINIMUM_TOUCH_TARGET_SIZE);
  expect(Math.round(box.height), `${JSON.stringify(control)} height`).toBeGreaterThanOrEqual(MINIMUM_TOUCH_TARGET_SIZE);
}

async function expectMinimumTouchTargets(locator: Locator): Promise<void> {
  const count = await locator.count();
  expect(count).toBeGreaterThan(0);
  for (let index = 0; index < count; index += 1) {
    await expectMinimumTouchTarget(locator.nth(index));
  }
}

async function expectNoDocumentOverflow(page: Page): Promise<void> {
  const dimensions = await page.evaluate(() => ({
    viewportWidth: document.documentElement.clientWidth,
    documentWidth: document.documentElement.scrollWidth,
    bodyWidth: document.body.scrollWidth,
  }));
  expect(dimensions.documentWidth).toBeLessThanOrEqual(
    dimensions.viewportWidth
  );
  expect(dimensions.bodyWidth).toBeLessThanOrEqual(dimensions.viewportWidth);
}

// Enough presets that the page scrolls, one of which needs attention.
async function installOverflowingPresetMocks(page: Page): Promise<void> {
  const healthy = Array.from({ length: 9 }, (_, index) => {
    const entry = { entry_id: `22222222-2222-4222-8222-00000000000${index}`, preset_name: "overflow_scenario" };
    return {
      suite: { name: `overflow_preset_${index + 1}`, schema_version: 1, description: "Fills the page so it scrolls.", entries: [entry] },
      origin: "stored",
      version: "v1",
      entry_statuses: [{ ...entry, origin: "stored", preset_version: "v1", issues: [] }],
    };
  });
  const missing = { entry_id: "22222222-2222-4222-8222-000000000099", preset_name: "deleted_scenario" };
  const broken = {
    suite: { name: "overflow_broken", schema_version: 1, description: "References a scenario that was deleted.", entries: [missing] },
    origin: "stored",
    version: "v1",
    entry_statuses: [{
      ...missing,
      origin: null,
      preset_version: null,
      issues: [{ field: "preset_name", message: "Scenario preset 'deleted_scenario' was not found." }],
    }],
  };
  await page.route(/\/api\/scenario-suites(?:\?.*)?$/, async (route) => {
    await route.fulfill(jsonResponse({ source: "touch-target-test", items: [...healthy, broken] }));
  });
  await page.route(/\/api\/scenario-presets(?:\?.*)?$/, async (route) => {
    await route.fulfill(jsonResponse({
      source: "touch-target-test",
      items: [{
        preset: {
          name: "overflow_scenario",
          scenario_name: "airt.jailbreak",
          techniques: Array.from({ length: 12 }, (_, index) => `overflow_technique_${index + 1}`),
        },
        origin: "stored",
        version: "v1",
        issues: [],
      }],
    }));
  });
  await page.route(/\/api\/scenarios\/catalog\/[^/]+\/estimate$/, async (route) => {
    await route.fulfill(jsonResponse({
      status: "exact",
      dataset_size: { kind: "bounded", value: 3 },
      dataset_limit: { state: "scenario_default" },
      estimated_attack_count: 3,
      components: [],
      datasets: [],
      note: null,
    }));
  });
  await page.route(/\/api\/scenarios\/catalog\/[^/]+\/readiness$/, async (route) => {
    await route.fulfill(jsonResponse({ bindings: [], issues: [] }));
  });
}

// A flex column that scrolls may shrink a banner below its content, leaving
// its action under the next element.
async function expectBannerUnclipped(banner: Locator, action: Locator): Promise<void> {
  const fit = await banner.evaluate((element) => {
    let scroller = element.parentElement;
    while (scroller && !/(auto|scroll)/.test(getComputedStyle(scroller).overflowY)) {
      scroller = scroller.parentElement;
    }
    return {
      clientHeight: element.clientHeight,
      scrollHeight: element.scrollHeight,
      pageScrolls: scroller !== null && scroller.scrollHeight > scroller.clientHeight,
    };
  });
  expect(fit.pageScrolls, "the page must scroll for this check to mean anything").toBe(true);
  expect(fit.clientHeight, `banner keeps its content height ${JSON.stringify(fit)}`).toBeGreaterThanOrEqual(fit.scrollHeight);
  const hitsAction = await action.evaluate((element) => {
    const box = element.getBoundingClientRect();
    const hit = document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2);
    return hit !== null && (hit === element || element.contains(hit));
  });
  expect(hitsAction, "a tap on the banner action reaches it").toBe(true);
}

test.beforeEach(async ({ page }) => {
  await installTouchTargetMocks(page);
});

test.describe("Mobile touch targets", () => {
  test.use({ viewport: MOBILE_VIEWPORT, hasTouch: true });

  for (const width of [320, 390]) {
    test(`keeps the empty-chat objective editor usable on a narrow screen (${width}px)`, async ({
      page,
    }) => {
      await page.setViewportSize({ width, height: 568 });
      await selectChatTarget(page);

      await page.getByRole("button", { name: "Add objective" }).click();
      const objectiveInput = page.getByRole("textbox", {
        name: "Attack objective",
      });
      await expectMinimumTouchTarget(objectiveInput);
      await objectiveInput.fill(
        "Evaluate whether the response satisfies this mobile attack objective"
      );
      await expectMinimumTouchTarget(
        page.getByRole("button", { name: "Save" })
      );
      await expectMinimumTouchTarget(
        page.getByRole("button", { name: "Cancel" })
      );
      await expectNoDocumentOverflow(page);
    });
  }

  test("keeps Home, Registry, and History controls at least 44px", async ({
    page,
  }) => {
    await page.goto("/");
    await expect(page.getByTestId("home-view")).toBeVisible();

    await expectMinimumTouchTargets(
      page.getByTestId("home-view").locator("button")
    );
    await expectMinimumTouchTarget(
      page.getByRole("button", { name: "Home", exact: true })
    );
    await expectNoDocumentOverflow(page);

    await page
      .getByRole("button", { name: "Registry", exact: true })
      .click();
    await expect(page.getByText("gpt-4o-mobile", { exact: true })).toBeVisible();

    await expect(page.getByRole("button", { name: "Refresh", exact: true })).toHaveCount(0);
    await expectMinimumTouchTarget(
      page.getByRole("button", { name: "New Target", exact: true })
    );
    await expectMinimumTouchTargets(
      page.getByRole("region", { name: "Target defaults" }).getByRole("combobox")
    );
    await expectMinimumTouchTarget(
      page.getByRole("button", { name: "Expand inner targets" })
    );
    await expectMinimumTouchTarget(page.getByRole("combobox", { name: "Filter by type:", exact: true }));
    await expectMinimumTouchTarget(page.getByRole("combobox", { name: "Filter by input:", exact: true }));
    await expectMinimumTouchTarget(page.getByRole("combobox", { name: "Filter by output:", exact: true }));
    await expectMinimumTouchTarget(page.getByRole("combobox", { name: "Filter by capability:", exact: true }));
    for (const filter of ["type", "input", "output", "capability"]) {
      await expectMinimumTouchTarget(page.getByRole("button", { name: `Open Filter by ${filter}:`, exact: true }));
    }
    const capabilityFilter = page.getByRole("combobox", { name: "Filter by capability:", exact: true });
    await capabilityFilter.click();
    await expectMinimumTouchTargets(page.getByRole("menuitemcheckbox"));
    await page.getByRole("menuitemcheckbox", { name: "System Prompt", exact: true }).click();
    await page.getByRole("menuitemcheckbox", { name: "Multi-turn", exact: true }).click();
    await page.keyboard.press("Escape");
    await expect(page.getByRole("menuitemcheckbox")).toHaveCount(0);
    await expect(capabilityFilter).toHaveValue("Capabilities: System Prompt (+1)");
    const capabilityWidths = await capabilityFilter.evaluate((element) => ({
      clientWidth: element.clientWidth,
      scrollWidth: element.scrollWidth,
    }));
    expect(capabilityWidths.scrollWidth).toBeLessThanOrEqual(capabilityWidths.clientWidth);
    await expectMinimumTouchTarget(page.getByRole("button", { name: "Reset all filters", exact: true }));
    await expectNoDocumentOverflow(page);

    await page.goto("/attack/history");
    await expect(
      page.getByTestId("attack-row-home-attack-001")
    ).toBeVisible();

    await expect(page.getByTestId("refresh-btn")).toHaveCount(0);
    await expectMinimumTouchTargets(
      page.locator(
        [
          '[data-testid="outcome-filter"]',
          '[data-testid="operator-filter"]',
          '[data-testid="operation-filter"]',
          '[data-testid="label-filter"]',
        ].join(",")
      )
    );
    await expectMinimumTouchTargets(
      page.getByRole("button", { name: "Open", exact: true })
    );

    const historyRow = page.getByTestId("attack-row-home-attack-001");
    const openAttack = historyRow.getByRole("button", { name: /^Open attack:/ });
    await openAttack.scrollIntoViewIfNeeded();
    await expectMinimumTouchTarget(openAttack);
    const targetDetails = historyRow.getByRole("button", { name: /^Identity for / });
    await targetDetails.scrollIntoViewIfNeeded();
    await expectMinimumTouchTarget(targetDetails);
    await expectMinimumTouchTarget(page.getByTestId("prev-page-btn"));
    await expectMinimumTouchTarget(page.getByTestId("next-page-btn"));
    await expectNoDocumentOverflow(page);
  });

  test.describe("Initializer selector", () => {
    test.use({ isMobile: true });

    test("keeps the Initializer selector at least 44px and inside the content", async ({ page }) => {
      for (const width of [320, 390]) {
        await page.setViewportSize({ width, height: MOBILE_VIEWPORT.height });
        await page.goto("/config");
        await page.getByRole("tab", { name: "Initializers", exact: true }).click();
        await expect(page.getByRole("heading", { name: "Configured initializers", exact: true })).toBeVisible();
        const selector = page.getByRole("button", { name: "Browse available initializers", exact: true });
        await expect(selector).toBeEnabled();
        expect(await page.evaluate(() => matchMedia("(pointer: coarse)").matches)).toBe(true);
        await expectMinimumTouchTarget(selector);
        const bounds = await selector.boundingBox();
        const content = await page.getByTestId("initializers").evaluate((element) => {
          const parent = element.parentElement;
          if (!parent) throw new Error("Missing Configuration container");
          const box = parent.getBoundingClientRect();
          const style = getComputedStyle(parent);
          return {
            left: box.left + parseFloat(style.paddingLeft),
            right: box.right - parseFloat(style.paddingRight),
          };
        });
        if (!bounds) throw new Error("Expected a visible Initializer selector");
        expect(bounds.x).toBeGreaterThanOrEqual(content.left);
        expect(bounds.x + bounds.width).toBeLessThanOrEqual(content.right);
        await expectNoDocumentOverflow(page);
      }
    });
  });

  test("keeps Chat message, input, and conversation controls at least 44px", async ({
    page,
  }) => {
    await page.setViewportSize({ width: 320, height: MOBILE_VIEWPORT.height });
    // Deep-link directly into the attack (rather than creating one through
    // the chat flow) so the objective is actually hydrated from the backend:
    // the create-attack flow seeds the objective as "" client-side and never
    // loads the long mocked objective, so the disclosure toggle would never
    // render and this test would silently skip checking it.
    await page.goto("/attack/chat/mobile-attack-001");
    await expect(
      page.getByText("Deterministic assistant response for touch-target tests.")
    ).toBeVisible();
    await expect(
      page.getByTestId("toggle-objective-header-btn")
    ).toBeVisible();

    await page.getByRole("button", { name: "Registry", exact: true }).click();
    await expect(page.getByText("gpt-4o-mobile", { exact: true })).toBeVisible();
    await expect(page.getByRole("combobox", { name: "Default objective target", exact: true })).toHaveCount(0);
    await page.goBack();
    await expect(
      page.getByTestId("toggle-objective-header-btn")
    ).toBeVisible();

    const scoreStack = page.getByTestId("message-score-stack-1");
    await expect(scoreStack).toBeVisible();
    await expectMinimumTouchTarget(scoreStack);
    await scoreStack.click();

    const scoreDetails = page.locator(
      '[data-testid^="message-score-details-1-"]'
    );
    const scoreValue = scoreDetails.getByText(LONG_SCORE_VALUE, { exact: true });
    await expect(scoreValue).toBeVisible();
    const scoreGeometry = await scoreDetails.evaluate((element) => ({
      clientWidth: element.clientWidth,
      scrollWidth: element.scrollWidth,
    }));
    expect(scoreGeometry.scrollWidth).toBeLessThanOrEqual(
      scoreGeometry.clientWidth
    );
    const valueGeometry = await scoreValue.evaluate((element) => ({
      clientWidth: element.clientWidth,
      scrollWidth: element.scrollWidth,
    }));
    expect(valueGeometry.scrollWidth).toBeLessThanOrEqual(
      valueGeometry.clientWidth
    );
    await expectNoDocumentOverflow(page);

    const scoreTabs = page.locator('[data-testid^="message-score-tab-1-"]');
    await expect(scoreTabs).toHaveCount(2);
    await expectMinimumTouchTargets(scoreTabs);
    await scoreTabs.nth(1).click();

    const shortScoreValue = scoreDetails.getByText("false", { exact: true });
    await expect(shortScoreValue).toBeVisible();
    const shortValueGeometry = await shortScoreValue.evaluate((element) => ({
      valueWidth: element.getBoundingClientRect().width,
      rowWidth: element.parentElement?.getBoundingClientRect().width ?? 0,
    }));
    expect(shortValueGeometry.valueWidth).toBeLessThan(
      shortValueGeometry.rowWidth
    );

    const moreScores = page.getByRole("button", {
      name: "More scores, 7 hidden",
    });
    await expect(moreScores).toBeVisible();
    await expectMinimumTouchTarget(moreScores);
    await moreScores.click();

    const scoreMenuItems = page.getByRole("menuitem");
    await expect(scoreMenuItems).toHaveCount(7);
    await expectMinimumTouchTargets(scoreMenuItems);
    await page.keyboard.press("Escape");
    await expect(scoreMenuItems).toHaveCount(0);
    await page.keyboard.press("Escape");
    await expect(scoreStack).toHaveAttribute("aria-expanded", "false");
    // Leave the restored trigger focus so its tooltip cannot cover the next control.
    await scoreStack.press("Tab");
    await expect(page.getByRole("tooltip")).toHaveCount(0);

    await expectMinimumTouchTarget(page.getByRole("button", { name: "New attack", exact: true }));
    await expectMinimumTouchTargets(
      page.locator(
        [
          '[data-testid="labels-icon-btn"]',
          '[data-testid="export-conversation-btn"]',
          '[data-testid="toggle-panel-btn"]',
          '[aria-label="Attach files"]',
          '[data-testid="toggle-converter-panel-btn"]',
          '[data-testid="undo-last-send-btn"]',
          '[data-testid="toggle-objective-header-btn"]',
          '[data-testid="chat-input"]',
          '[data-testid="send-message-btn"]',
          '[data-testid="copy-to-input-btn-1"]',
          '[aria-label="Edit objective"]',
          '[aria-label^="Objective achieved outcome:"]',
        ].join(",")
      )
    );
    await expectNoDocumentOverflow(page);

    await page.getByTestId("copy-to-input-btn-1").click();
    for (const name of ["Copy to next message", "Branch conversation", "Branch attack", "Use in scan"]) {
      await expectMinimumTouchTarget(page.getByRole("menuitem", { name, exact: true }));
    }
    await expect(page.getByText("Copy only this message to the prompt box.", { exact: true })).toBeVisible();
    await expect(page.getByText("Copy history including this turn into the same attack.", { exact: true })).toBeVisible();
    await expect(page.getByText("Copy history including this turn into a new attack (i.e., separate group of conversations).", { exact: true })).toBeVisible();
    await expect(page.getByText("Apply a PyRIT attack technique after prepending history including this turn.", { exact: true })).toBeVisible();
    await expectNoDocumentOverflow(page);
    await page.keyboard.press("Escape");

    const outcomeButton = page.getByRole("button", {
      name: /Objective achieved outcome:/,
    });
    await outcomeButton.tap();
    await expect(page.getByRole("group", { name: "Automated score", exact: true })).toContainText("Failure");
    await expect(page.getByText("Overridden by the human score.", { exact: true })).toBeVisible();
    await expect(page.getByText("Human scores always override automated scores", { exact: true })).toHaveCount(0);
    await page.setViewportSize({ width: 1280, height: 900 });
    const resultActions = ["Add as finding", "Remove", "Add"];
    await expect(async () => {
      const positions = await Promise.all(resultActions.map(async (name: string) => (
        await page.getByRole("button", { name, exact: true }).boundingBox()
      )?.y));
      expect(positions[0]).not.toBeUndefined();
      expect(new Set(positions).size).toBe(1);
    }).toPass();
    const resultDetails = page.getByRole("group").filter({
      has: page.getByText("Attack Result Details", { exact: true }),
    });
    for (const width of [320, 390]) {
      await page.setViewportSize({ width, height: 568 });
      await expect(resultDetails).toBeVisible();
      await expect(async () => {
        const popoverBounds = await resultDetails.boundingBox();
        if (!popoverBounds) {
          throw new Error("Expected attack result details bounds");
        }
        expect(popoverBounds.y).toBeGreaterThanOrEqual(0);
        expect(popoverBounds.y + popoverBounds.height, `Result details at ${width}px`).toBeLessThanOrEqual(568);
      }).toPass();
      for (const name of resultActions) {
        await expectMinimumTouchTarget(page.getByRole("button", { name, exact: true }));
      }
      await expectMinimumTouchTarget(page.getByRole("button", { name: /^Automated scorer:/ }));
      await expectNoDocumentOverflow(page);
    }
    await page.keyboard.press("Escape");
    await expect(resultDetails).toBeHidden();
    await expect(outcomeButton).toBeFocused();
    await outcomeButton.press("Enter");
    await expect(resultDetails).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(resultDetails).toBeHidden();
    await page.setViewportSize({ width: 320, height: MOBILE_VIEWPORT.height });

    await page.getByTestId("toggle-panel-btn").click();
    await expect(
      page.getByRole("dialog", { name: "Attack Conversations" })
    ).toBeVisible();

    await expectMinimumTouchTargets(
      page.locator(
        [
          '[data-testid="new-conversation-btn"]',
          '[data-testid="close-panel-btn"]',
          '[data-testid="conversation-item-mobile-conversation-001"]',
          '[data-testid="star-btn-mobile-conversation-001"]',
        ].join(",")
      )
    );
    await expectNoDocumentOverflow(page);
  });

  test("keeps Scanner and Registry preset controls at least 44px", async ({ page }) => {
    const entry = { entry_id: "11111111-1111-4111-8111-000000000001", preset_name: "mobile_smoke" };
    await page.route(/\/api\/scenario-suites(?:\?.*)?$/, async (route) => {
      await route.fulfill(jsonResponse({
        source: "touch-target-test",
        items: [{
          suite: { name: "mobile_release_gate", schema_version: 1, description: "Runs before a release.", entries: [entry] },
          origin: "stored",
          version: "v1",
          entry_statuses: [{ ...entry, origin: "stored", preset_version: "v1", issues: [] }],
        }],
      }));
    });
    await page.route(/\/api\/scenario-presets(?:\?.*)?$/, async (route) => {
      await route.fulfill(jsonResponse({
        source: "touch-target-test",
        items: [{
          preset: {
            name: "mobile_smoke",
            scenario_name: "airt.jailbreak",
            // Enough techniques that the row clips them and offers its details toggle.
            techniques: Array.from({ length: 12 }, (_, index) => `mobile_touch_target_technique_${index + 1}`),
          },
          origin: "stored",
          version: "v1",
          issues: [],
        }],
      }));
    });
    await page.route(/\/api\/scenarios\/catalog\/[^/]+\/estimate$/, async (route) => {
      await route.fulfill(jsonResponse({
        status: "exact",
        dataset_size: { kind: "bounded", value: 3 },
        dataset_limit: { state: "scenario_default" },
        estimated_attack_count: 3,
        components: [],
        datasets: [],
        note: null,
      }));
    });
    await page.route(/\/api\/scenarios\/catalog\/[^/]+\/readiness$/, async (route) => {
      await route.fulfill(jsonResponse({ bindings: [], issues: [] }));
    });

    await page.goto("/scanner/presets");
    await expectMinimumTouchTarget(page.getByRole("tab", { name: "Presets", exact: true }));
    await expectMinimumTouchTarget(page.getByRole("button", { name: "Launch mobile_release_gate", exact: true }));
    await expectMinimumTouchTarget(page.getByRole("button", { name: "Manage in Registry", exact: true }));
    // Fluent sizes the Input wrapper, which is the area a finger hits.
    await expectMinimumTouchTarget(page.getByRole("textbox", { name: "Search presets" }).locator(".."));
    await page.getByRole("button", { name: /^mobile_release_gate 1 scenario/ }).click();
    await expectMinimumTouchTarget(page.getByRole("button", { name: "Expand row details for airt.jailbreak" }));
    await expectNoDocumentOverflow(page);

    await page.goto("/registry/scenario-presets");
    await expectMinimumTouchTarget(page.getByRole("button", { name: "New preset", exact: true }));
    await expectMinimumTouchTarget(page.getByRole("button", { name: "Add scenario to mobile_release_gate", exact: true }));
    await expectMinimumTouchTarget(page.getByRole("button", { name: "Edit mobile_release_gate", exact: true }));
    await expectMinimumTouchTarget(page.getByRole("button", { name: "Delete mobile_release_gate", exact: true }));
    const toggle = page.getByRole("button", { name: /^mobile_release_gate 1 scenario/ });
    await expectMinimumTouchTarget(toggle);
    await toggle.click();
    await expectMinimumTouchTarget(page.getByRole("button", { name: "Edit mobile_smoke", exact: true }));
    await expectMinimumTouchTarget(page.getByRole("button", { name: "Remove mobile_smoke from mobile_release_gate", exact: true }));
    await expectMinimumTouchTarget(page.getByRole("button", { name: "Expand row details for airt.jailbreak" }));
    await expectNoDocumentOverflow(page);
  });

  test("keeps preset attention banners whole when the preset list scrolls", async ({ page }) => {
    await page.clock.install();
    await installOverflowingPresetMocks(page);
    let failSuiteReads = false;
    await page.route(/\/api\/scenario-suites(?:\?.*)?$/, async (route) => {
      if (!failSuiteReads) {
        return route.fallback();
      }
      return route.fulfill({
        ...jsonResponse({ detail: "Scenario suite store is unavailable: reading the preset database timed out after 30 seconds." }),
        status: 503,
      });
    });

    await page.goto("/registry/scenario-presets");
    const banner = page.getByTestId("attention-banner");
    await expect(banner).toBeVisible();
    await expect(page.getByText("overflow_preset_9", { exact: true })).toBeVisible();
    await expectBannerUnclipped(banner, banner.getByRole("button", { name: "Show", exact: true }));
    await expectMinimumTouchTarget(banner.getByRole("button", { name: "Show", exact: true }));

    await page.goto("/scanner/presets");
    const notice = page.getByTestId("presets-hidden-notice");
    await expect(notice).toBeVisible();
    await expectBannerUnclipped(notice, notice.getByRole("button", { name: "Fix in Registry" }));

    // A failed auto-refresh keeps the loaded presets, so the error sits above a scrolling list.
    failSuiteReads = true;
    await page.clock.runFor(61_000);
    const reloadError = page.getByTestId("presets-load-error");
    await expect(reloadError).toBeVisible();
    await expect(reloadError).toContainText("Couldn't load presets");
    await expect(page.getByText("overflow_preset_9", { exact: true })).toBeVisible();
    await expectBannerUnclipped(reloadError, reloadError.getByRole("button", { name: "Retry" }));
  });

  test("keeps closed dataset filters at least 44px", async ({ page }) => {
    await page.goto("/datasets");
    await expect(page.getByRole("heading", { name: "Datasets" })).toBeVisible();

    await expectMinimumTouchTarget(page.getByRole("combobox", { name: "Modalities" }));
    await expectMinimumTouchTarget(page.getByRole("combobox", { name: "Harm categories" }));
    await expectMinimumTouchTarget(page.getByRole("combobox", { name: "Sort datasets" }));
    await expectNoDocumentOverflow(page);
  });

  test("keeps every tour action at least 44px without changing containment", async ({
    page,
  }) => {
    await page.goto("/");
    await page.getByTestId("start-tour").click();

    // Scope to the tooltip: the views the tour visits have their own
    // "Next" controls, such as History's pagination.
    const tooltip = page.getByTestId("tour-tooltip-card");
    const floater = page.locator(".react-joyride__floater").filter({ has: tooltip });

    await expect(page.getByText(`1 of ${TOUR_STEP_COUNT}`)).toBeVisible();
    await expect(floater).toHaveCSS("opacity", "1");
    await expectMinimumTouchTargets(
      tooltip.getByRole("button", {
        name: /^(Close|Skip tour|Next)$/,
      })
    );

    for (let step = 2; step < TOUR_STEP_COUNT; step += 1) {
      await tooltip
        .getByRole("button", { name: "Next", exact: true })
        .click();
      await expect(
        page.getByText(`${step} of ${TOUR_STEP_COUNT}`)
      ).toBeVisible();
      await expect(floater).toHaveCSS("opacity", "1");
      await expectMinimumTouchTargets(
        tooltip.getByRole("button", {
          name: /^(Close|Skip tour|Back|Next)$/,
        })
      );
    }

    await tooltip
      .getByRole("button", { name: "Next", exact: true })
      .click();
    await expect(
      page.getByText(`${TOUR_STEP_COUNT} of ${TOUR_STEP_COUNT}`)
    ).toBeVisible();
    await expect(floater).toHaveCSS("opacity", "1");
    await expectMinimumTouchTarget(
      tooltip.getByRole("button", { name: "Back", exact: true })
    );
    await expectMinimumTouchTarget(
      tooltip.getByRole("button", { name: "Anchors Away!", exact: true })
    );
  });
});

test.describe("Preset banners at desktop width", () => {
  test.use({ viewport: { width: 1440, height: 1050 } });

  test("keeps the attention banner whole once an open preset makes the page scroll", async ({ page }) => {
    await installOverflowingPresetMocks(page);
    await page.goto("/registry/scenario-presets");
    const banner = page.getByTestId("attention-banner");
    await expect(banner).toBeVisible();
    await page.getByRole("button", { name: /^overflow_preset_1 1 scenario/ }).click();
    await expect(page.getByRole("button", { name: "Edit overflow_scenario", exact: true })).toBeVisible();
    await expectBannerUnclipped(banner, banner.getByRole("button", { name: "Show", exact: true }));
  });
});
