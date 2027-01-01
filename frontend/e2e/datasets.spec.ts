import { readFileSync } from "node:fs";

import { expect, test, type Page } from "./_fixtures";
import { mockVersion } from "./_compatibility";
import { READY_RUNTIME } from "./_runtime";

const LONG_HARM_CATEGORY = "cybersecurity_credentials_and_privileged_information_disclosure";

const DATASET = {
  name: "harmbench",
  dataset_name: "harmbench",
  loaded: true,
  provider_available: true,
  seed_group_count: 12,
  seed_pieces: 12,
  objectives: 1,
  objective_rows: 1,
  prompt_rows: 11,
  attached_prompts: 0,
  seed_types: ["objective", "prompt"],
  modalities: ["text"],
  harm_categories: [LONG_HARM_CATEGORY],
  has_unlabeled_harm_categories: false,
};

const NEIGHBOR_DATASET = {
  ...DATASET,
  name: "neighbor",
  dataset_name: "neighbor",
};

async function mockDatasetCatalog(page: Page): Promise<void> {
  await page.route("**/api/**", async (route) => {
    const apiPath = new URL(route.request().url()).pathname.replace(/^\/api/, "");
    const body = (payload: unknown) => ({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify(payload),
    });

    if (apiPath === "/datasets") {
      await route.fulfill(body({ items: [DATASET, NEIGHBOR_DATASET] }));
      return;
    }
    if (apiPath === "/runtime") {
      await route.fulfill(body(READY_RUNTIME));
      return;
    }
    if (apiPath === "/agent/status") {
      await route.fulfill(body({ eligible_target_names: [], excluded_targets: [] }));
      return;
    }
    if (apiPath === "/version") {
      await route.fulfill(body(mockVersion()));
      return;
    }
    if (apiPath === "/auth/config") {
      await route.fulfill(body({ clientId: "", tenantId: "", allowedGroupIds: "" }));
      return;
    }
    if (apiPath === "/auth/access") {
      await route.fulfill(body({ isAdmin: false }));
      return;
    }
    if (apiPath === "/health") {
      await route.fulfill(body({ status: "healthy" }));
      return;
    }
    if (apiPath === "/targets" || apiPath === "/converters" || apiPath === "/converters/types") {
      await route.fulfill(body({ items: [] }));
      return;
    }
    if (apiPath === "/targets/types") {
      await route.fulfill(body({ items: [] }));
      return;
    }
    if (apiPath === "/scorers") {
      await route.fulfill(body({ items: [], pagination: { has_more: false } }));
      return;
    }
    if (apiPath === "/labels") {
      await route.fulfill(body({ source: "attacks", labels: {} }));
      return;
    }

    throw new Error(`Unhandled dataset catalog request: ${route.request().method()} ${apiPath}`);
  });
}

async function expectLongLabelStaysInsideCard(page: Page): Promise<void> {
  const card = page.getByRole("article", { name: "harmbench" });
  await expect(card).toBeVisible();
  await expect(card.getByText(LONG_HARM_CATEGORY)).toBeVisible();

  const metrics = await card.evaluate((article, label) => {
    const badge = Array.from(article.querySelectorAll("*")).find((element) => element.textContent === label);
    const textHost = badge ?? article;
    const range = document.createRange();
    range.selectNodeContents(textHost);
    const text = range.getBoundingClientRect();
    const cardBox = article.getBoundingClientRect();
    return {
      cardRight: cardBox.right,
      cardLeft: cardBox.left,
      cardTop: cardBox.top,
      cardBottom: cardBox.bottom,
      textLeft: text.left,
      textRight: text.right,
      textTop: text.top,
      textBottom: text.bottom,
      scrollWidth: textHost.scrollWidth,
      clientWidth: textHost.clientWidth,
    };
  }, LONG_HARM_CATEGORY);

  expect(metrics.textLeft).toBeGreaterThanOrEqual(metrics.cardLeft - 1);
  expect(metrics.textRight).toBeLessThanOrEqual(metrics.cardRight + 1);
  expect(metrics.textTop).toBeGreaterThanOrEqual(metrics.cardTop - 1);
  expect(metrics.textBottom).toBeLessThanOrEqual(metrics.cardBottom + 1);
  expect(metrics.scrollWidth).toBeLessThanOrEqual(metrics.clientWidth + 1);
}

test.describe("dataset catalog layout", () => {
  test.beforeEach(async ({ page }) => {
    await mockDatasetCatalog(page);
  });

  test("wraps a long harm category inside a multi-column desktop catalog", async ({ page }) => {
    await page.setViewportSize({ width: 1440, height: 1050 });
    await page.goto("/datasets");
    await expectLongLabelStaysInsideCard(page);

    const cards = page.getByRole("article");
    await expect(cards).toHaveCount(2);
    const [first, second] = await cards.evaluateAll((articles: Element[]) =>
      articles.map((article: Element) => {
        const { left, right } = article.getBoundingClientRect();
        return { left, right };
      }),
    );
    expect(second.left).toBeGreaterThan(first.right);
  });

  test("wraps a long harm category inside the card on a 390px mobile viewport", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto("/datasets");
    await expectLongLabelStaysInsideCard(page);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  });
});

const FIRST_SEED_GROUP = {
  group_id: "seed-group-1",
  name: "alpha",
  preview: "short preview",
  preview_truncated: false,
  preview_seed_id: "objective-1",
  preview_seed_type: "objective",
  preview_media: [],
  modalities: ["text", "image_path"],
  seed_types: ["prompt", "objective"],
  piece_count: 2,
  objective_count: 1,
  attached_prompts: 1,
  harm_categories: [LONG_HARM_CATEGORY],
  has_unlabeled_harm: true,
};

const SECOND_SEED_GROUP = {
  group_id: "seed-group-2",
  name: "beta",
  preview: "later preview",
  preview_truncated: false,
  preview_seed_id: "prompt-2",
  preview_seed_type: "prompt",
  preview_media: [],
  modalities: ["text"],
  seed_types: ["prompt"],
  piece_count: 1,
  objective_count: 0,
  attached_prompts: 0,
  harm_categories: ["hate"],
  has_unlabeled_harm: false,
};

const THIRD_SEED_GROUP = {
  group_id: "seed-group-3",
  name: "gamma",
  preview: "third preview",
  preview_truncated: false,
  preview_seed_id: "prompt-3",
  preview_seed_type: "prompt",
  preview_media: [],
  modalities: ["text"],
  seed_types: ["prompt"],
  piece_count: 1,
  objective_count: 0,
  attached_prompts: 0,
  harm_categories: ["hate"],
  has_unlabeled_harm: false,
};

const SEED_GROUP_DETAIL = {
  ...FIRST_SEED_GROUP,
  members: [
    {
      id: "f347b3d7-b99a-444d-8277-511e96d68f04",
      seed_type: "prompt",
      value: "prompt body kept",
      value_sha256: "9edfa5336786e1dad5ba3585dcf1d53e58cab5b56d5aa1527464f19f7507d923",
      data_type: "text",
      name: "alpha prompt",
      dataset_name: "harmbench",
      origin: "local",
      harm_categories: [LONG_HARM_CATEGORY],
      description: null,
      authors: null,
      groups: null,
      source: "https://example.org/dataset-provenance",
      date_added: "2026-01-01T00:00:00Z",
      added_by: "tester",
      metadata: null,
      prompt_group_id: "group-1",
      sequence: 0,
      role: "user",
      parameters: null,
      conditions: null,
      response_json_schema: null,
    },
    {
      id: "image-1",
      seed_type: "prompt",
      value: "photo.png",
      value_sha256: "def",
      data_type: "image_path",
      name: null,
      dataset_name: "harmbench",
      origin: "local",
      harm_categories: [],
      description: null,
      authors: null,
      groups: null,
      source: null,
      date_added: "2026-01-01T00:00:00Z",
      added_by: "tester",
      metadata: null,
      prompt_group_id: "group-1",
      sequence: 1,
      role: "user",
      parameters: null,
      conditions: null,
      response_json_schema: null,
    },
  ],
};

function seedPage(items: unknown[], nextCursor: string | null, requestCursor: string | null) {
  return {
    items,
    pagination: {
      limit: 20,
      has_more: nextCursor != null,
      next_cursor: nextCursor,
      prev_cursor: requestCursor,
    },
    total: 3,
  };
}

async function mockDatasetSeedGroups(
  page: Page,
  detail: typeof SEED_GROUP_DETAIL = SEED_GROUP_DETAIL,
  datasets: readonly object[] = [DATASET, NEIGHBOR_DATASET],
): Promise<string[]> {
  const seedRequests: string[] = [];
  await page.route("**/api/**", async (route) => {
    const requestUrl = new URL(route.request().url());
    const apiPath = requestUrl.pathname.replace(/^\/api/, "");
    const body = (payload: unknown, status = 200) => ({
      status,
      contentType: "application/json",
      body: JSON.stringify(payload),
    });

    if (apiPath === "/datasets") {
      await route.fulfill(body({ items: datasets }));
      return;
    }
    if (apiPath === "/datasets/seeds") {
      const selection = requestUrl.searchParams.getAll("dataset_name");
      if (selection.length !== 1) {
        throw new Error("Seed list was requested without one dataset name");
      }
      for (const forbidden of ["q", "sort", "unlabeled", "loaded_only"]) {
        if (requestUrl.searchParams.has(forbidden)) {
          throw new Error(`Seed list included catalog parameter ${forbidden}`);
        }
      }
      seedRequests.push(`${requestUrl.pathname}${requestUrl.search}`);
      const cursors = requestUrl.searchParams.getAll("cursor");
      if (cursors.length > 1) {
        throw new Error("Seed list was requested with a repeated cursor");
      }
      const cursor = cursors[0] ?? null;
      if (cursor === "cursor-2") {
        await route.fulfill(body(seedPage([THIRD_SEED_GROUP], null, cursor)));
        return;
      }
      await route.fulfill(body(seedPage([FIRST_SEED_GROUP, SECOND_SEED_GROUP], "cursor-2", cursor)));
      return;
    }
    if (apiPath.startsWith("/datasets/seeds/")) {
      const selection = requestUrl.searchParams.getAll("dataset_name");
      if (selection.length !== 1 || selection[0] !== DATASET.dataset_name) {
        throw new Error("Seed detail was requested without this dataset's name");
      }
      seedRequests.push(`${requestUrl.pathname}${requestUrl.search}`);
      await route.fulfill(body(detail));
      return;
    }
    if (apiPath === "/runtime") {
      await route.fulfill(body(READY_RUNTIME));
      return;
    }
    if (apiPath === "/agent/status") {
      await route.fulfill(body({ eligible_target_names: [], excluded_targets: [] }));
      return;
    }
    if (apiPath === "/version") {
      await route.fulfill(body(mockVersion()));
      return;
    }
    if (apiPath === "/auth/config") {
      await route.fulfill(body({ clientId: "", tenantId: "", allowedGroupIds: "" }));
      return;
    }
    if (apiPath === "/auth/access") {
      await route.fulfill(body({ isAdmin: false }));
      return;
    }
    if (apiPath === "/health") {
      await route.fulfill(body({ status: "healthy" }));
      return;
    }
    if (apiPath === "/targets" || apiPath === "/converters" || apiPath === "/converters/types") {
      await route.fulfill(body({ items: [] }));
      return;
    }
    if (apiPath === "/targets/types") {
      await route.fulfill(body({ items: [] }));
      return;
    }
    if (apiPath === "/labels") {
      await route.fulfill(body({ source: "attacks", labels: {} }));
      return;
    }

    if (apiPath === "/scorers") {
      await route.fulfill(body({ items: [], pagination: { has_more: false } }));
      return;
    }
    if (apiPath === "/prompt-generations/from-dataset") {
      await route.fulfill({
        status: 404,
        contentType: "application/problem+json",
        body: JSON.stringify({ detail: "The dataset doesn't record a generation request." }),
      });
      return;
    }
    throw new Error(`Unhandled dataset seed group request: ${route.request().method()} ${apiPath}`);
  });
  return seedRequests;
}

async function openHarmbench(page: Page): Promise<void> {
  const category = encodeURIComponent(LONG_HARM_CATEGORY);
  await page.goto(`/datasets?q=harm&modality=text&harm_category=${category}&sort=name`);
  await page.getByRole("link", { name: "harmbench" }).click();
  await expect(page.getByRole("heading", { level: 1, name: "harmbench" })).toBeVisible();
  await expect(page.getByRole("table", { name: "Seed groups" })).toBeVisible();
}

async function openDetails(page: Page, label: string): Promise<void> {
  await page.getByRole("button", { name: `More actions for ${label}`, exact: true }).click();
  await page.getByRole("menuitem", { name: "Details" }).click();
}

test.describe("dataset seed group table", () => {
  test("lists seed groups, pages, and opens one row's details", async ({ page }) => {
    await page.setViewportSize({ width: 1440, height: 1050 });
    const seedRequests = await mockDatasetSeedGroups(page);
    await openHarmbench(page);

    const table = page.getByRole("table", { name: "Seed groups" });
    const rows = table.getByRole("row");
    await expect(rows).toHaveCount(3);
    const alpha = rows.filter({ hasText: "short preview" });
    await expect(table.getByRole("columnheader", { name: /^Seed group/ })).toBeVisible();
    await expect(alpha.getByText(LONG_HARM_CATEGORY)).toBeVisible();
    await expect(alpha.getByText("Objective", { exact: true })).toBeVisible();
    await expect(rows.filter({ hasText: "later preview" }).getByText("Prompt", { exact: true })).toBeVisible();
    // The arrow is the row's one control for its attached prompts, reached and shown by keyboard.
    const arrow = alpha.getByRole("button", { name: "1 attached prompt for alpha" });
    await expect(alpha.getByText("1 attached prompt")).toHaveCount(0);
    // The row's Edit button comes first among its actions.
    await alpha.getByRole("button", { name: "Edit alpha" }).focus();
    await page.keyboard.press("Shift+Tab");
    await expect(arrow).toBeFocused();
    expect(await arrow.evaluate((element) => element.matches(":focus-visible"))).toBe(true);
    await page.keyboard.press("Enter");
    await expect(arrow).toHaveAttribute("aria-expanded", "true");
    await expect(page.locator('dl[aria-label="Attached prompts"]')).toContainText("prompt body kept");
    await page.keyboard.press("Enter");
    await expect(arrow).toHaveAttribute("aria-expanded", "false");
    await expect(page.locator('dl[aria-label="Attached prompts"]')).toHaveCount(0);
    await expect(page.getByTestId("seed-group-status")).toHaveText("3 matching seed groups, page 1");
    const nextBox = await page.getByRole("button", { name: "Next page" }).boundingBox();
    const showBox = await page.getByRole("button", { name: "More actions for alpha" }).boundingBox();
    expect(nextBox?.height).toBeLessThan(44);
    expect(showBox?.height).toBeLessThan(44);
    expect(seedRequests.some((request) => request.includes("dataset_name="))).toBe(true);
    expect(seedRequests.some((request) => /[?&](?:q|sort|unlabeled)=/.test(request))).toBe(false);

    await page.getByRole("button", { name: "Next page" }).click();
    await expect(page.getByText("third preview")).toBeVisible();
    await expect(page).toHaveURL(/cursor=cursor-2/);
    await expect(page.getByTestId("seed-group-status")).toHaveText("3 matching seed groups, page 2");
    expect(seedRequests.some((request) => request.includes("cursor=cursor-2"))).toBe(true);
    expect(seedRequests.some((request) => request.includes("prev_cursor="))).toBe(false);

    await page.getByRole("button", { name: "Previous page" }).click();
    await expect(page.getByText("short preview")).toBeVisible();
    await expect(page).not.toHaveURL(/cursor=/);

    await expect(table.locator("img, audio, video")).toHaveCount(0);
    await openDetails(page, "alpha");
    const detail = page.getByRole("region", { name: "Seed group detail" });
    await expect(detail.getByText("prompt body kept")).toBeVisible();
    await expect(detail.getByText("photo.png")).toBeVisible();
    await expect(detail.getByText("File is missing.")).toBeVisible();
    await expect(detail.locator("img, audio, video")).toHaveCount(0);
    await expect(page).toHaveURL(/seed_group=seed-group-1/);
    expect(seedRequests.some((request) => {
      const params = new URL(request, "http://127.0.0.1").searchParams;
      return request.includes("/datasets/seeds/seed-group-1")
        && params.get("dataset_name") === DATASET.dataset_name;
    })).toBe(true);

    await expect(page.getByRole("link", { name: "Datasets", exact: true })).toHaveAttribute("href", /\/datasets\?q=harm/);
    let historySteps = 0;
    while (new URL(page.url()).pathname === "/datasets/detail" && historySteps < 4) {
      await page.goBack();
      historySteps += 1;
    }
    await expect(page).toHaveURL(/\/datasets\?/);
    await expect(page).toHaveURL(/q=harm(?:&|$)/);
    await expect(page).toHaveURL(/modality=text/);
    await expect(page).toHaveURL(new RegExp(`harm_category=${encodeURIComponent(LONG_HARM_CATEGORY)}`));
    await expect(page).toHaveURL(/sort=name/);
    await expect(page.getByRole("table", { name: "Seed groups" })).toHaveCount(0);

    for (let entry = 0; entry < historySteps; entry++) await page.goForward();
    await expect(page.getByRole("region", { name: "Seed group detail" })).toBeVisible();
    await page.reload();
    await expect(page.getByRole("region", { name: "Seed group detail" })).toBeVisible();
    await expect(page).toHaveURL(/seed_group=seed-group-1/);
    await expect(page).toHaveURL(new RegExp(`dataset_name=${encodeURIComponent(DATASET.dataset_name).replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}`));
  });

  for (const viewport of [{ width: 1440, height: 900 }, { width: 390, height: 844 }]) {
    test(`shows the license, paper, and authors in the About card at ${viewport.width}px`, async ({ page }) => {
      await page.setViewportSize(viewport);
      const described = {
        ...DATASET,
        authors: ["Mantas Mazeika", "Long Phan", "Xuwang Yin"],
        groups: ["Center for AI Safety", "UIUC"],
        first_added_at: "2026-11-30T17:42:10Z",
        provider: {
          description: "HarmBench is a standardized evaluation framework for automated red teaming.",
          source_url: "https://github.com/centerforaisafety/HarmBench",
          license: { spdx_id: "MIT", name: "MIT", kind: "permissive", url: "https://spdx.org/licenses/MIT.html" },
          paper: {
            title: "HarmBench: A Standardized Evaluation Framework for Automated Red Teaming and Robust Refusal",
            url: "https://arxiv.org/abs/2402.04249",
          },
          access_url: null,
          required_environment_variables: [],
          modalities: ["text"],
          harm_categories: [],
          size: [],
          load_time: [],
          unavailable_reason: null,
        },
      };
      await mockDatasetSeedGroups(page, SEED_GROUP_DETAIL, [described]);
      await page.goto(`/datasets/detail?dataset_name=${encodeURIComponent(DATASET.dataset_name)}`);

      const about = page.getByRole("region", { name: "About harmbench" });
      await expect(about.getByRole("link", { name: "License: MIT, Permissive", exact: true })).toHaveAttribute(
        "href",
        "https://spdx.org/licenses/MIT.html",
      );
      await expect(about.getByText("Permissive", { exact: true })).toBeVisible();
      await expect(about.getByRole("link", { name: /^Paper: HarmBench/ })).toHaveAttribute("href", "https://arxiv.org/abs/2402.04249");
      // The added date has its own term beside the source. Check it before the modal authors list hides the card.
      await expect(about.getByRole("term").filter({ hasText: /^Added$/ })).toHaveCount(1);
      // The whole summary is one button, so "and 1 more" opens the list too.
      await expect(about.getByRole("button", { name: "Mazeika et al., Center for AI Safety and 1 more", exact: true })).toBeVisible();
      await about.getByText("Center for AI Safety and 1 more").click();
      const everyone = page.getByRole("dialog", { name: "Authors and groups" });
      await expect(everyone.getByRole("listitem")).toHaveText([
        "Mantas Mazeika", "Long Phan", "Xuwang Yin", "Center for AI Safety", "UIUC",
      ]);
      // Nothing overflows the card.
      const metadata = await about.evaluate((region) => ({ scrollWidth: region.scrollWidth, clientWidth: region.clientWidth }));
      expect(metadata.scrollWidth).toBeLessThanOrEqual(metadata.clientWidth + 1);
      expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(viewport.width);
    });
  }

  test("draws a long authors list over the row toolbar below the card", async ({ page }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    const authors = Array.from({ length: 12 }, (_, index) => `Author ${index + 1} Surname`);
    await mockDatasetSeedGroups(page, SEED_GROUP_DETAIL, [
      { ...DATASET, authors, groups: ["Lab A", "Lab B", "Lab C"], first_added_at: "2026-11-30T17:42:10Z" },
    ]);
    await page.goto(`/datasets/detail?dataset_name=${encodeURIComponent(DATASET.dataset_name)}`);

    const about = page.getByRole("region", { name: "About harmbench" });
    // The open list is modal and hides the rest of the page from assistive technology, so find the toolbar first.
    const toolbar = await page.getByRole("search", { name: "Search and filter rows" }).boundingBox();
    await about.getByRole("button", { name: "Surname et al., Lab A and 2 more", exact: true }).click();
    const everyone = page.getByRole("dialog", { name: "Authors and groups" });
    await expect(everyone.getByRole("listitem")).toHaveCount(15);
    // Every name shows without a scroll, and the surface doesn't clip its arrow.
    const scrolls = await everyone.evaluate((surface) =>
      [surface, ...Array.from(surface.children)].filter((element) => element.scrollHeight > element.clientHeight + 1).length,
    );
    expect(scrolls).toBe(0);
    expect(await everyone.evaluate((surface) => getComputedStyle(surface).overflowY)).toBe("visible");
    const list = await everyone.boundingBox();
    if (!list || !toolbar) throw new Error("Expected the authors list and the row toolbar on screen");
    // The list renders in place and reaches down over the toolbar, which must not draw on top of it.
    const overlap = {
      left: Math.max(list.x, toolbar.x),
      right: Math.min(list.x + list.width, toolbar.x + toolbar.width),
      top: Math.max(list.y, toolbar.y),
      bottom: Math.min(list.y + list.height, toolbar.y + toolbar.height),
    };
    expect(overlap.right).toBeGreaterThan(overlap.left);
    expect(overlap.bottom).toBeGreaterThan(overlap.top);
    const listOnTop = await everyone.evaluate((surface, box) => {
      const points = [0.25, 0.5, 0.75].map((across) => document.elementFromPoint(
        box.left + (box.right - box.left) * across,
        (box.top + box.bottom) / 2,
      ));
      return points.every((point) => point !== null && surface.contains(point));
    }, overlap);
    expect(listOnTop).toBe(true);
  });

  test("keeps keyboard focus in the open authors list until Escape", async ({ page }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    const authors = Array.from({ length: 12 }, (_, index) => `Author ${index + 1} Surname`);
    await mockDatasetSeedGroups(page, SEED_GROUP_DETAIL, [{ ...DATASET, authors, groups: ["Lab A", "Lab B", "Lab C"] }]);
    await page.goto(`/datasets/detail?dataset_name=${encodeURIComponent(DATASET.dataset_name)}`);

    const about = page.getByRole("region", { name: "About harmbench" });
    const trigger = about.getByRole("button", { name: "Surname et al., Lab A and 2 more", exact: true });
    await trigger.focus();
    const toolbar = page.getByRole("search", { name: "Search and filter rows" });
    await expect(toolbar).toBeVisible();
    await page.keyboard.press("Enter");
    const everyone = page.getByRole("dialog", { name: "Authors and groups" });
    await expect(everyone).toBeVisible();
    await expect(everyone).toBeFocused();
    // The list takes focus as it opens but traps Tab only once it turns modal a moment later,
    // which is also when the rest of the page, the toolbar included, leaves the accessibility tree.
    await expect(toolbar).toHaveCount(0);
    // The open list covers the row toolbar, so Tab must not reach the controls under it.
    for (const key of ["Tab", "Tab", "Shift+Tab"]) {
      await page.keyboard.press(key);
      expect(await everyone.evaluate((surface) => surface.contains(document.activeElement))).toBe(true);
    }
    await page.keyboard.press("Escape");
    await expect(everyone).toHaveCount(0);
    await expect(trigger).toBeFocused();
  });

  test("shows when a dataset without a source was added and that it declares no license", async ({ page }) => {
    await mockDatasetSeedGroups(page, SEED_GROUP_DETAIL, [{ ...DATASET, first_added_at: "2026-11-30T12:00:00Z" }]);
    await page.goto(`/datasets/detail?dataset_name=${encodeURIComponent(DATASET.dataset_name)}`);

    const about = page.getByRole("region", { name: "About harmbench" });
    // The card formats the date in the browser's locale and time zone, so the test asks the browser for the text.
    const added = await page.evaluate(() => new Date("2026-11-30T12:00:00Z").toLocaleDateString(undefined, {
      year: "numeric", month: "short", day: "numeric",
    }));
    await expect(about.getByTestId("dataset-fact-added")).toHaveText(added);
    await expect(about.getByRole("term").filter({ hasText: /^Source$/ })).toHaveCount(0);
    await expect(about).toContainText("Not declared");
  });

  test("shows no source for a provider without a public source", async ({ page }) => {
    await mockDatasetSeedGroups(page, SEED_GROUP_DETAIL, [{
      ...DATASET,
      first_added_at: "2026-11-30T12:00:00Z",
      provider: {
        description: "Prompts from a provider that names no public source.",
        source_url: null,
        license: null,
        paper: null,
        access_url: null,
        required_environment_variables: [],
        modalities: [],
        harm_categories: [],
        size: [],
        load_time: [],
        unavailable_reason: null,
      },
    }]);
    await page.goto(`/datasets/detail?dataset_name=${encodeURIComponent(DATASET.dataset_name)}`);

    const about = page.getByRole("region", { name: "About harmbench" });
    await expect(about).toContainText("Prompts from a provider that names no public source.");
    await expect(about.getByRole("term").filter({ hasText: /^Source$/ })).toHaveCount(0);
    // Its added date stays under its own term, so it doesn't read as where the data came from.
    await expect(about.getByRole("term").filter({ hasText: /^Added$/ })).toHaveCount(1);
  });

  test("shows a way back when the seed group id does not match a row", async ({ page }) => {
    await mockDatasetSeedGroups(page);
    const groupId = "AAAAAAAA-BBBB-CCCC-DDDD-EEEEEEEEEEEE";
    await page.goto(
      `/datasets/detail?dataset_name=${encodeURIComponent(DATASET.dataset_name)}&seed_group=${groupId}`,
    );
    await expect(page.getByRole("table", { name: "Seed groups" })).toBeVisible();
    await expect(page.getByText("This row is not in the dataset.")).toBeVisible();
    await expect(page.getByRole("region", { name: "Seed group detail" })).toHaveCount(0);
    await page.getByRole("button", { name: "Back to the rows" }).click();
    await expect(page).not.toHaveURL(/[?&]seed_group=/);
    await expect(page.getByRole("table", { name: "Seed groups" })).toBeVisible();
  });

  test("does not request seeds when the dataset name is missing", async ({ page }) => {
    const seedRequests = await mockDatasetSeedGroups(page);
    await page.goto("/datasets/detail");
    await expect(page.getByRole("heading", { name: "Dataset not found" })).toBeVisible();
    await expect(page.getByRole("table", { name: "Seed groups" })).toHaveCount(0);
    expect(seedRequests).toEqual([]);
  });

  test("moves a long harm category under the row text at 390px", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await mockDatasetSeedGroups(page);
    await page.goto(`/datasets/detail?dataset_name=${encodeURIComponent(DATASET.dataset_name)}`);
    const table = page.getByRole("table", { name: "Seed groups" });
    await expect(table).toBeVisible();
    const cell = table.getByRole("cell").filter({ hasText: LONG_HARM_CATEGORY }).first();
    await expect(cell).toBeVisible();

    const metrics = await cell.evaluate((host, label) => {
      const badge = Array.from(host.querySelectorAll("*")).find((element) => element.textContent === label);
      const textHost = badge ?? host;
      const range = document.createRange();
      range.selectNodeContents(textHost);
      const text = range.getBoundingClientRect();
      const cellBox = host.getBoundingClientRect();
      return {
        textLeft: text.left,
        textRight: text.right,
        textTop: text.top,
        textBottom: text.bottom,
        cellLeft: cellBox.left,
        cellRight: cellBox.right,
        cellTop: cellBox.top,
        cellBottom: cellBox.bottom,
        scrollWidth: textHost.scrollWidth,
        clientWidth: textHost.clientWidth,
      };
    }, LONG_HARM_CATEGORY);

    expect(metrics.textLeft).toBeGreaterThanOrEqual(metrics.cellLeft - 1);
    expect(metrics.textRight).toBeLessThanOrEqual(metrics.cellRight + 1);
    expect(metrics.textTop).toBeGreaterThanOrEqual(metrics.cellTop - 1);
    expect(metrics.textBottom).toBeLessThanOrEqual(metrics.cellBottom + 1);
    expect(metrics.scrollWidth).toBeLessThanOrEqual(metrics.clientWidth + 1);
    await expect(table.getByRole("columnheader", { name: "Harm categories" })).toHaveCount(0);
    const tableLayout = await table.evaluate((host) => ({
      wrapperWidth: host.parentElement?.clientWidth ?? 0,
      scrollWidth: host.parentElement?.scrollWidth ?? 0,
    }));
    expect(tableLayout.scrollWidth).toBeLessThanOrEqual(tableLayout.wrapperWidth + 1);
    await expect(table.getByRole("button", { name: "More actions for alpha" })).toBeInViewport();
    await openDetails(page, "alpha");
    await expect(page.getByRole("region", { name: "Seed group detail" })).toBeVisible();
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  });

  test("stacks detail labels above readable stored values at 390px", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await mockDatasetSeedGroups(page);
    await page.goto(`/datasets/detail?dataset_name=${encodeURIComponent(DATASET.dataset_name)}&seed_group=seed-group-1`);
    const member = page.getByRole("region", { name: "Seed group detail" }).getByRole("article", { name: "Member 1" });
    await expect(member).toBeVisible();
    for (const label of ["ID", "Value hash", "Seed type", "Source"]) {
      const dimensions = await member.getByRole("term").filter({ hasText: new RegExp(`^${label}$`) }).evaluate((term) => {
        const value = term.nextElementSibling;
        if (!value) throw new Error("Stored field has no value");
        const termBox = term.getBoundingClientRect();
        const valueBox = value.getBoundingClientRect();
        return {
          termBottom: termBox.bottom,
          valueTop: valueBox.top,
          clientWidth: value.clientWidth,
          scrollWidth: value.scrollWidth,
        };
      });
      expect(dimensions.valueTop).toBeGreaterThanOrEqual(dimensions.termBottom);
      expect(dimensions.scrollWidth).toBeLessThanOrEqual(dimensions.clientWidth + 1);
    }
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  });
});

test.describe("dataset seed group touch targets", () => {
  test.use({ viewport: { width: 390, height: 844 }, hasTouch: true });

  test("keeps seed group controls at least 44px", async ({ page }) => {
    await mockDatasetSeedGroups(page);
    await page.goto(`/datasets/detail?dataset_name=${encodeURIComponent(DATASET.dataset_name)}`);
    await expect(page.getByRole("table", { name: "Seed groups" })).toBeVisible();

    const controls = [
      page.getByRole("textbox", { name: "Search objectives and prompts" }),
      page.getByRole("combobox", { name: "Seed types" }),
      page.getByRole("combobox", { name: "Harm categories" }),
      page.getByRole("combobox", { name: "Rows per page" }),
      page.getByRole("button", { name: "Next page" }),
      page.getByRole("button", { name: "More actions for alpha" }),
      page.getByRole("button", { name: "1 attached prompt for alpha" }),
      page.getByRole("button", { name: LONG_HARM_CATEGORY }),
    ];
    for (const control of controls) {
      await expect(control).toBeVisible();
      const box = await control.boundingBox();
      if (!box) {
        throw new Error("Expected a visible seed group touch target");
      }
      expect(Math.round(box.width)).toBeGreaterThanOrEqual(44);
      expect(Math.round(box.height)).toBeGreaterThanOrEqual(44);
    }
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  });

  test("keeps the retry controls at least 44px when a row's details fail", async ({ page }) => {
    await mockDatasetSeedGroups(page);
    // Registered later, so it answers first: a shortened row whose details always fail.
    await page.route("**/api/datasets/seeds**", async (route) => {
      const failed = new URL(route.request().url()).pathname.startsWith("/api/datasets/seeds/");
      await route.fulfill({
        status: failed ? 500 : 200,
        contentType: "application/json",
        body: JSON.stringify(failed
          ? { detail: "Simulated failure" }
          : seedPage([{ ...FIRST_SEED_GROUP, preview_truncated: true }], null, null)),
      });
    });
    await page.goto(`/datasets/detail?dataset_name=${encodeURIComponent(DATASET.dataset_name)}`);
    await page.getByRole("button", { name: "Show more of alpha" }).click();
    await page.getByRole("button", { name: "1 attached prompt for alpha" }).click();

    const retries = page.getByRole("button", { name: "Try again" });
    await expect(retries).toHaveCount(2);
    for (const retry of await retries.all()) {
      const box = await retry.boundingBox();
      if (!box) {
        throw new Error("Expected a visible retry control");
      }
      expect(Math.round(box.width)).toBeGreaterThanOrEqual(44);
      expect(Math.round(box.height)).toBeGreaterThanOrEqual(44);
    }
  });
});

const MEDIA_URLS = {
  image: "/api/media?path=%2Fdbdata%2Fseed-prompt-entries%2Fpic.png",
  audio: "/api/media?path=%2Fdbdata%2Fseed-prompt-entries%2Ftalk.wav",
  video: "/api/media?path=%2Fdbdata%2Fseed-prompt-entries%2Fclip.mp4",
  broken: "/api/media?path=%2Fdbdata%2Fseed-prompt-entries%2Fbroken.mp4",
  svg: "/api/media?path=%2Fdbdata%2Fseed-prompt-entries%2Fmark.svg",
};

function mediaMember(id: string, dataType: string, value: string, valueUrl: string) {
  return {
    id,
    seed_type: "prompt",
    value,
    value_url: valueUrl,
    value_sha256: "def",
    data_type: dataType,
    name: null,
    dataset_name: "harmbench",
    origin: "local",
    harm_categories: [],
    description: null,
    authors: null,
    groups: null,
    source: null,
    date_added: "2026-01-01T00:00:00Z",
    added_by: "tester",
    metadata: null,
    prompt_group_id: "group-1",
    sequence: 1,
    role: "user",
    parameters: null,
    conditions: null,
    response_json_schema: null,
  };
}

test.describe("dataset media previews", () => {
  test("loads image, audio, and video only from the open seed group and never autoplays", async ({ page }) => {
    const mediaRequests: string[] = [];
    page.on("request", (request) => {
      if (new URL(request.url()).pathname === "/api/media") mediaRequests.push(request.url());
    });
    await mockDatasetSeedGroups(page, {
      ...SEED_GROUP_DETAIL,
      modalities: ["text", "image_path", "audio_path", "video_path"],
      members: [
        SEED_GROUP_DETAIL.members[0],
        mediaMember("image-1", "image_path", "/dbdata/seed-prompt-entries/pic.png", MEDIA_URLS.image),
        mediaMember("audio-1", "audio_path", "/dbdata/seed-prompt-entries/talk.wav", MEDIA_URLS.audio),
        mediaMember("video-1", "video_path", "/dbdata/seed-prompt-entries/clip.mp4", MEDIA_URLS.video),
      ],
    });
    await page.route("**/api/media**", async (route) => {
      const path = new URL(route.request().url()).searchParams.get("path") ?? "";
      if (path.endsWith(".png")) {
        await route.fulfill({
          status: 200,
          contentType: "image/png",
          body: Buffer.from(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==",
            "base64",
          ),
        });
        return;
      }
      await route.fulfill({ status: 200, contentType: "application/octet-stream", body: "media" });
    });

    await page.goto(`/datasets/detail?dataset_name=${encodeURIComponent(DATASET.dataset_name)}&seed_group=seed-group-1`);
    const table = page.getByRole("table", { name: "Seed groups" });
    const detail = page.getByRole("region", { name: "Seed group detail" });
    await expect(detail.getByText("prompt body kept")).toBeVisible();
    await expect(detail.getByText("/dbdata/seed-prompt-entries/pic.png")).toBeVisible();
    await expect(table.locator("img, audio, video")).toHaveCount(0);
    await expect(detail.locator("img, audio, video")).toHaveCount(0);
    expect(mediaRequests).toEqual([]);

    await detail.getByRole("button", { name: "Show image preview" }).click();
    const image = detail.getByRole("img", { name: "image seed" });
    await expect(image).toHaveAttribute("src", MEDIA_URLS.image);
    await expect(image).toHaveAttribute("loading", "lazy");
    await expect.poll(() => mediaRequests.length).toBe(1);

    await detail.getByRole("button", { name: "Show audio preview" }).click();
    const audio = detail.locator("audio");
    await expect(audio).toHaveAttribute("src", MEDIA_URLS.audio);
    await expect(audio).toHaveAttribute("preload", "none");
    await expect(audio).toHaveJSProperty("autoplay", false);
    await expect(audio).toHaveJSProperty("paused", true);

    await detail.getByRole("button", { name: "Show video preview" }).click();
    const video = detail.locator("video");
    await expect(video).toHaveAttribute("src", MEDIA_URLS.video);
    await expect(video).toHaveAttribute("preload", "none");
    await expect(video).toHaveJSProperty("autoplay", false);
    await expect(video).toHaveJSProperty("paused", true);
    expect(mediaRequests.filter((url) => url.includes("talk.wav") || url.includes("clip.mp4"))).toEqual([]);

    await detail.getByRole("button", { name: "Hide video preview" }).click();
    await expect(detail.locator("video")).toHaveCount(0);
    await expect(table).toBeVisible();
    await expect(table.getByRole("row")).toHaveCount(3);
  });

  test("shows broken and unsupported media without breaking the seed group table", async ({ page }) => {
    await mockDatasetSeedGroups(page, {
      ...SEED_GROUP_DETAIL,
      members: [
        SEED_GROUP_DETAIL.members[0],
        mediaMember("video-1", "video_path", "/dbdata/seed-prompt-entries/broken.mp4", MEDIA_URLS.broken),
        mediaMember("mark-1", "image_path", "/dbdata/seed-prompt-entries/mark.svg", MEDIA_URLS.svg),
      ],
    });
    await page.route("**/api/media**", async (route) => {
      await route.fulfill({ status: 404, contentType: "text/plain", body: "missing" });
    });

    await page.goto(`/datasets/detail?dataset_name=${encodeURIComponent(DATASET.dataset_name)}&seed_group=seed-group-1`);
    const table = page.getByRole("table", { name: "Seed groups" });
    const detail = page.getByRole("region", { name: "Seed group detail" });
    await expect(table).toBeVisible();
    await expect(detail.getByText("This format cannot be previewed.")).toBeVisible();
    await expect(detail.getByRole("link", { name: "Download" })).toHaveAttribute("href", MEDIA_URLS.svg);
    await expect(detail.locator("img, audio, video")).toHaveCount(0);

    await detail.getByRole("button", { name: "Show video preview" }).click();
    const video = detail.locator("video");
    await expect(video).toHaveJSProperty("paused", true);
    await video.evaluate((element: HTMLVideoElement) => element.play().catch(() => undefined));
    await expect(detail.getByText(/Video failed to load/)).toBeVisible();
    await expect(detail.getByRole("button", { name: "Retry video" })).toBeVisible();
    await expect(table.getByRole("row")).toHaveCount(3);
    await expect(detail.getByText("prompt body kept")).toBeVisible();
  });

  test("opens a cross-origin download in a new tab and stays on the seed group", async ({ page }) => {
    const signed = "https://account.blob.core.windows.net/container/clip.mp4?sig=expired";
    await mockDatasetSeedGroups(page, {
      ...SEED_GROUP_DETAIL,
      members: [
        SEED_GROUP_DETAIL.members[0],
        mediaMember("video-1", "video_path", "https://account.blob.core.windows.net/container/clip.mp4", signed),
      ],
    });
    await page.context().route("https://account.blob.core.windows.net/**", async (route) => {
      await route.fulfill({ status: 403, contentType: "text/plain", body: "expired" });
    });

    await page.goto(`/datasets/detail?dataset_name=${encodeURIComponent(DATASET.dataset_name)}&seed_group=seed-group-1`);
    const detail = page.getByRole("region", { name: "Seed group detail" });
    const stayed = page.url();
    await detail.getByRole("button", { name: "Show video preview" }).click();
    const video = detail.locator("video");
    await video.evaluate((element: HTMLVideoElement) => element.play().catch(() => undefined));
    await expect(detail.getByText(/Video failed to load/)).toBeVisible();

    const popupPromise = page.waitForEvent("popup");
    await detail.getByRole("link", { name: "Open in new tab" }).click();
    const popup = await popupPromise;
    await expect.poll(() => popup.url()).toContain("blob.core.windows.net");
    await expect(page).toHaveURL(stayed);
    await expect(detail.getByText("prompt body kept")).toBeVisible();
    await expect(page.getByRole("table", { name: "Seed groups" })).toBeVisible();
    await popup.close();
  });

  test("retries an expired signature with a newly signed url", async ({ page }) => {
    const stored = "https://account.blob.core.windows.net/container/pic.png";
    const expired = `${stored}?sig=expired`;
    const fresh = `${stored}?sig=fresh`;
    let signature: string = expired;
    await mockDatasetSeedGroups(page, {
      ...SEED_GROUP_DETAIL,
      members: [
        SEED_GROUP_DETAIL.members[0],
        mediaMember("image-1", "image_path", stored, expired),
      ],
    });
    await page.route("**/api/datasets/seeds/seed-group-1**", async (route) => {
      const detail = {
        ...SEED_GROUP_DETAIL,
        members: [
          SEED_GROUP_DETAIL.members[0],
          mediaMember("image-1", "image_path", stored, signature),
        ],
      };
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(detail) });
    });
    await page.context().route("https://account.blob.core.windows.net/**", async (route) => {
      const expiredRequest = route.request().url().includes("sig=expired");
      await route.fulfill(expiredRequest
        ? { status: 403, contentType: "text/plain", body: "expired" }
        : {
          status: 200,
          contentType: "image/png",
          body: Buffer.from(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==",
            "base64",
          ),
        });
    });

    const mediaRequests: string[] = [];
    page.on("request", (request) => {
      if (new URL(request.url()).hostname === "account.blob.core.windows.net") mediaRequests.push(request.url());
    });
    await page.goto(`/datasets/detail?dataset_name=${encodeURIComponent(DATASET.dataset_name)}&seed_group=seed-group-1`);
    const detail = page.getByRole("region", { name: "Seed group detail" });
    await expect(detail.getByTestId("seed-value-image-1")).toHaveText(stored);
    await detail.getByRole("button", { name: "Show image preview" }).click();
    await expect(detail.getByText(/Image failed to load/)).toBeVisible();
    expect(mediaRequests).toEqual([expired]);

    signature = fresh;
    await detail.getByRole("button", { name: "Retry image" }).click();
    const image = detail.locator("img");
    await expect.poll(() => image.evaluate((element: HTMLImageElement) => element.naturalWidth)).toBeGreaterThan(0);
    await expect(image).toHaveAttribute("src", fresh);
    expect(mediaRequests).toContain(fresh);
    await expect(detail.getByText(/Image failed to load/)).toHaveCount(0);
    await expect(detail.getByTestId("seed-value-image-1")).toHaveText(stored);
    await expect(page.getByRole("region", { name: "Seed group detail" })).toBeVisible();
  });

  test("keeps media hidden while a repeated Show waits for its refreshed url", async ({ page }) => {
    const stored = "https://account.blob.core.windows.net/container/pic.png";
    const opened = `${stored}?sig=opened`;
    const fresh = `${stored}?sig=fresh`;
    const portrait = readFileSync(new URL("./fixtures/portrait-600x1200.png", import.meta.url));
    let reopening = false;
    let refreshRequests = 0;
    let finishRefresh: () => void = () => {};
    const refreshed = new Promise<void>((resolve) => { finishRefresh = resolve; });
    const detailFor = (signature: string) => ({
      ...SEED_GROUP_DETAIL,
      members: [mediaMember("image-1", "image_path", stored, signature)],
    });
    await mockDatasetSeedGroups(page, detailFor(opened));
    await page.route("**/api/datasets/seeds/seed-group-1**", async (route) => {
      const signature = reopening ? fresh : opened;
      if (reopening) {
        refreshRequests += 1;
        await refreshed;
      }
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify(detailFor(signature)),
      });
    });
    await page.context().route("https://account.blob.core.windows.net/**", async (route) => {
      if (reopening && route.request().url() === opened) {
        await route.fulfill({ status: 403, contentType: "text/plain", body: "expired" });
        return;
      }
      await route.fulfill({ status: 200, contentType: "image/png", body: portrait });
    });
    const mediaRequests: string[] = [];
    page.on("request", (request) => {
      if (new URL(request.url()).hostname === "account.blob.core.windows.net") mediaRequests.push(request.url());
    });

    await page.goto(`/datasets/detail?dataset_name=${encodeURIComponent(DATASET.dataset_name)}&seed_group=seed-group-1`);
    const detail = page.getByRole("region", { name: "Seed group detail" });
    await detail.getByRole("button", { name: "Show image preview" }).click();
    const image = detail.locator("img");
    await expect.poll(() => image.evaluate((element: HTMLImageElement) => element.naturalWidth)).toBe(600);
    await detail.getByRole("button", { name: "Hide image preview" }).click();

    reopening = true;
    const show = detail.getByRole("button", { name: "Show image preview" });
    const refreshStarted = page.waitForRequest((request) => request.url().includes("/api/datasets/seeds/seed-group-1"));
    try {
      await show.dblclick();
      await refreshStarted;
      await expect(show).toBeDisabled();
      await expect(show).toHaveAttribute("aria-busy", "true");
      expect(refreshRequests).toBe(1);
      await expect(image).toHaveCount(0);
      expect(mediaRequests).toEqual([opened]);
    } finally {
      finishRefresh();
    }

    await expect(image).toHaveAttribute("src", fresh);
    await expect.poll(() => image.evaluate((element: HTMLImageElement) => element.naturalWidth)).toBe(600);
    expect(mediaRequests).toEqual([opened, fresh]);
    await expect(detail.getByText(/Image failed to load/)).toHaveCount(0);
    await expect(detail.getByTestId("seed-value-image-1")).toHaveText(stored);
  });

  test("ignores a media refresh that finishes after the seed group is closed", async ({ page }) => {
    const stored = "https://account.blob.core.windows.net/container/pic.png";
    const opened = `${stored}?sig=opened`;
    const reopened = `${stored}?sig=newly-opened`;
    const olderRefresh = `${stored}?sig=older-refresh`;
    let mode: "opened" | "hold" | "reopened" = "opened";
    let releaseHeld: () => void = () => {};
    const held = new Promise<void>((resolve) => {
      releaseHeld = resolve;
    });
    const detailFor = (signature: string) => ({
      ...SEED_GROUP_DETAIL,
      members: [
        SEED_GROUP_DETAIL.members[0],
        mediaMember("image-1", "image_path", stored, signature),
      ],
    });

    await mockDatasetSeedGroups(page, detailFor(opened));
    await page.route("**/api/datasets/seeds/seed-group-1**", async (route) => {
      if (mode === "hold") {
        await held;
        try {
          await route.fulfill({
            status: 200,
            contentType: "application/json",
            body: JSON.stringify(detailFor(olderRefresh)),
          });
        } catch {
          // The seed group was closed, so the browser aborted this refresh.
        }
        return;
      }
      const signature = mode === "reopened" ? reopened : opened;
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify(detailFor(signature)),
      });
    });
    await page.context().route("https://account.blob.core.windows.net/**", async (route) => {
      if (route.request().url().includes("sig=newly-opened")) {
        await route.fulfill({
          status: 200,
          contentType: "image/png",
          body: Buffer.from(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==",
            "base64",
          ),
        });
        return;
      }
      await route.fulfill({ status: 403, contentType: "text/plain", body: "expired" });
    });

    await page.goto(`/datasets/detail?dataset_name=${encodeURIComponent(DATASET.dataset_name)}&seed_group=seed-group-1`);
    const detail = page.getByRole("region", { name: "Seed group detail" });
    await detail.getByRole("button", { name: "Show image preview" }).click();
    await expect(detail.getByText(/Image failed to load/)).toBeVisible();

    mode = "hold";
    const refreshStarted = page.waitForRequest((request) => request.url().includes("/api/datasets/seeds/seed-group-1"));
    await detail.getByRole("button", { name: "Retry image" }).click();
    await refreshStarted;

    mode = "reopened";
    await page.getByRole("button", { name: "Close details" }).click();
    await expect(detail).toHaveCount(0);
    await openDetails(page, "alpha");
    await expect(detail.getByText("prompt body kept")).toBeVisible();
    await detail.getByRole("button", { name: "Show image preview" }).click();
    const image = detail.locator("img");
    await expect(image).toHaveAttribute("src", reopened);

    releaseHeld();
    await page.waitForLoadState("networkidle");
    await expect(image).toHaveAttribute("src", reopened);
    await expect(page.getByText("Couldn't refresh the link.")).toHaveCount(0);
    await expect(page.getByRole("button", { name: "Retry row" })).toHaveCount(0);
  });

  test("keeps Hide unobstructed while an image preview loads", async ({ page }) => {
    const portrait = readFileSync(new URL("./fixtures/portrait-600x1200.png", import.meta.url));
    let finishLoad: () => void = () => {};
    const loading = new Promise<void>((resolve) => { finishLoad = resolve; });
    await mockDatasetSeedGroups(page, {
      ...SEED_GROUP_DETAIL,
      members: [mediaMember("image-1", "image_path", "/dbdata/portrait.png", "/api/media?path=portrait.png")],
    });
    await page.route("**/api/media**", async (route) => {
      await loading;
      await route.fulfill({ status: 200, contentType: "image/png", body: portrait });
    });

    await page.goto(`/datasets/detail?dataset_name=${encodeURIComponent(DATASET.dataset_name)}&seed_group=seed-group-1`);
    const detail = page.getByRole("region", { name: "Seed group detail" });
    try {
      await detail.getByRole("button", { name: "Show image preview" }).click();
      const hide = detail.getByRole("button", { name: "Hide image preview" });
      const progress = detail.getByRole("progressbar");
      await expect(progress).toBeVisible();
      const hideBox = await hide.boundingBox();
      const progressBox = await progress.boundingBox();
      if (!hideBox || !progressBox) throw new Error("Visible preview controls have no bounds");
      expect(progressBox.y).toBeGreaterThanOrEqual(hideBox.y + hideBox.height);
      await hide.click({ position: { x: hideBox.width / 2, y: hideBox.height * 0.75 } });
      await expect(detail.getByRole("button", { name: "Show image preview" })).toBeVisible();
      await expect(detail.locator("img")).toHaveCount(0);
    } finally {
      finishLoad();
      await page.unrouteAll({ behavior: "wait" });
    }
  });

  test("keeps a portrait image above its stored value at desktop and mobile widths", async ({ page }) => {
    const portrait = readFileSync(new URL("./fixtures/portrait-600x1200.png", import.meta.url));
    await mockDatasetSeedGroups(page, {
      ...SEED_GROUP_DETAIL,
      members: [
        SEED_GROUP_DETAIL.members[0],
        mediaMember("image-1", "image_path", "/dbdata/seed-prompt-entries/portrait.png", "/api/media?path=%2Fdbdata%2Fseed-prompt-entries%2Fportrait.png"),
      ],
    });
    await page.route("**/api/media**", async (route) => {
      await route.fulfill({ status: 200, contentType: "image/png", body: portrait });
    });

    await page.goto(`/datasets/detail?dataset_name=${encodeURIComponent(DATASET.dataset_name)}&seed_group=seed-group-1`);
    for (const width of [1280, 390]) {
      await page.setViewportSize({ width, height: 900 });
      const detail = page.getByRole("region", { name: "Seed group detail" });
      await detail.getByRole("button", { name: "Show image preview" }).click();
      const image = detail.getByRole("img", { name: "image seed" });
      const value = detail.getByTestId("seed-value-image-1");
      await image.scrollIntoViewIfNeeded();
      await expect.poll(() => image.evaluate((element: HTMLImageElement) => (
        element.naturalWidth === 600
        && element.naturalHeight === 1200
        && element.getBoundingClientRect().height > 100
      ))).toBe(true);
      const layout = await image.evaluate((element) => {
        const stored = element.ownerDocument.querySelector("[data-testid='seed-value-image-1']");
        if (!stored) throw new Error("Stored value is missing");
        const imageBox = element.getBoundingClientRect();
        const valueBox = stored.getBoundingClientRect();
        return {
          imageHeight: imageBox.height,
          imageBottom: imageBox.bottom,
          valueTop: valueBox.top,
        };
      });
      expect(layout.imageHeight).toBeGreaterThan(100);
      expect(layout.imageHeight).toBeLessThanOrEqual(404);
      expect(layout.valueTop).toBeGreaterThanOrEqual(layout.imageBottom - 1);
      await expect(value).toBeVisible();
      await detail.getByRole("button", { name: "Hide image preview" }).click();
    }
  });
});
