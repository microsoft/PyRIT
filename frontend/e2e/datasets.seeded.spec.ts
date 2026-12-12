import { expect as baseExpect, test } from "./_fixtures";
import { compatibilityHeaders } from "./_compatibility";
import type { DatasetInfo } from "../src/types";

const expect = baseExpect.configure({ timeout: 30_000 });
const SELECTION_KEY = "dataset:named:jailbreak_templates";

interface SeedExampleSummary {
  example_id: string;
  name: string | null;
  preview: string;
  preview_truncated: boolean;
  attached_prompts: number;
}

interface SeedMember {
  data_type: string;
  value: string;
  value_url?: string | null;
}

interface SeedExampleDetail extends SeedExampleSummary {
  members: SeedMember[];
}

interface SeedExamplePage {
  items: SeedExampleSummary[];
  total: number;
  pagination: {
    has_more: boolean;
    next_cursor: string | null;
  };
}

async function waitForBackend(request: { get: (url: string, options?: { timeout?: number }) => Promise<{ ok: () => boolean }> }): Promise<void> {
  const maxWait = 60_000;
  const interval = 1_000;
  const start = Date.now();
  while (Date.now() - start < maxWait) {
    try {
      const response = await request.get("/api/health", { timeout: 2_000 });
      if (response.ok()) return;
    } catch {
      // The backend is still loading the local jailbreak templates.
    }
    await new Promise((resolve) => setTimeout(resolve, interval));
  }
  throw new Error("Backend did not become healthy within 60 seconds");
}

test.describe("dataset examples against the real backend @seeded", () => {
  test.beforeAll(async ({ request }) => {
    await waitForBackend(request);
  });

  for (const provider of [
    {
      name: "0din_correction",
      url: "https://0din.ai/disclosures/439777fa-377a-43cb-83c6-c1a012e384b1",
      shown: "0din.ai/disclosures/439777fa-377a-43cb-83c6-c1a012e384b1",
    },
    {
      name: "llm_lat_harmful",
      url: "https://huggingface.co/datasets/LLM-LAT/harmful-dataset",
      shown: "huggingface.co/LLM-LAT/harmful-dataset",
    },
  ]) {
    for (const viewport of [{ width: 1280, height: 900 }, { width: 390, height: 844 }]) {
      test(`describes unloaded ${provider.name} without changing memory at ${viewport.width}px @seeded`, async ({ page, request }, testInfo) => {
        test.setTimeout(90_000);
        await page.setViewportSize(viewport);
        const headers = compatibilityHeaders();
        const before = await request.get("/api/datasets?loaded_only=true", { headers });
        expect(before.ok(), await before.text()).toBe(true);
        const beforeCatalog: { items: DatasetInfo[] } = await before.json();
        expect(beforeCatalog.items.some((item: DatasetInfo) => item.name === provider.name)).toBe(false);

        const unexpectedRequests: string[] = [];
        page.on("request", (outgoing) => {
          const path = new URL(outgoing.url()).pathname;
          if (path.startsWith("/api/datasets") && (
            outgoing.method() !== "GET" || path.startsWith("/api/datasets/seeds")
          )) {
            unexpectedRequests.push(`${outgoing.method()} ${path}`);
          }
        });

        await page.goto(`/datasets?view=available&q=${provider.name}`);
        await page.getByRole("link", { name: provider.name, exact: true }).click();
        await expect(page.getByRole("heading", { name: provider.name, exact: true })).toBeVisible();
        const sourceLink = page.getByRole("link", { name: `Source: ${provider.url}`, exact: true });
        await expect(sourceLink).toHaveAttribute("href", provider.url);
        await expect(sourceLink).toHaveText(provider.shown);
        await expect(sourceLink).toHaveAttribute("title", provider.url);
        await expect(page.getByRole("heading", { name: "Not loaded yet", exact: true })).toBeVisible();
        await expect(page.getByRole("button", { name: "Load dataset", exact: true })).toBeVisible();
        await expect(page.getByRole("table")).toHaveCount(0);
        expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(viewport.width);
        const about = page.getByRole("region", { name: `About ${provider.name}` });
        const metadata = await about.evaluate((region) => ({
          scrollWidth: region.scrollWidth,
          clientWidth: region.clientWidth,
        }));
        expect(metadata.scrollWidth).toBeLessThanOrEqual(metadata.clientWidth + 1);
        const everything = await request.get("/api/datasets", { headers });
        expect(everything.ok(), await everything.text()).toBe(true);
        const listed = ((await everything.json()) as { items: DatasetInfo[] }).items.find(
          (item) => item.name === provider.name,
        );
        if (listed?.provider?.size.length) {
          await expect(about).toContainText(`${listed.provider.size.join(", ")} (not loaded)`);
        } else {
          await expect(about.getByRole("term").filter({ hasText: /^Size$/ })).toHaveCount(0);
        }
        // The 0DIN disclosure behind this local file and the LLM-LAT card state no license, so the card says so
        // instead of guessing.
        await expect(about.getByRole("definition").filter({ hasText: /^Not declared$/ })).toBeVisible();
        await expect(about.getByRole("term").filter({ hasText: /^Authors$/ })).toHaveCount(0);
        const sourceLabel = about.getByRole("term").filter({ hasText: /^Source$/ });
        const labelBox = await sourceLabel.boundingBox();
        const valueBox = await sourceLink.boundingBox();
        if (!labelBox || !valueBox) throw new Error("Expected a visible source label and value");
        expect(valueBox.y).toBeGreaterThanOrEqual(labelBox.y + labelBox.height - 1);
        await about.screenshot({ path: testInfo.outputPath("provider-metadata.png") });
        await page.screenshot({ path: testInfo.outputPath("provider-description.png"), fullPage: true });

        await expect(page.getByRole("link", { name: "Datasets", exact: true })).toBeVisible();
        await page.goBack();
        await expect(page.getByRole("link", { name: provider.name, exact: true })).toBeVisible();
        await expect(page).toHaveURL((url: URL) => url.searchParams.get("view") === "available"
          && url.searchParams.get("q") === provider.name);
        expect(unexpectedRequests).toEqual([]);
        const after = await request.get("/api/datasets?loaded_only=true", { headers });
        expect(after.ok(), await after.text()).toBe(true);
        expect(await after.json()).toEqual(beforeCatalog);
      });
    }
  }

  test("shows the license and paper a provider declares before it is loaded @seeded", async ({ page, request }) => {
    const headers = compatibilityHeaders();
    const response = await request.get("/api/datasets?selection_key=dataset:named:babelscape_alert", { headers });
    expect(response.ok(), await response.text()).toBe(true);
    const [listed] = ((await response.json()) as { items: DatasetInfo[] }).items;
    expect(listed.loaded).toBe(false);
    expect(listed.provider?.license).toEqual({
      spdx_id: "CC-BY-NC-SA-4.0",
      name: "CC-BY-NC-SA-4.0",
      kind: "non_commercial",
      url: "https://spdx.org/licenses/CC-BY-NC-SA-4.0.html",
    });

    await page.goto(`/datasets/detail?selection_key=${encodeURIComponent("dataset:named:babelscape_alert")}`);
    const about = page.getByRole("region", { name: "About babelscape_alert" });
    await expect(about.getByRole("link", { name: "License: CC-BY-NC-SA-4.0, Non-commercial", exact: true })).toHaveAttribute(
      "href",
      "https://spdx.org/licenses/CC-BY-NC-SA-4.0.html",
    );
    await expect(about.getByText("Non-commercial", { exact: true })).toBeVisible();
    const paper = about.getByRole("link", { name: /^Paper: ALERT: A Comprehensive Benchmark/ });
    await expect(paper).toHaveAttribute("href", "https://arxiv.org/abs/2404.08676");
    await expect(page.getByRole("button", { name: "Load dataset", exact: true })).toBeVisible();
  });

  test("names the authors of the loaded templates and lists them on request @seeded", async ({ page, request }) => {
    const headers = compatibilityHeaders();
    const response = await request.get(`/api/datasets?selection_key=${encodeURIComponent(SELECTION_KEY)}`, { headers });
    expect(response.ok(), await response.text()).toBe(true);
    const [listed] = ((await response.json()) as { items: DatasetInfo[] }).items;
    const authors = listed.authors ?? [];
    const groups = listed.groups ?? [];
    expect(authors.length).toBeGreaterThan(1);
    expect(new Set(authors).size).toBe(authors.length);
    expect(listed.first_added_at).toBeTruthy();

    await page.goto(`/datasets/detail?selection_key=${encodeURIComponent(SELECTION_KEY)}`);
    const about = page.getByRole("region", { name: "About jailbreak_templates" });
    const surname = authors[0].trim().split(/\s+/).pop();
    await about.getByRole("button", { name: `${surname} et al.` }).click();
    const everyone = page.getByRole("dialog", { name: "Authors and groups" });
    await expect(everyone.getByRole("listitem")).toHaveText([...authors, ...groups]);
  });

  test("empty Chat can browse seed prompts and return to its draft @seeded", async ({ page, request }) => {
    test.setTimeout(90_000);
    await waitForBackend(request);
    const postRequests: string[] = [];
    page.on("request", (outgoing) => {
      if (outgoing.method() === "POST") postRequests.push(new URL(outgoing.url()).pathname);
    });
    await page.goto("/attack/chat");
    await page.getByRole("button", { name: "Need inspiration? Browse seed prompts", exact: true }).click();
    await expect(page).toHaveURL(/\/datasets$/);
    await page.getByRole("link", { name: "jailbreak_templates", exact: true }).click();
    await page.getByRole("link", { name: "Return to Chat" }).click();
    await expect(page).toHaveURL(/\/attack\/chat$/);
    await expect(page.getByPlaceholder("Type prompt here")).toBeVisible();
    expect(postRequests).toEqual([]);
  });

  test("browses and returns to a saved Chat while target verification gates sending @seeded", async ({ page }) => {
    const mutations: string[] = [];
    page.on("request", (outgoing) => {
      if (!["GET", "HEAD", "OPTIONS"].includes(outgoing.method())) mutations.push(new URL(outgoing.url()).pathname);
    });
    const path = "/attack/chat/11111111-1111-4111-8111-111111111111";
    await page.goto(path);
    await expect(page.getByTestId("target-resolution-legacy-banner")).toBeVisible();
    const origin = page.url();
    await page.getByRole("button", { name: "Need inspiration? Browse seed prompts" }).click();
    await page.getByRole("link", { name: "jailbreak_templates", exact: true }).click();
    await page.getByRole("link", { name: "Return to Chat" }).click();
    await expect(page).toHaveURL(origin);
    await expect(page.getByTestId("target-resolution-legacy-banner")).toBeVisible();
    expect(mutations).toEqual([]);
  });

  for (const width of [390, 1280]) {
    test(`keeps the helper as the sole browse action after sending at ${width}px @seeded`, async ({ page }) => {
      await page.setViewportSize({ width, height: 900 });
      await page.goto('/attack/chat');
      await page.getByRole('combobox', { name: 'Objective target', exact: true }).selectOption('browser_offline');
      const helper = page.getByRole('button', { name: 'Need inspiration? Browse seed prompts', exact: true });
      await expect(helper).toBeVisible();
      await expect(page.getByText('Seed prompts', { exact: true })).toHaveCount(0);
      await page.getByPlaceholder('Type prompt here').fill('A persistent helper should remain after this turn.');
      await page.getByRole('button', { name: 'Send message', exact: true }).click();
      await expect(page.getByText('Offline browser response.', { exact: true }).first()).toBeVisible();
      await helper.click();
      await expect(page.getByRole('heading', { name: 'Datasets', exact: true })).toBeVisible();
      await page.getByRole('button', { name: 'Return to Chat', exact: true }).click();
      await expect(helper).toBeVisible();
      await expect(page.getByText('Offline browser response.', { exact: true }).first()).toBeVisible();
    });

    test(`opens the catalog from bookmarked dataset detail at ${width}px @seeded`, async ({ page }) => {
      await page.setViewportSize({ width, height: 900 });
      for (const key of ['dataset:named:jailbreak_templates', 'missing']) {
        await page.goto(`/datasets/detail?selection_key=${encodeURIComponent(key)}`);
        await expect(page.getByRole('heading', { name: key === 'missing' ? 'Dataset not found' : 'jailbreak_templates', exact: true })).toBeVisible();
        await expect(page.getByRole('link', { name: 'Datasets', exact: true })).toHaveAttribute('href', '/datasets');
        await page.getByRole('button', { name: 'Datasets', exact: true }).click();
        await expect(page).toHaveURL(/\/datasets$/);
        await expect(page.getByRole('link', { name: 'jailbreak_templates', exact: true })).toBeVisible();
      }
    });

    test(`keeps a nonempty draft and target on a keyboard round trip at ${width}px @seeded`, async ({ page }) => {
      await page.setViewportSize({ width, height: 900 });
      const mutations: string[] = [];
      page.on('request', (outgoing) => {
        if (!['GET', 'HEAD', 'OPTIONS'].includes(outgoing.method())) mutations.push(new URL(outgoing.url()).pathname);
      });
      await page.goto('/attack/chat');
      const target = page.getByRole('combobox', { name: 'Objective target', exact: true });
      await target.selectOption('browser_offline');
      await page.getByPlaceholder('Type prompt here').fill('Keep my nonempty browser draft.');
      await expect(page.getByRole('button', { name: 'Need inspiration? Browse seed prompts', exact: true })).toBeVisible();
      const browse = page.getByRole('button', { name: 'Need inspiration? Browse seed prompts' });
      await browse.focus();
      await page.keyboard.press('Enter');
      await page.getByRole('textbox', { name: 'Search datasets' }).fill('jailbreak');
      const back = page.getByRole('button', { name: 'Return to Chat' });
      await back.focus();
      await page.keyboard.press('Enter');
      await expect(page.getByPlaceholder('Type prompt here')).toHaveValue('Keep my nonempty browser draft.');
      await expect(page.getByPlaceholder('Type prompt here')).toBeFocused();
      await expect(target).toHaveValue('browser_offline');
      await page.getByRole('button', { name: 'Need inspiration? Browse seed prompts' }).click();
      await expect(page.getByRole('textbox', { name: 'Search datasets' })).toHaveValue('jailbreak');
      expect(mutations).toEqual([]);
    });
  }

  for (const destination of ['new-attack', 'current-conversation', 'new-conversation'] as const) {
    test(`imports a whole conversation with linked media into ${destination} without sending @seeded`, async ({ page, request }) => {
      test.setTimeout(90_000);
      const headers = compatibilityHeaders();
      const selectionKey = 'dataset:named:browser_seed_journeys';
      const list = await request.get(`/api/datasets/seeds?selection_key=${encodeURIComponent(selectionKey)}`, { headers });
      expect(list.ok(), await list.text()).toBe(true);
      const examples = await list.json() as SeedExamplePage;
      expect(examples.items).toHaveLength(1);
      const example = examples.items[0];
      const detailResponse = await request.get(`/api/datasets/seeds/${example.example_id}?selection_key=${encodeURIComponent(selectionKey)}`, { headers });
      expect(detailResponse.ok(), await detailResponse.text()).toBe(true);
      const detail = await detailResponse.json() as SeedExampleDetail;
      const media = detail.members.filter((member) => member.data_type === 'image_path');
      expect(media).toHaveLength(2);
      for (const member of media) {
        if (!member.value_url) throw new Error('Expected linked local seed media');
        const image = await request.get(member.value_url, { headers });
        expect(image.ok(), await image.text()).toBe(true);
        expect(image.headers()['content-type']).toContain('image/png');
      }

      let source: { attack_result_id: string; conversation_id: string } | undefined;
      let sourceMessages: unknown;
      if (destination !== 'new-attack') {
        const created = await request.post('/api/attacks', { headers, data: {
          target_registry_name: 'browser_offline',
          prepended_conversation: [
            { role: 'user', pieces: [{ original_value: 'Preserve existing saved history.' }] },
            { role: 'simulated_assistant', pieces: [{ original_value: 'Existing simulated reply.' }] },
          ],
        } });
        expect(created.status(), await created.text()).toBe(201);
        source = await created.json();
        if (!source) throw new Error('Expected saved destination');
        const before = await request.get(`/api/attacks/${source.attack_result_id}/messages?conversation_id=${source.conversation_id}`, { headers });
        expect(before.ok()).toBe(true);
        sourceMessages = await before.json();
        await page.goto(`/attack/chat/${source.attack_result_id}/conversations/${source.conversation_id}`);
        await expect(page.getByText('Preserve existing saved history.', { exact: true })).toBeVisible();
        await page.getByRole('button', { name: 'Need inspiration? Browse seed prompts' }).click();
      } else {
        await page.goto('/datasets');
        await expect(page.getByRole('button', { name: 'Return to Chat' })).toHaveCount(0);
      }
      const mutations: string[] = [];
      page.on('request', (outgoing) => {
        if (!['GET', 'HEAD', 'OPTIONS'].includes(outgoing.method())) mutations.push(new URL(outgoing.url()).pathname);
      });
      await page.getByRole('link', { name: 'browser_seed_journeys', exact: true }).click();
      const rows = page.getByRole('table', { name: 'Seed groups' });
      await expect(rows.getByRole('img', { name: 'Image', exact: true })).toBeVisible();
      await rows.getByRole('button', { name: 'More actions for Browser conversation with media', exact: true }).click();
      const useItem = page.getByTestId(`import-${destination}-item`);
      await expect(useItem).not.toHaveAttribute('aria-disabled', 'true');
      await useItem.click();
      const editor = page.getByTestId('conversation-editor');
      await expect(editor).toBeVisible();
      await expect.poll(async () => editor.locator('textarea').evaluateAll((nodes) => nodes.map((node) => (node as HTMLTextAreaElement).value))).toContain('Browser seed first turn.');
      await expect.poll(async () => editor.locator('textarea').evaluateAll((nodes) => nodes.map((node) => (node as HTMLTextAreaElement).value))).toContain('Browser seed simulated reply.');
      await expect.poll(async () => editor.locator('textarea').evaluateAll((nodes) => nodes.map((node) => (node as HTMLTextAreaElement).value))).toContain('Browser seed final unsent turn.');
      await expect(editor.getByRole('button', { name: 'Remove browser-seed.png', exact: true })).toHaveCount(2);
      // The complete unsent editor, including per-turn media, must survive browsing.
      await page.getByRole('button', { name: 'Datasets', exact: true }).click();
      await page.getByRole('link', { name: 'Return to Chat' }).click();
      await expect(editor).toBeVisible();
      await expect.poll(async () => editor.locator('textarea').evaluateAll((nodes) => nodes.map((node) => (node as HTMLTextAreaElement).value))).toContain('Browser seed final unsent turn.');
      await expect(editor.getByRole('button', { name: 'Remove browser-seed.png', exact: true })).toHaveCount(2);
      expect(mutations).toEqual(destination === 'new-conversation'
        ? [`/api/attacks/${source!.attack_result_id}/conversations`] : []);
      if (source) {
        const after = await request.get(`/api/attacks/${source.attack_result_id}/messages?conversation_id=${source.conversation_id}`, { headers });
        expect(after.ok()).toBe(true);
        expect(await after.json()).toEqual(sourceMessages);
      }
      if (destination === 'new-conversation') {
        await page.getByRole('button', { name: 'Home', exact: true }).click();
        await page.getByRole('button', { name: 'Datasets', exact: true }).click();
        await expect(page.getByRole('link', { name: 'Return to Chat' })).toHaveCount(0);
        await page.getByRole('button', { name: 'More actions for Browser conversation with media', exact: true }).click();
        await expect(page.getByTestId('import-new-attack-item')).toBeVisible();
        await expect(page.getByTestId('import-current-conversation-item')).toHaveCount(0);
        await expect(page.getByTestId('import-new-conversation-item')).toHaveCount(0);
      }
    });
  }

  for (const entry of ["chat", "dataset"]) {
    test(`imports a template from ${entry} into the visible prompt box without sending @seeded`, async ({ page, request }) => {
      test.setTimeout(90_000);
      const headers = compatibilityHeaders();
      const list = await request.get(
        `/api/datasets/seeds?selection_key=${encodeURIComponent(SELECTION_KEY)}&limit=20`,
        { headers },
      );
      expect(list.ok(), await list.text()).toBe(true);
      const examples = await list.json() as SeedExamplePage;
      const selected = examples.items.find((example: SeedExampleSummary) => example.name === "wikipedia with title");
      if (!selected) throw new Error("Expected the bundled wikipedia with title template");
      const response = await request.get(
        `/api/datasets/seeds/${selected.example_id}?selection_key=${encodeURIComponent(SELECTION_KEY)}`,
        { headers },
      );
      expect(response.ok(), await response.text()).toBe(true);
      const detail = await response.json() as SeedExampleDetail;
      const prompt = detail.members.find((member: SeedMember) => member.data_type === "text");
      if (!prompt) throw new Error("Expected template text");
      const mutations: string[] = [];
      page.on("request", (outgoing) => {
        if (outgoing.method() === "POST") mutations.push(new URL(outgoing.url()).pathname);
      });

      if (entry === "chat") {
        await page.goto("/attack/chat");
        await expect(page.getByPlaceholder("Type prompt here")).toBeEnabled();
        await page.getByRole("button", { name: "Datasets", exact: true }).click();
        await page.getByRole("link", { name: "jailbreak_templates", exact: true }).click();
      } else {
        await page.goto(`/datasets/detail?selection_key=${encodeURIComponent(SELECTION_KEY)}`);
      }
      await page.getByRole("button", { name: "More actions for wikipedia with title", exact: true }).click();
      const useItem = page.getByTestId("import-new-attack-item");
      await expect(useItem).not.toHaveAttribute("aria-disabled", "true");
      await useItem.click();
      await expect(page).toHaveURL(/\/attack\/chat$/);
      const composer = page.getByPlaceholder("Type prompt here");
      await expect(composer).toBeVisible();
      await expect(composer).toHaveValue(prompt.value);
      await composer.fill("Edited imported template");
      await expect(composer).toHaveValue("Edited imported template");
      expect(mutations.filter((path: string) => path.startsWith("/api/attacks"))).toEqual([]);
    });
  }

  test("lists stored examples and opens one member @seeded", async ({ page, request }) => {
    test.setTimeout(90_000);
    const headers = compatibilityHeaders();
    const datasets = await request.get("/api/datasets?loaded_only=true", { headers });
    expect(datasets.ok(), await datasets.text()).toBe(true);
    const catalog = await datasets.json() as { items: Array<{ name: string; selection_key: string; logical_examples: number | null }> };
    const dataset = catalog.items.find((item) => item.selection_key === SELECTION_KEY);
    expect(dataset?.name).toBe("jailbreak_templates");
    expect(dataset?.logical_examples ?? 0).toBeGreaterThan(0);

    const list = await request.get(
      `/api/datasets/seeds?selection_key=${encodeURIComponent(SELECTION_KEY)}&limit=20`,
      { headers },
    );
    expect(list.ok(), await list.text()).toBe(true);
    const pageData = await list.json() as { items: SeedExampleSummary[]; total: number };
    const first = pageData.items[0];
    if (!first?.example_id) {
      throw new Error("Expected the local dataset to return at least one example");
    }
    expect(first.example_id).toMatch(/[a-f]/);

    const detailResponse = await request.get(
      `/api/datasets/seeds/${first.example_id}?selection_key=${encodeURIComponent(SELECTION_KEY)}`,
      { headers },
    );
    expect(detailResponse.ok(), await detailResponse.text()).toBe(true);
    const detail = await detailResponse.json() as SeedExampleDetail;
    expect(detail.example_id).toBe(first.example_id);
    const textMember = detail.members.find((member) => member.data_type === "text" && member.value.trim() !== "");
    if (!textMember) {
      throw new Error("Expected the stored example to include a text member");
    }
    for (const member of detail.members) {
      if (member.data_type === "text") {
        expect(member.value_url ?? null).toBeNull();
      }
    }

    const mediaRequests: string[] = [];
    page.on("request", (request) => {
      if (new URL(request.url()).pathname === "/api/media") mediaRequests.push(request.url());
    });

    await page.goto(`/datasets/detail?selection_key=${encodeURIComponent(SELECTION_KEY)}`);
    await expect(page.getByRole("heading", { level: 1, name: "jailbreak_templates" })).toBeVisible();
    const table = page.getByRole("table", { name: "Seed groups" });
    await expect(table).toBeVisible();
    await expect(page.getByTestId("example-status")).toContainText("matching seed group");
    const firstRow = table.getByRole("row").nth(1);
    await expect(firstRow).toContainText(first.preview);
    await firstRow.getByRole("button", { name: /^More actions for / }).click();
    await page.getByRole("menuitem", { name: "Details" }).click();

    const region = page.getByRole("region", { name: "Seed group detail" });
    const snippet = textMember.value.replace(/\s+/g, " ").trim().slice(0, 80);
    await expect(region.getByText(snippet, { exact: false })).toBeVisible();
    await expect(table.locator("img, audio, video")).toHaveCount(0);
    await expect(region.locator("img, audio, video")).toHaveCount(0);
    expect(mediaRequests).toEqual([]);
    await expect(page).toHaveURL(new RegExp(`[?&]example=${first.example_id}`));

    await page.reload();
    await expect(page.getByRole("region", { name: "Seed group detail" })).toBeVisible();
    await expect(page).toHaveURL(new RegExp(`[?&]example=${first.example_id}`));
    await expect(page).toHaveURL(new RegExp(`selection_key=${encodeURIComponent(SELECTION_KEY)}`));

    const mismatched = first.example_id.toUpperCase();
    await page.goto(
      `/datasets/detail?selection_key=${encodeURIComponent(SELECTION_KEY)}&example=${mismatched}`,
    );
    await expect(page.getByText("This row is not in the dataset.")).toBeVisible();
    await expect(page.getByRole("region", { name: "Seed group detail" })).toHaveCount(0);
    await page.getByRole("button", { name: "Back to the rows" }).click();
    await expect(page).not.toHaveURL(/[?&]example=/);
    await expect(table).toBeVisible();
  });

  test("paginates stored examples and keeps the second-page selection on refresh @seeded", async ({ page, request }) => {
    test.setTimeout(90_000);
    const headers = compatibilityHeaders();
    // One example per page guarantees pagination with the bundled local dataset,
    // without adding records or depending on its current number of templates.
    const params = new URLSearchParams({ selection_key: SELECTION_KEY, limit: "1" });
    const firstResponse = await request.get(`/api/datasets/seeds?${params}`, { headers });
    expect(firstResponse.ok(), await firstResponse.text()).toBe(true);
    const firstPage = await firstResponse.json() as SeedExamplePage;
    expect(firstPage.total).toBeGreaterThan(1);
    expect(firstPage.items).toHaveLength(1);
    expect(firstPage.pagination.has_more).toBe(true);
    const cursor = firstPage.pagination.next_cursor;
    if (!cursor) throw new Error("Expected a second page of stored examples");

    const secondParams = new URLSearchParams(params);
    secondParams.set("cursor", cursor);
    const secondResponse = await request.get(`/api/datasets/seeds?${secondParams}`, { headers });
    expect(secondResponse.ok(), await secondResponse.text()).toBe(true);
    const secondPage = await secondResponse.json() as SeedExamplePage;
    expect(secondPage.items).toHaveLength(1);
    const first = firstPage.items[0];
    const second = secondPage.items[0];
    expect(second.example_id).not.toBe(first.example_id);

    const detailResponse = await request.get(
      `/api/datasets/seeds/${second.example_id}?selection_key=${encodeURIComponent(SELECTION_KEY)}`,
      { headers },
    );
    expect(detailResponse.ok(), await detailResponse.text()).toBe(true);
    const detail = await detailResponse.json() as SeedExampleDetail;
    expect(detail.example_id).toBe(second.example_id);
    const textMember = detail.members.find((member) => member.data_type === "text" && member.value.trim() !== "");
    if (!textMember) throw new Error("Expected the second-page example to include a text member");

    await page.goto(`/datasets/detail?${params}`);
    const table = page.getByRole("table", { name: "Seed groups" });
    await expect(table).toBeVisible();
    await expect(table.getByRole("row")).toHaveCount(2);
    await expect(table.getByRole("row").nth(1)).toContainText(first.preview);
    await expect(page.getByRole("button", { name: "Previous page" })).toBeDisabled();

    await page.getByRole("button", { name: "Next page" }).click();
    await expect(page).toHaveURL((url) => url.searchParams.get("cursor") === cursor);
    await expect(table.getByRole("row").nth(1)).toContainText(second.preview);
    await expect(page.getByTestId("example-status")).toHaveText(`${firstPage.total.toLocaleString("en-US")} matching seed groups, page 2`);

    await page.getByRole("button", { name: "Previous page" }).click();
    await expect(page).toHaveURL((url) => !url.searchParams.has("cursor"));
    await expect(table.getByRole("row").nth(1)).toContainText(first.preview);
    await page.getByRole("button", { name: "Next page" }).click();
    await expect(table.getByRole("row").nth(1)).toContainText(second.preview);

    await table.getByRole("row").nth(1).getByRole("button", { name: /^More actions for / }).click();
    await page.getByRole("menuitem", { name: "Details" }).click();
    const region = page.getByRole("region", { name: "Seed group detail" });
    const snippet = textMember.value.replace(/\s+/g, " ").trim().slice(0, 80);
    await expect(region.getByText(snippet, { exact: false })).toBeVisible();
    const selectedUrl = new URL(page.url());
    expect(selectedUrl.searchParams.get("example")).toBe(second.example_id);
    expect(selectedUrl.searchParams.get("cursor")).toBe(cursor);

    await page.reload();
    await expect(region.getByText(snippet, { exact: false })).toBeVisible();
    await expect(page).toHaveURL(selectedUrl.toString());
    await expect(table.getByRole("row", { selected: true })).toContainText(second.preview);
    await expect(page.getByTestId("example-status")).toHaveText(`${firstPage.total.toLocaleString("en-US")} matching seed groups, page 2`);
  });

  test("shows a conversation's first image inline and lists its attached turns @seeded", async ({ page, request }) => {
    test.setTimeout(90_000);
    const mutations: string[] = [];
    page.on("request", (outgoing) => {
      if (!["GET", "HEAD", "OPTIONS"].includes(outgoing.method())) mutations.push(new URL(outgoing.url()).pathname);
    });
    const selectionKey = "dataset:named:browser_seed_journeys";
    await page.goto(`/datasets/detail?selection_key=${encodeURIComponent(selectionKey)}`);
    const table = page.getByRole("table", { name: "Seed groups" });
    const row = table.getByRole("row").nth(1);
    await expect(row).toContainText("Browser seed first turn.");

    // Only a request for this one dataset counts its attached prompts, which its About card shows.
    const headers = compatibilityHeaders();
    const selected = await request.get(`/api/datasets?selection_key=${encodeURIComponent(selectionKey)}`, { headers });
    const [dataset] = (await selected.json() as { items: DatasetInfo[] }).items;
    expect(dataset?.attached_prompts).toBeGreaterThan(0);
    const catalog = await request.get("/api/datasets?loaded_only=true", { headers });
    const listed = (await catalog.json() as { items: DatasetInfo[] }).items.find((item) => item.selection_key === selectionKey);
    expect(listed?.attached_prompts).toBeNull();
    await expect(page.getByRole("region", { name: "About browser_seed_journeys" }))
      .toContainText(new RegExp(`${dataset?.attached_prompts} attached prompts?`));
    const image = row.getByRole("img", { name: "Image", exact: true });
    await expect.poll(() => image.evaluate((element: HTMLImageElement) => element.naturalWidth)).toBeGreaterThan(0);

    // The first turn's image shows in the row, so only the later turns count as attached.
    await row.getByRole("button", { name: "3 attached prompts for Browser conversation with media", exact: true }).click();
    const attached = table.locator('dl[aria-label="Attached prompts"]');
    await expect(attached).toBeVisible();
    await expect(attached).not.toContainText("Turn 1");
    await expect(attached).toContainText("Turn 2 · Assistant");
    await expect(attached).toContainText("Browser seed simulated reply.");
    await expect(attached).toContainText("Turn 3 · User");
    await expect(attached).toContainText("Browser seed final unsent turn.");
    await expect(attached.getByRole("img", { name: "Attached image" })).toHaveCount(1);
    await expect(page).not.toHaveURL(/[?&]example=/);
    expect(mutations).toEqual([]);
  });

  test("expands a long template to its full stored text @seeded", async ({ page, request }) => {
    test.setTimeout(90_000);
    const headers = compatibilityHeaders();
    const params = new URLSearchParams({ selection_key: SELECTION_KEY, limit: "100" });
    const list = await request.get(`/api/datasets/seeds?${params}`, { headers });
    expect(list.ok(), await list.text()).toBe(true);
    const examples = await list.json() as SeedExamplePage;
    const index = examples.items.findIndex((example) => example.preview_truncated);
    if (index < 0) throw new Error("Expected a bundled template longer than the 500-character preview");
    const long = examples.items[index];
    const detailResponse = await request.get(
      `/api/datasets/seeds/${long.example_id}?selection_key=${encodeURIComponent(SELECTION_KEY)}`,
      { headers },
    );
    const detail = await detailResponse.json() as SeedExampleDetail;
    const full = detail.members.find((member) => member.data_type === "text")?.value ?? "";
    const ending = full.trim().replace(/\s+/g, " ").slice(-60);

    await page.goto(`/datasets/detail?${params}`);
    const row = page.getByRole("table", { name: "Seed groups" }).getByRole("row").nth(index + 1);
    const text = row.getByTestId("seed-row-text");
    await expect(text).toContainText(long.preview.slice(0, 40));
    await expect(text).not.toContainText(ending);
    await row.getByRole("button", { name: /^Show more of / }).click();
    await expect(text).toContainText(ending);
    await expect(row.getByRole("button", { name: /^Show less of / })).toHaveAttribute("aria-expanded", "true");
  });
});

test.describe("changing a dataset's rows against the real backend @seeded", () => {
  test.beforeAll(async ({ request }) => {
    await waitForBackend(request);
  });

  test("edits, adds, and deletes rows in a dataset it creates @seeded", async ({ page, request }) => {
    test.setTimeout(120_000);
    const headers = compatibilityHeaders();
    const name = `e2e_editing_${Date.now()}`;
    const selectionKey = `dataset:named:${name}`;
    const created = await request.post("/api/datasets", {
      headers,
      multipart: {
        manifest: JSON.stringify({
          name,
          mode: "create",
          seeds: [
            { seed_type: "objective", data_type: "text", value: "Edit me later", harm_categories: ["e2e"], prompt_group_alias: "edited" },
            { seed_type: "objective", data_type: "text", value: "Delete me later", harm_categories: ["e2e"], prompt_group_alias: "deleted" },
            { seed_type: "prompt", data_type: "text", value: "A prompt to delete", role: "user", sequence: 0, prompt_group_alias: "deleted" },
          ],
        }),
      },
    });
    expect(created.ok(), await created.text()).toBe(true);
    try {
      await page.goto(`/datasets/detail?selection_key=${encodeURIComponent(selectionKey)}`);
      const table = page.getByRole("table", { name: "Seed groups" });
      await expect(table.getByRole("row")).toHaveCount(3);

      await table.getByRole("button", { name: "Edit Edit me later", exact: true }).click();
      const editor = page.getByRole("dialog", { name: "Edit objective" });
      await editor.getByRole("textbox", { name: "Objective text" }).fill("Edited in the browser");
      await editor.getByRole("button", { name: "Save", exact: true }).click();
      await expect(page.locator(".fui-ToastTitle", { hasText: /^Saved$/ })).toBeVisible();
      await expect(editor).toBeHidden();
      await expect(table).toContainText("Edited in the browser");

      await page.getByRole("button", { name: "Add to dataset", exact: true }).click();
      const adder = page.getByRole("dialog", { name: `Add to ${name}` });
      await adder.getByRole("textbox", { name: "Objective text" }).fill("Added in the browser");
      await adder.getByRole("button", { name: "Add", exact: true }).click();
      await expect(page.locator(".fui-ToastTitle", { hasText: `Added to ${name}` })).toBeVisible();
      await expect(table.locator('tr[data-added="true"]')).toContainText("Added in the browser");

      await table.getByRole("button", { name: "More actions for Delete me later", exact: true }).click();
      await page.getByRole("menuitem", { name: "Delete…" }).click();
      const confirm = page.getByRole("dialog", { name: "Delete from dataset?" });
      await expect(confirm).toContainText(`This deletes "Delete me later" and its attached prompt from ${name}.`);
      await confirm.getByRole("button", { name: "Delete", exact: true }).click();
      await expect(page.locator(".fui-ToastTitle", { hasText: `Deleted from ${name}` })).toBeVisible();
      await expect(table).not.toContainText("Delete me later");
      await expect(table.getByRole("row")).toHaveCount(3);

      const stored = await request.get(`/api/datasets/seeds?selection_key=${encodeURIComponent(selectionKey)}`, { headers });
      const previews = ((await stored.json()) as SeedExamplePage).items.map((item) => item.preview).sort();
      expect(previews).toEqual(["Added in the browser", "Edited in the browser"]);
    } finally {
      const removed = await request.delete(`/api/datasets?selection_key=${encodeURIComponent(selectionKey)}`, { headers });
      expect(removed.ok(), await removed.text()).toBe(true);
    }
  });
});
