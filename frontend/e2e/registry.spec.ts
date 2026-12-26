import { expect, test, type Locator, type Page } from "./_fixtures";
import { compatibilityHeaders, mockVersion } from "./_compatibility";
import { READY_RUNTIME } from "./_runtime";

test("creates and selects a runtime technique with the real backend @seeded", async ({ page, request }) => {
  test.setTimeout(120_000);
  const headers = compatibilityHeaders();
  for (const name of ["objective_scorer_chat", "adversarial_chat", "registry_local_objective"]) {
    const existing = await request.get(`/api/targets/${name}`, { headers });
    if (existing.status() === 404) {
      const created = await request.post("/api/targets", { headers, data:
        { name, type: "OpenAIChatTarget", auth_mode: "api_key", params: {
          endpoint: "http://127.0.0.1:9/v1", model_name: "local-test", api_key: "local-test-only",
        } } });
      expect(created.ok(), await created.text()).toBe(true);
    } else {
      expect(existing.ok(), await existing.text()).toBe(true);
    }
  }
  const warm = await request.get("/api/scenarios/catalog/airt.rapid_response", { headers });
  expect(warm.ok(), await warm.text()).toBe(true);
  const before = await warm.json();
  const name = `browser_${Date.now()}`;
  expect(before.all_techniques).not.toContain(name);
  const converterName = `${name}_b64`;
  const converter = await request.post("/api/converters", {
    headers, data: { name: converterName, type: "Base64Converter", params: {} },
  });
  expect(converter.ok(), await converter.text()).toBe(true);
  let replacementGeneration: string | undefined;
  await page.route("**/api/runtime", async (route) => {
    const response = await route.fetch();
    const readiness = await response.json();
    await route.fulfill({ json: { ...readiness, generation: replacementGeneration ?? readiness.generation } });
  });

  const promptRequests: string[] = [];
  const detailRequests: string[] = [];
  page.on("request", (outgoing) => {
    if (outgoing.method() === "POST" && /\/api\/(?:message-sends|attacks\/[^/]+\/messages|scenarios\/runs)(?:\/|\?|$)/.test(outgoing.url())) {
      promptRequests.push(outgoing.url());
    }
    if (outgoing.method() === "GET" && new URL(outgoing.url()).pathname === `/api/techniques/${name}`) {
      detailRequests.push(outgoing.url());
    }
  });
  await page.goto("/registry/techniques");
  await expect(page.getByRole("tab", { name: "Techniques" })).toHaveAttribute("aria-selected", "true");
  await expect(page.getByText("Named configurations of existing attack techniques", { exact: true })).toBeVisible();
  await expect(page.getByText(/Runtime only|No attack runs when you add a technique/)).toHaveCount(0);
  await expect(page.getByRole("table", { name: "Registered techniques" })).toBeVisible();
  for (const builtinName of ["crescendo_simulated", "tap"]) {
    const response = await request.get(`/api/techniques/${builtinName}`, { headers });
    expect(response.ok(), await response.text()).toBe(true);
    const builtin = await response.json();
    const toggle = page.getByRole("button", { name: `Identity for ${builtinName}`, exact: true });
    await toggle.click();
    const identity = page.getByRole("region", { name: `Identity for ${builtinName}`, exact: true });
    await expect(identity).toBeVisible();
    expect(await readIdentity(identity)).toEqual({ heading: "from_configuration", identifier: builtin.identifier });
    await expect(page.getByRole("dialog")).toHaveCount(0);
    await toggle.press("Enter");
    await expect(identity).toHaveCount(0);
  }
  await page.getByRole("button", { name: "New technique" }).click();
  await page.getByRole("textbox", { name: "Registry name" }).fill(name);
  await page.getByRole("textbox", { name: "Description" }).fill("Local browser technique");
  await page.getByRole("textbox", { name: "Tags" }).fill("browser_test");
  await page.getByRole("combobox", { name: "Attack type", exact: true }).selectOption("PromptSendingAttack");
  await expect(page.getByRole("dialog")).not.toContainText(/Implementation of|This form shows|Runtime only|prompt_normalizer/);
  await page.getByRole("spinbutton", { name: "max_attempts_on_failure", exact: true }).fill("0");
  const requestConverters = page.getByRole("combobox", { name: "Request converters", exact: true });
  for (let i = 0; i < 2; i++) {
    await requestConverters.click();
    await page.getByTestId(`converter-option-${converterName}`).click();
  }
  // The converter was created without saving it, so the technique can only be Temporary.
  await expect(page.getByRole("dialog").getByText(`Uses temporary converter '${converterName}'`)).toBeVisible();
  const create = page.waitForResponse((response) => response.url().endsWith("/api/techniques") && response.request().method() === "POST");
  await page.getByRole("button", { name: "Create as Temporary" }).click();
  const created = await create;
  expect(created.status()).toBe(201);
  const createdTechnique = await created.json();
  expect(createdTechnique.origin).toBe("temporary");
  const body = created.request().postDataJSON();
  expect(body).toMatchObject({
    name, type: "PromptSendingAttack", params: { max_attempts_on_failure: 0 },
    request_converters: [converterName, converterName], response_converters: [], persist: false,
  });
  expect(body).not.toHaveProperty("factory_options");
  expect(body).not.toHaveProperty("seed_technique");
  await expect(page.getByRole("dialog")).not.toBeVisible();
  await page.getByRole("textbox", { name: "Search techniques" }).fill(name);
  const identityToggle = page.getByRole("button", { name: `Identity for ${name}`, exact: true });
  await expect(identityToggle).toBeVisible();
  await identityToggle.click();
  const identity = page.getByRole("region", { name: `Identity for ${name}`, exact: true });
  await expect(identity).toBeVisible();
  expect(await readIdentity(identity)).toEqual({ heading: "temporary_technique", identifier: createdTechnique.identifier });
  expect(createdTechnique.identifier.kwargs).toMatchObject({ max_attempts_on_failure: 0 });
  await expect(page.getByRole("dialog")).toHaveCount(0);
  await identityToggle.press("Space");
  await expect(identity).toHaveCount(0);
  await expect(identityToggle).toBeFocused();
  expect(detailRequests).toEqual([]);

  let finishCreate: (() => void) | undefined;
  const pendingCreate = new Promise<void>((resolve) => { finishCreate = resolve; });
  let markCreateStarted: (() => void) | undefined;
  const createStarted = new Promise<void>((resolve) => { markCreateStarted = resolve; });
  const original = await request.get(`/api/techniques/${name}`, { headers });
  const originalTechnique = await original.json();
  await page.route("**/api/techniques", async (route) => {
    if (route.request().method() !== "POST") {
      await route.continue();
      return;
    }
    markCreateStarted?.();
    await pendingCreate;
    await route.fulfill({ status: 201, json: { ...originalTechnique, name: "old_runtime_response" } });
  });
  await page.getByRole("button", { name: "New technique" }).click();
  await page.getByRole("textbox", { name: "Registry name" }).fill("old_runtime_response");
  await page.getByRole("combobox", { name: "Attack type", exact: true }).selectOption("PromptSendingAttack");
  await page.getByRole("button", { name: "Save technique" }).click();
  await createStarted;
  replacementGeneration = "registry-replacement-test";
  await expect(page.getByRole("dialog")).not.toBeVisible();
  await expect(page.getByRole("button", { name: "New technique" })).toBeFocused();
  await expect(page.getByRole("table", { name: "Registered techniques" })).toBeVisible();
  const staleResponse = page.waitForResponse((response) => response.url().endsWith("/api/techniques") && response.request().method() === "POST");
  finishCreate?.();
  await staleResponse;
  await expect(page.getByRole("button", { name: "Identity for old_runtime_response", exact: true })).toHaveCount(0);

  const current = await request.get("/api/scenarios/catalog/airt.rapid_response", { headers });
  expect(current.ok(), await current.text()).toBe(true);
  const after = await current.json();
  expect(after.all_techniques).toContain(name);
  expect(after.default_techniques).toEqual(before.default_techniques);
  await page.goto("/scanner/launch/airt.rapid_response");
  const checkbox = page.getByRole("checkbox", { name, exact: true });
  await expect(checkbox).toBeVisible();
  await checkbox.check();
  await expect(checkbox).toBeChecked();
  expect(promptRequests).toEqual([]);
});

/** Reads an identity region, whose first line says where the entry comes from and whose rest is its identifier. */
async function readIdentity(identity: Locator): Promise<{ heading: string; identifier: unknown }> {
  const [heading = "", ...identifier] = (await identity.innerText()).split("\n");
  return { heading, identifier: JSON.parse(identifier.join("\n")) };
}

test("saves a technique from the New technique dialog and still lists it as saved after a reload @seeded", async ({ page, request }) => {
  const name = `saved_send_${Date.now()}`;
  await page.goto("/registry/techniques");
  await page.getByRole("button", { name: "New technique" }).click();
  const dialog = page.getByRole("dialog");
  await dialog.getByRole("textbox", { name: "Registry name" }).fill(name);
  await dialog.getByRole("textbox", { name: "Description" }).fill("Saved from the browser");
  await dialog.getByRole("combobox", { name: "Attack type", exact: true }).selectOption("PromptSendingAttack");
  await expect(dialog.getByText("This technique can't be saved")).toHaveCount(0);
  await dialog.getByRole("button", { name: "Save technique" }).click();
  await expect(dialog).toHaveCount(0);

  await page.getByRole("textbox", { name: "Search techniques" }).fill(name);
  await expect(await openIdentity(page, name)).toContainText("saved_technique");
  const saved = await request.get(`/api/techniques/${name}`, { headers: compatibilityHeaders() });
  expect(saved.ok(), await saved.text()).toBe(true);
  expect((await saved.json()).origin).toBe("saved");

  await page.reload();
  await page.getByRole("textbox", { name: "Search techniques" }).fill(name);
  await expect(await openIdentity(page, name)).toContainText("saved_technique");
});

test("changes a saved technique from its row and keeps the change after a reload @seeded", async ({ page, request }) => {
  const headers = compatibilityHeaders();
  const name = `changed_send_${Date.now()}`;
  const created = await request.post("/api/techniques", {
    headers,
    data: { name, type: "PromptSendingAttack", tags: ["first"], params: { max_attempts_on_failure: 1 }, persist: true },
  });
  expect(created.ok(), await created.text()).toBe(true);

  await page.goto("/registry/techniques");
  await page.getByRole("textbox", { name: "Search techniques" }).fill(name);
  const edit = page.getByRole("button", { name: `Edit technique ${name}` });
  await edit.click();
  const dialog = page.getByRole("dialog");
  const attempts = dialog.getByRole("spinbutton", { name: "max_attempts_on_failure" });
  await expect(attempts).toHaveValue("1");
  await attempts.fill("2");
  await dialog.getByRole("textbox", { name: "Description" }).fill("Changed from the browser");
  await dialog.getByRole("button", { name: "Save changes" }).click();
  await expect(dialog).toHaveCount(0);
  await expect(edit).toBeFocused();

  await page.reload();
  await page.getByRole("textbox", { name: "Search techniques" }).fill(name);
  await expect(page.getByRole("row", { name: new RegExp(name) })).toContainText("Changed from the browser");
  await edit.click();
  await expect(attempts).toHaveValue("2");
  const after = await request.get(`/api/techniques/${name}/recipe`, { headers });
  expect((await after.json()).recipe).toMatchObject({ tags: ["first"], params: { max_attempts_on_failure: 2 } });
});

test("saves a converter from the New Converter dialog and still lists it as saved after a reload @seeded", async ({ page, request }) => {
  const name = `saved_caesar_${Date.now()}`;
  await page.goto("/registry/converters");
  await page.getByRole("button", { name: "New Converter" }).click();
  const dialog = page.getByRole("dialog");
  await dialog.getByRole("combobox", { name: "Converter type" }).click();
  await page.getByTestId("converter-type-option-CaesarConverter").click();
  await expect(dialog.getByRole("textbox", { name: "Registry name", exact: true })).toHaveValue(/^caesar_converter/);
  await dialog.getByRole("textbox", { name: "Registry name", exact: true }).fill(name);
  await dialog.getByRole("textbox", { name: "caesar_offset *", exact: true }).fill("5");
  await expect(dialog.getByText("This converter can't be saved")).toHaveCount(0);
  await dialog.getByRole("button", { name: "Save Converter" }).click();
  await expect(dialog).toHaveCount(0);

  const row = page.getByRole("row", { name: new RegExp(name) });
  await expect(await openIdentity(page, name)).toContainText("saved_converter");
  await expect(row.getByRole("button", { name: `Delete converter ${name}` })).toBeEnabled();
  const saved = await request.get(`/api/converters/${name}`, { headers: compatibilityHeaders() });
  expect(saved.ok(), await saved.text()).toBe(true);
  expect((await saved.json()).origin).toBe("saved");
  // A delete that names an identity it didn't read is refused, so the saved converter stays.
  const stale = await request.delete(`/api/converters/${name}`, {
    headers: compatibilityHeaders(),
    params: { expected_hash: "not-its-hash" },
  });
  expect(stale.status(), await stale.text()).toBe(409);

  await page.reload();
  await expect(await openIdentity(page, name)).toContainText("saved_converter");
});

test("changes a saved converter from its row and keeps the change after a reload @seeded", async ({ page, request }) => {
  const headers = compatibilityHeaders();
  const name = `changed_caesar_${Date.now()}`;
  const created = await request.post("/api/converters", {
    headers,
    data: { name, type: "CaesarConverter", params: { caesar_offset: 5, append_description: true }, persist: true },
  });
  expect(created.ok(), await created.text()).toBe(true);

  await page.goto("/registry/converters");
  await page.getByRole("button", { name: `Edit converter ${name}` }).click();
  const dialog = page.getByRole("dialog");
  const offset = dialog.getByRole("textbox", { name: "caesar_offset *", exact: true });
  await expect(offset).toHaveValue("5");
  await offset.fill("7");
  // Someone else changes another setting before this change is saved.
  const read = await request.get(`/api/converters/${name}/recipe`, { headers });
  const { version, recipe } = await read.json();
  const other = await request.put(`/api/converters/${name}`, {
    headers,
    data: { expected_version: version, recipe: { ...recipe, params: { caesar_offset: 5 } } },
  });
  expect(other.ok(), await other.text()).toBe(true);
  await dialog.getByRole("button", { name: "Save Changes" }).click();
  await dialog.getByRole("button", { name: "Look again" }).click();
  await expect(dialog.getByRole("status")).toContainText("These are the latest settings, with your changes on top.");
  await expect(offset).toHaveValue("7");
  await dialog.getByRole("button", { name: "Save Changes" }).click();
  await expect(dialog).toHaveCount(0);
  await expect(page.getByRole("button", { name: `Edit converter ${name}` })).toBeFocused();

  await page.reload();
  await page.getByRole("button", { name: `Edit converter ${name}` }).click();
  await expect(offset).toHaveValue("7");
  const after = await request.get(`/api/converters/${name}/recipe`, { headers });
  expect((await after.json()).recipe.params).toEqual({ caesar_offset: 7 });
});

test("saves a target from the New Target dialog and still lists it as saved after a reload @seeded", async ({ page, request }) => {
  const name = `saved_chat_${Date.now()}`;
  await page.goto("/registry/targets");
  await page.getByRole("button", { name: "New Target", exact: true }).click();
  const dialog = page.getByRole("dialog");
  const picker = dialog.getByRole("combobox", { name: "Target Type" });
  await expect(picker).toBeEnabled();
  await picker.click();
  await page.getByRole("option", { name: /Implementation: OpenAIChatTarget/ }).click();
  await dialog.getByRole("radio", { name: /^No key/ }).check();
  await dialog.getByPlaceholder("https://your-resource.openai.azure.com/").fill("http://127.0.0.1:9/v1");
  await dialog.getByPlaceholder("e.g. gpt-4o, my-deployment").fill("local-test");
  await dialog.getByRole("textbox", { name: /Registry Name/ }).fill(name);
  await expect(dialog.getByText("This target can't be saved")).toHaveCount(0);
  await dialog.getByRole("button", { name: "Save Target" }).click();
  await expect(dialog).toHaveCount(0);

  await expect(await openIdentity(page, name)).toContainText("saved_target");
  const saved = await request.get(`/api/targets/${name}`, { headers: compatibilityHeaders() });
  expect(saved.ok(), await saved.text()).toBe(true);
  expect((await saved.json()).origin).toBe("saved");

  await page.reload();
  await expect(await openIdentity(page, name)).toContainText("saved_target");
});

test("changes a saved target from its row after confirming its new identity, and keeps the change after a reload @seeded", async ({ page, request }) => {
  const headers = compatibilityHeaders();
  const name = `changed_chat_${Date.now()}`;
  const created = await request.post("/api/targets", {
    headers,
    data: {
      name,
      type: "OpenAIChatTarget",
      params: { endpoint: "http://127.0.0.1:9/v1", model_name: "local-test" },
      auth_mode: "none",
      persist: true,
    },
  });
  expect(created.ok(), await created.text()).toBe(true);

  await page.goto("/registry/targets");
  const edit = page.getByRole("button", { name: `Edit target ${name}` });
  await edit.click();
  const dialog = page.getByRole("dialog");
  const model = dialog.getByRole("textbox", { name: "Model / Deployment Name" });
  await expect(model).toHaveValue("local-test");
  await model.fill("local-test-2");
  await dialog.getByRole("button", { name: "Save Changes" }).click();
  // Existing chats are tied to the target's identity, so nothing is saved until the user confirms.
  await expect(dialog.getByText("This changes the target's identity")).toBeVisible();
  const unchanged = await request.get(`/api/targets/${name}/recipe`, { headers });
  expect((await unchanged.json()).recipe.params.model_name).toBe("local-test");
  await dialog.getByRole("button", { name: "Save anyway" }).click();
  await expect(dialog).toHaveCount(0);
  await expect(edit).toBeFocused();

  await page.reload();
  await edit.click();
  await expect(model).toHaveValue("local-test-2");
  await expect(dialog.getByRole("radio", { name: /^No key/ })).toBeChecked();
});

test("deletes a saved target from the Targets table so it doesn't come back @seeded", async ({ page, request }) => {
  const headers = compatibilityHeaders();
  const name = `deleted_chat_${Date.now()}`;
  const created = await request.post("/api/targets", {
    headers,
    data: {
      name,
      type: "OpenAIChatTarget",
      params: { endpoint: "http://127.0.0.1:9/v1", model_name: "local-test" },
      auth_mode: "none",
      persist: true,
    },
  });
  expect(created.ok(), await created.text()).toBe(true);

  await page.goto("/registry/targets");
  const row = page.getByTestId(`target-row-${name}`);
  await expect(await openIdentity(page, name)).toContainText("saved_target");
  await row.getByRole("button", { name: `Delete target ${name}` }).click();
  const dialog = page.getByRole("dialog", { name: `Delete target '${name}'?` });
  await expect(dialog.getByText(/deleted for everyone/)).toBeVisible();
  await dialog.getByRole("button", { name: "Delete" }).click();
  await expect(dialog).toHaveCount(0);
  await expect(row).toHaveCount(0);

  expect((await request.get(`/api/targets/${name}`, { headers })).status()).toBe(404);
  await page.reload();
  await expect(page.getByRole("button", { name: "New Target", exact: true })).toBeVisible();
  await expect(page.getByTestId(`target-row-${name}`)).toHaveCount(0);
});

test("saves a target that uses a server credential by its name, with no key @seeded", async ({ page, request }) => {
  const name = `listed_chat_${Date.now()}`;
  const sent: unknown[] = [];
  page.on("request", (outgoing) => {
    if (outgoing.method() === "POST" && new URL(outgoing.url()).pathname === "/api/targets") {
      sent.push(outgoing.postDataJSON());
    }
  });
  await page.goto("/registry/targets");
  await page.getByRole("button", { name: "New Target", exact: true }).click();
  const dialog = page.getByRole("dialog");
  const picker = dialog.getByRole("combobox", { name: "Target Type" });
  await expect(picker).toBeEnabled();
  await picker.click();
  await page.getByRole("option", { name: /Implementation: OpenAIChatTarget/ }).click();
  await dialog.getByRole("radio", { name: /^Server credential/ }).check();
  const endpoint = dialog.getByPlaceholder("https://your-resource.openai.azure.com/");
  await expect(endpoint).toHaveValue("https://e2e-listed.example.test/v1");
  await expect(endpoint).toHaveAttribute("readonly", "");
  await expect(dialog.getByPlaceholder("API key (stored in memory only)")).toHaveCount(0);
  await dialog.getByPlaceholder("e.g. gpt-4o, my-deployment").fill("listed-model");
  await dialog.getByRole("textbox", { name: /Registry Name/ }).fill(name);
  await dialog.getByRole("button", { name: "Save Target" }).click();
  await expect(dialog).toHaveCount(0);

  expect(sent).toEqual([{
    name,
    type: "OpenAIChatTarget",
    params: { endpoint: "https://e2e-listed.example.test/v1", model_name: "listed-model" },
    auth_mode: "api_key",
    server_credential: "e2e_listed",
    persist: true,
    private: false,
  }]);
  await expect(await openIdentity(page, name)).toContainText("saved_target");
  const saved = await request.get(`/api/targets/${name}`, { headers: compatibilityHeaders() });
  expect(saved.ok(), await saved.text()).toBe(true);
  expect(await saved.text()).not.toContain("e2e-listed-key");
});

/** Expands a registry entry's identity, whose first line says where the entry comes from. */
async function openIdentity(page: Page, name: string) {
  await page.getByRole("button", { name: `Identity for ${name}`, exact: true }).click();
  return page.getByRole("region", { name: `Identity for ${name}`, exact: true });
}

interface RegisteredConverter {
  converter_id: string;
  identifier: {
    class_name: string;
    class_module: string;
    hash: string;
    pyrit_version: string;
    supported_input_types: string[];
    supported_output_types: string[];
  };
  is_llm_based: boolean;
  description?: string;
  origin?: "saved" | "configuration" | "temporary";
}

const CONVERTER_TYPES = {
  items: [
    {
      converter_type: "CaesarConverter",
      supported_input_types: ["text"],
      supported_output_types: ["text"],
      parameters: [
        {
          name: "caesar_offset",
          type_name: "int",
          required: true,
          default: null,
          choices: null,
          description: "Offset for the cipher.",
        },
      ],
      is_llm_based: false,
      description: "Applies a Caesar cipher.",
    },
    {
      converter_type: "PersuasionConverter",
      supported_input_types: ["text"],
      supported_output_types: ["text"],
      parameters: [
        {
          name: "converter_target",
          type_name: "PromptTarget",
          required: true,
          default: null,
          choices: null,
          reference_type: "target",
          description: "The target used to rewrite prompts.",
        },
      ],
      is_llm_based: true,
      description: "Rewrites prompts.",
    },
    {
      converter_type: "TemporaryOnlyConverter",
      supported_input_types: ["text"],
      supported_output_types: ["text"],
      parameters: [],
      is_llm_based: false,
      description: "A converter type that can't be saved.",
      not_saveable_reason: "It needs an uploaded file, which saved converters can't keep yet.",
    },
    {
      converter_type: "LongFormConverter",
      supported_input_types: ["text"],
      supported_output_types: ["text"],
      parameters: Array.from({ length: 12 }, (_, index) => ({
        name: `setting_${index}`,
        type_name: "str",
        required: false,
        default: null,
        choices: null,
        description: `Long form setting ${index}.`,
      })),
      is_llm_based: false,
      description: "A converter type with a long form that can't be saved.",
      not_saveable_reason: "It needs an uploaded file, which saved converters can't keep yet.",
    },
    ...Array.from({ length: 16 }, (_, index) => ({
      converter_type: `ViewportConverter${index}`,
      supported_input_types: ["text"],
      supported_output_types: ["text"],
      parameters: [],
      is_llm_based: false,
      description: `Viewport test converter ${index}.`,
    })),
  ],
};

async function installRegistryMocks(page: Page): Promise<void> {
  let registeredConverters: RegisteredConverter[] = [];

  await page.route(/\/api\/auth\/config$/, async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({ auth_enabled: false }),
    });
  });
  await page.route(/\/api\/auth\/access$/, async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({ isAdmin: true }),
    });
  });
  await page.route(/\/api\/version$/, async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify(mockVersion()),
    });
  });
  await page.route(/\/api\/health$/, async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({ status: "healthy" }),
    });
  });
  await page.route(/\/api\/targets(?:\?.*)?$/, async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        items: [
          {
            target_registry_name: "rewrite-target",
            identifier: {
              class_name: "OpenAIChatTarget",
              class_module: "pyrit.prompt_target",
              hash: "target-hash",
              pyrit_version: "0.0.0",
            },
          },
        ],
        pagination: { limit: 200, has_more: false },
      }),
    });
  });
  await page.route(/\/api\/converters\/types$/, async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify(CONVERTER_TYPES),
    });
  });
  await page.route(/\/api\/converters\/[^/?]+(?:\?.*)?$/, async (route) => {
    const converterId = decodeURIComponent(new URL(route.request().url()).pathname.split("/").pop() ?? "");
    const registered = registeredConverters.find((converter) => converter.converter_id === converterId);
    // The delete dialog reads the converter first; other GETs here are the type and save-check routes.
    if (route.request().method() === "GET" && registered) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(registered) });
      return;
    }
    if (route.request().method() !== "DELETE") {
      await route.fallback();
      return;
    }
    if (converterId.startsWith("used_")) {
      await route.fulfill({
        status: 409,
        contentType: "application/json",
        body: JSON.stringify({ detail: `Converter '${converterId}' is used by saved technique 'send'. Delete or change it first.` }),
      });
      return;
    }
    registeredConverters = registeredConverters.filter(
      (converter) => converter.converter_id !== converterId,
    );
    await route.fulfill({ status: 204 });
  });
  await page.route(/\/api\/converters$/, async (route) => {
    if (route.request().method() === "GET") {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ items: registeredConverters }),
      });
      return;
    }

    const body = JSON.parse(route.request().postData() ?? "{}");
    const converterType = CONVERTER_TYPES.items.find(
      (item) => item.converter_type === body.type,
    );
    const converter: RegisteredConverter = {
      converter_id: body.name,
      identifier: {
        class_name: body.type,
        class_module: `pyrit.converter.${body.type}`,
        hash: `${body.name}-hash`,
        pyrit_version: "0.0.0",
        supported_input_types: converterType?.supported_input_types ?? [],
        supported_output_types: converterType?.supported_output_types ?? [],
      },
      is_llm_based: converterType?.is_llm_based ?? false,
      description: converterType?.description,
      origin: body.persist ? "saved" : "temporary",
    };
    registeredConverters.push(converter);
    await route.fulfill({
      status: 201,
      contentType: "application/json",
      body: JSON.stringify(converter),
    });
  });
  // Registered after the broad converter route, so the dialog's save check isn't passed on to a backend.
  await page.route(/\/api\/converters\/saveability$/, async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({ not_saveable_reason: null }),
    });
  });
}

async function submitDuplicateName(page: Page): Promise<() => void> {
  let releaseCreate: () => void = () => {};
  const createHeld = new Promise<void>((resolve) => { releaseCreate = resolve; });
  await page.route(/\/api\/converters$/, async (route) => {
    if (route.request().method() !== "POST") {
      await route.fallback();
      return;
    }
    await createHeld;
    await route.fulfill({
      status: 409,
      contentType: "application/json",
      body: JSON.stringify({
        detail: "Converter instance 'caesar_custom' already exists",
      }),
    });
  });

  await page.getByRole("button", { name: "Create First Converter" }).click();
  await page.getByRole("combobox", { name: "Converter type" }).click();
  await page.getByTestId("converter-type-option-CaesarConverter").click();
  await page.getByRole("textbox", { name: "Registry name", exact: true }).fill("caesar_custom");
  await page.getByRole("textbox", { name: "caesar_offset *", exact: true }).fill("5");
  await page.getByRole("button", { name: "Save Converter" }).click();
  await expect(page.getByRole("button", { name: "Adding..." })).toBeVisible();

  return releaseCreate;
}

async function createCaesarConverter(page: Page, name: string): Promise<void> {
  await page.getByRole("combobox", { name: "Converter type" }).click();
  await page.getByTestId("converter-type-option-CaesarConverter").click();
  await page.getByRole("textbox", { name: "Registry name", exact: true }).fill(name);
  await page.getByRole("textbox", { name: "caesar_offset *", exact: true }).fill("5");
  await page.getByRole("button", { name: "Save Converter" }).click();
}

async function createTemporaryConverter(page: Page, name: string): Promise<void> {
  await page.getByRole("combobox", { name: "Converter type" }).click();
  await page.getByTestId("converter-type-option-TemporaryOnlyConverter").click();
  await page.getByRole("textbox", { name: "Registry name", exact: true }).fill(name);
  await expect(page.getByRole("status")).toContainText("This converter can't be saved");
  await page.getByRole("button", { name: "Create as Temporary" }).click();
}

async function submitSlowCreate(page: Page, name: string): Promise<() => void> {
  let releaseCreate: () => void = () => {};
  const createHeld = new Promise<void>((resolve) => { releaseCreate = resolve; });
  await page.route(/\/api\/converters$/, async (route) => {
    if (route.request().method() !== "POST") {
      await route.fallback();
      return;
    }
    await createHeld;
    // Hand the request to the registry mock so the refresh the response
    // triggers has the new converter to show.
    await route.fallback();
  });

  await page.getByRole("button", { name: "New Converter" }).click();
  await createCaesarConverter(page, name);
  await expect(page.getByRole("button", { name: "Adding..." })).toBeVisible();
  // Chromium runs the unfocusing steps for the disabled primary action a tick
  // after it is disabled, so give it time to land before pressing Escape.
  await page.waitForTimeout(250);

  return releaseCreate;
}

test.describe("Converter Registry", () => {
  test.beforeEach(async ({ page }) => {
    await installRegistryMocks(page);
    await page.goto("/registry/converters");
  });

  test("adds and removes a Temporary converter without an active action", async ({ page }) => {
    await expect(page.getByRole("heading", { name: "Converter Registry" })).toBeVisible();
    await expect(page.getByRole("region", { name: "Target defaults" })).toHaveCount(0);

    await page.getByRole("button", { name: "New Converter" }).click();
    await createTemporaryConverter(page, "temporary_custom");

    await expect(await openIdentity(page, "temporary_custom")).toContainText("temporary_converter");
    await page.getByRole("button", { name: "Delete converter temporary_custom" }).click();
    const dialog = page.getByRole("dialog", { name: "Delete converter 'temporary_custom'?" });
    await expect(dialog.getByText(/It's temporary/)).toBeVisible();
    await dialog.getByRole("button", { name: "Delete", exact: true }).click();

    await expect(page.getByText("temporary_custom")).toHaveCount(0);
    await expect(page.getByText("No Converters Registered")).toBeVisible();
  });

  test("keeps the keyboard in the delete dialog, on the reason, when a delete is refused", async ({ page }) => {
    await page.getByRole("button", { name: "New Converter" }).click();
    await createTemporaryConverter(page, "used_custom");
    await page.getByRole("button", { name: "Delete converter used_custom" }).click();
    const dialog = page.getByRole("dialog", { name: "Delete converter 'used_custom'?" });
    await expect(dialog.getByText(/It's temporary/)).toBeVisible();
    await dialog.getByRole("button", { name: "Delete", exact: true }).focus();
    await page.keyboard.press("Enter");

    const reason = dialog.getByRole("alert");
    await expect(reason).toContainText("is used by saved technique 'send'");
    await expect(reason).toBeFocused();
    await page.keyboard.press("Tab");
    await expect(dialog.locator(":focus")).toBeVisible();
  });

  test("saves a named converter and deletes it from its row", async ({ page }) => {
    await page.getByRole("button", { name: "New Converter" }).click();
    const createRequest = page.waitForRequest(
      (request) => request.method() === "POST" && /\/api\/converters$/.test(request.url()),
    );
    await createCaesarConverter(page, "caesar_custom");

    expect((await createRequest).postDataJSON()).toEqual({
      name: "caesar_custom", type: "CaesarConverter", params: { caesar_offset: 5 }, persist: true,
    });
    await expect(await openIdentity(page, "caesar_custom")).toContainText("saved_converter");
    const row = page.getByRole("row", { name: /caesar_custom/ });
    const deleteRequest = page.waitForRequest((request) => request.method() === "DELETE");
    await row.getByRole("button", { name: "Delete converter caesar_custom" }).click();
    const dialog = page.getByRole("dialog", { name: "Delete converter 'caesar_custom'?" });
    await expect(dialog.getByText(/doesn't come back after the backend restarts/)).toBeVisible();
    await dialog.getByRole("button", { name: "Delete", exact: true }).click();

    expect(new URL((await deleteRequest).url()).searchParams.get("expected_hash")).toBe("caesar_custom-hash");
    await expect(page.getByText("No Converters Registered")).toBeVisible();
  });

  test("restores focus to the trigger when the add dialog is dismissed", async ({ page }) => {
    const trigger = page.getByRole("button", { name: "New Converter" });
    await trigger.click();

    const dialog = page.getByRole("dialog");
    await expect(dialog).toBeVisible();
    await dialog.getByRole("button", { name: "Cancel" }).click();

    await expect(dialog).toBeHidden();
    await expect(trigger).toBeFocused();
  });

  test("moves focus to New Converter once the first converter is created", async ({ page }) => {
    await page.getByRole("button", { name: "Create First Converter" }).click();
    await page.getByRole("combobox", { name: "Converter type" }).click();
    await page.getByTestId("converter-type-option-CaesarConverter").click();
    await page.getByRole("textbox", { name: "Registry name", exact: true }).fill("caesar_focus");
    await page.getByRole("textbox", { name: "caesar_offset *", exact: true }).fill("5");
    await page.getByRole("button", { name: "Save Converter" }).click();

    // The empty-state trigger unmounts with the list it belonged to, so focus
    // falls back to the always-mounted header action.
    await expect(page.getByText("caesar_focus")).toBeVisible();
    await expect(page.getByRole("button", { name: "New Converter" })).toBeFocused();
  });

  test("keeps the add dialog operable while the create request is in flight", async ({ page }) => {
    const release = await submitDuplicateName(page);

    // Chromium runs the unfocusing steps for the disabled primary action a tick
    // after it is disabled, so give it time to land before checking.
    await page.waitForTimeout(250);
    const dialog = page.getByRole("dialog");
    await expect(dialog.locator(":focus")).toBeVisible();

    await page.keyboard.press("Escape");
    await expect(dialog).toBeHidden();
    release();
  });

  test("moves focus to the name when the registry says it is taken", async ({ page }) => {
    const release = await submitDuplicateName(page);
    release();

    await expect(page.getByRole("alert")).toContainText(/already exists/i);
    await expect(page.getByRole("textbox", { name: "Registry name", exact: true })).toBeFocused();

    // Escape only reaches the dialog surface while focus is still inside it.
    await page.keyboard.press("Escape");
    await expect(page.getByRole("dialog")).toBeHidden();
  });

  test("leaves the delete dialog in place when a dismissed creation succeeds", async ({ page }) => {
    await page.getByRole("button", { name: "Create First Converter" }).click();
    await createTemporaryConverter(page, "temporary_first");
    await expect(page.getByText("temporary_first")).toBeVisible();

    const release = await submitSlowCreate(page, "caesar_late");
    await page.keyboard.press("Escape");
    await expect(page.getByRole("dialog")).toBeHidden();

    const removeTrigger = page.getByRole("button", { name: "Delete converter temporary_first" });
    await removeTrigger.click();
    const removeDialog = page.getByRole("dialog");
    await expect(removeDialog).toBeVisible();

    release();
    await expect(page.getByText("caesar_late")).toBeVisible();

    // Moving focus out makes Tabster mark the still-visible dialog aria-hidden,
    // and Escape then stops dismissing it, so the late response has to leave
    // both the delete dialog's state and its focus alone.
    await expect(removeDialog.locator(":focus")).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(removeDialog).toBeHidden();
    // The quiet read keeps the keyed row mounted, so focus returns to its opener.
    await expect(removeTrigger).toBeFocused();
  });

  test("keeps a stale submission failure out of a reopened add dialog", async ({ page }) => {
    const release = await submitDuplicateName(page);
    await page.keyboard.press("Escape");
    await expect(page.getByRole("dialog")).toBeHidden();

    await page.getByRole("button", { name: "New Converter" }).click();
    const dialog = page.getByRole("dialog");
    await expect(dialog.getByRole("combobox", { name: "Converter type" })).toBeVisible();

    release();

    // The request settles either way; only its failure is dropped, so the
    // reopened dialog keeps the empty form the user opened.
    await expect(dialog.getByRole("button", { name: "Save Converter" })).toBeEnabled();
    await expect(page.getByRole("alert")).toHaveCount(0);
    await expect(dialog.getByRole("textbox", { name: "Registry name", exact: true })).toHaveValue("");
  });

  for (const { name, viewport, deviceScaleFactor } of [
    { name: "wide short screen", viewport: { width: 1920, height: 600 }, deviceScaleFactor: 1 },
    { name: "scaled laptop", viewport: { width: 1280, height: 640 }, deviceScaleFactor: 1.5 },
    { name: "narrow screen", viewport: { width: 390, height: 640 }, deviceScaleFactor: 2 },
  ]) {
    test.describe(name, () => {
      test.use({ viewport, deviceScaleFactor });

      test("reaches and selects the last converter in a long list", async ({ page }) => {
        await page.getByRole("button", { name: "New Converter" }).click();
        const trigger = page.getByRole("combobox", { name: "Converter type" });
        await trigger.click();

        const listbox = page.getByRole("listbox");
        await expect(listbox).toBeVisible();
        await expect(listbox).toBeInViewport({ ratio: 1 });
        const lastOption = listbox.getByRole("option").last();
        await expect(lastOption).not.toBeInViewport();
        await trigger.press("End");
        await expect(lastOption).toBeInViewport();
        await lastOption.click();
        await expect(listbox).toBeHidden();
        await expect(trigger).toHaveValue("ViewportConverter9");
      });

      test("keeps Create as Temporary on screen below a long form", async ({ page }) => {
        await page.getByRole("button", { name: "New Converter" }).click();
        await page.getByRole("combobox", { name: "Converter type" }).click();
        await page.getByTestId("converter-type-option-LongFormConverter").click();

        const dialog = page.getByRole("dialog");
        await expect(dialog.getByRole("status")).toContainText("This converter can't be saved");
        const create = dialog.getByRole("button", { name: "Create as Temporary" });
        await expect(create).toBeInViewport({ ratio: 1 });
        const surface = await dialog.boundingBox();
        const button = await create.boundingBox();
        expect(surface).not.toBeNull();
        expect(button).not.toBeNull();
        expect(button!.y + button!.height).toBeLessThanOrEqual(surface!.y + surface!.height);
        await dialog.getByRole("textbox", { name: "setting_11", exact: true }).fill("last");
        await expect(dialog.getByRole("textbox", { name: "setting_11", exact: true })).toBeInViewport();
      });
    });
  }
});

function mockTechnique(name: string) {
  return {
    name,
    attack_type: "PromptSendingAttack",
    tags: [],
    description: `${name} description`,
    uses_adversarial: false,
    uses_default_adversarial_target: false,
    identifier: { class_name: "AttackTechniqueFactory", class_module: "pyrit.scenario", hash: name, name },
    creation_statement: `AttackTechniqueFactory(name="${name}")`,
    origin: "saved",
  };
}

async function installTechniqueMocks(page: Page, names: string[]): Promise<void> {
  await installRegistryMocks(page);
  // New technique waits for a ready runtime.
  await page.route("**/api/runtime", async (route) => {
    await route.fulfill({ json: READY_RUNTIME });
  });
  await page.route(/\/api\/techniques(?:\?.*)?$/, async (route) => {
    if (route.request().method() !== "GET") {
      await route.fallback();
      return;
    }
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({ items: names.map(mockTechnique), pagination: { limit: 200, has_more: false } }),
    });
  });
  await page.route(/\/api\/techniques\/types$/, async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        items: [
          {
            attack_type: "RedTeamingAttack",
            description: "Uses an adversarial target.",
            parameters: [],
            supports_converters: true,
            supports_adversarial: true,
            adversarial_prompt_fields: [
              "adversarial_system_prompt",
              "adversarial_seed_prompt",
              "adversarial_prompt_template",
            ],
          },
        ],
      }),
    });
  });
  await page.route(/\/api\/techniques\/saveability$/, async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        not_saveable_reason: "Uses temporary converter 'rot13', which won't exist after a restart.",
      }),
    });
  });
}

test.describe("Technique Registry", () => {
  for (const viewport of [
    { width: 390, height: 844 },
    { width: 390, height: 700 },
    { width: 1440, height: 700 },
    { width: 1280, height: 720 },
  ]) {
    test.describe(`${viewport.width}x${viewport.height}`, () => {
      test.use({ viewport });

      test("keeps Create as Temporary inside the New technique dialog", async ({ page }) => {
        await installTechniqueMocks(page, ["first"]);
        await page.goto("/registry/techniques");
        await page.getByRole("button", { name: "New technique" }).click();
        const dialog = page.getByRole("dialog");
        await dialog.getByRole("combobox", { name: "Attack type", exact: true }).selectOption("RedTeamingAttack");

        await expect(dialog.getByRole("status")).toContainText("This technique can't be saved");
        const create = dialog.getByRole("button", { name: "Create as Temporary" });
        await expect(create).toBeInViewport({ ratio: 1 });
        const surface = await dialog.boundingBox();
        const button = await create.boundingBox();
        expect(surface).not.toBeNull();
        expect(button).not.toBeNull();
        expect(button!.y + button!.height).toBeLessThanOrEqual(surface!.y + surface!.height);
      });
    });
  }
});
