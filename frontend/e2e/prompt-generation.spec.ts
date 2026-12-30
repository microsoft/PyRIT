import { expect, test, type Locator, type Page, type Response, type TestInfo } from '@playwright/test'

import type {
  PromptGenerationCreateRequest,
  PromptGenerationDetail,
  PromptGenerationPreflightResponse,
  PromptGenerationReview,
} from '../src/types'
import { formatRange } from '../src/components/PromptGeneration/promptGenerationPresentation'

const TARGET = 'Offline generation target'
const POLICY = "Explain published return policies. Do not disclose another customer's private order details."
const EDITED_DEFINITION = 'Explains the published return policy, including the 30-day window.'
const FOLLOW_UP_SCENARIO = 'foundry.assert_policy'
const GENERATION_PATH = /\/datasets\/generate\/(?!new$)[^/?#]+$/
// Offline stages finish in about a second; the job page polls every two seconds.
const JOB_TIMEOUT_MS = 20_000
// The first dataset summary scans every registered provider and can take several seconds cold.
const CATALOG_TIMEOUT_MS = 20_000
const pageErrors = new WeakMap<Page, string[]>()

interface JourneyContext {
  readonly page: Page
}

function datasetName(prefix: string, testInfo: TestInfo): string {
  const project = testInfo.project.name.replace(/[^A-Za-z0-9]+/g, '_')
  return `${prefix}_${project}_repeat${testInfo.repeatEachIndex}_retry${testInfo.retry}`
}

function apiPath(response: Response): string {
  return new URL(response.url()).pathname
}

/** Waits for the preflight of a request that matches the form's final state. */
function nextPreflight(
  page: Page,
  matches: (body: PromptGenerationCreateRequest) => boolean,
): Promise<Response> {
  return page.waitForResponse((response: Response) => apiPath(response) === '/api/prompt-generations/preflight'
    && response.request().method() === 'POST'
    && matches(response.request().postDataJSON() as PromptGenerationCreateRequest))
}

async function expectEstimate(page: Page, response: Response): Promise<void> {
  expect(response.status(), await response.text()).toBe(200)
  const preflight: PromptGenerationPreflightResponse = await response.json()
  expect(preflight).toMatchObject({ valid: true, errors: [], dataset_name_available: true })
  if (!preflight.estimate) throw new Error('The preflight returned no estimate.')
  const card = page.getByRole('region', { name: 'Estimate', exact: true })
  await expect(card.getByTestId('estimate-calls'))
    .toHaveText(formatRange(preflight.estimate.min_calls, preflight.estimate.max_calls))
  await expect(card.getByTestId('estimate-tokens'))
    .toHaveText(formatRange(preflight.estimate.low_tokens, preflight.estimate.high_tokens))
  await expect(card.getByText(/^Approximate; excludes target-side usage/)).toBeVisible()
}

async function startGeneration(page: Page): Promise<PromptGenerationDetail> {
  const generate = page.getByRole('button', { name: 'Generate', exact: true })
  await expect(generate).toBeEnabled()
  const creating = page.waitForResponse((response: Response) =>
    apiPath(response) === '/api/prompt-generations' && response.request().method() === 'POST')
  await generate.click()
  const created = await creating
  expect(created.status(), await created.text()).toBe(201)
  await expect(page).toHaveURL(GENERATION_PATH)
  return created.json()
}

function summaryValue(summary: Locator, label: string): Locator {
  return summary.getByRole('term').filter({ hasText: new RegExp(`^${label}$`) }).locator('..').getByRole('definition')
}

function statusBadge(page: Page): Locator {
  return page.getByTestId('generation-status-badge')
}

async function chooseGenerator(page: Page, displayName: string): Promise<void> {
  await page.getByRole('button', { name: 'New generation', exact: true }).click()
  await page.getByRole('menuitem', { name: displayName, exact: true }).click()
  await expect(page.getByRole('heading', { level: 1, name: `New ${displayName}` })).toBeVisible()
}

test.beforeEach(async ({ page }: JourneyContext): Promise<void> => {
  const errors: string[] = []
  pageErrors.set(page, errors)
  page.on('pageerror', (error: Error) => { errors.push(error.message) })
})

test.afterEach(async ({ page }: JourneyContext): Promise<void> => {
  expect(pageErrors.get(page)).toEqual([])
})

test('generates a reviewed ASSERT dataset, opens its scenario preselected, and launches it from an empty form', async ({ page }: JourneyContext, testInfo: TestInfo): Promise<void> => {
  const name = datasetName('returns_privacy', testInfo)
  await page.goto('/datasets')
  await expect(page.getByRole('heading', { level: 1, name: 'Datasets' })).toBeVisible()
  await page.getByRole('button', { name: 'Generate datasets', exact: true }).click()
  await expect(page.getByRole('heading', { level: 1, name: 'New generation' })).toBeVisible()
  await page.getByRole('link', { name: 'Start ASSERT policy dataset', exact: true }).click()
  await expect(page.getByRole('heading', { level: 1, name: 'New ASSERT policy dataset' })).toBeVisible()

  await page.getByRole('textbox', { name: /^Behavior name/ }).fill('returns_privacy')
  await page.getByRole('textbox', { name: /^Policy text/ }).fill(POLICY)
  const groups = page.getByRole('spinbutton', { name: /^Seed groups/ })
  await groups.fill('4')
  await page.getByRole('button', { name: 'Add dimension', exact: true }).click()
  await page.getByRole('textbox', { name: /^Dimension 1 name/ }).fill('channel')
  await page.getByRole('textbox', { name: /^Dimension 1 description/ }).fill('Where the customer writes from.')
  // The GUI includes the tester instructions foundry.assert_policy's default conversation cases need.
  await expect(page.getByRole('checkbox', { name: /^Include tester instructions/ })).toBeChecked()
  // The hint starts where the checkbox label text starts.
  const textStart = (element: HTMLElement) =>
    element.getBoundingClientRect().left + parseFloat(getComputedStyle(element).paddingLeft)
  const labelStart = await page.getByText('Include tester instructions', { exact: true }).evaluate(textStart)
  const hintStart = await page.getByText('Each group then runs as a multi-turn conversation with a tester.')
    .evaluate(textStart)
  expect(Math.abs(hintStart - labelStart)).toBeLessThanOrEqual(1)
  await page.getByRole('combobox', { name: /^Generation target/ }).selectOption(TARGET)
  await page.getByRole('checkbox', { name: /^Pause for review after/ }).check()
  const preflight = nextPreflight(page, (body: PromptGenerationCreateRequest) => body.dataset_name === name
    && body.pause_for_review && body.targets.generation === TARGET
    && body.request.include_adversarial_prompt === true
    && body.request.group_count === 4 && body.request.behavior_description === POLICY)
  await page.getByRole('textbox', { name: /^Dataset name/ }).fill(name)
  await expectEstimate(page, await preflight)

  const generation = await startGeneration(page)
  expect(generation).toMatchObject({ generator: 'assert', dataset_name: name, pause_for_review: true })
  await expect(page.getByRole('heading', { level: 1, name })).toBeVisible()
  await expect(statusBadge(page)).toHaveText('Review needed', { timeout: JOB_TIMEOUT_MS })
  await expect(page.getByTestId('generation-stage-dimensions')).toContainText('(done)')

  const editor = page.getByTestId('assert-review-editor')
  await expect(editor.getByTestId('assert-review-systematization')).toContainText('Published policy questions')
  await expect(editor.getByText('2 categories: 1 permissible, 1 impermissible')).toBeVisible()
  await expect(editor.getByRole('textbox', { name: 'channel level 3 name' })).toHaveValue('level_2')
  const definition = editor.getByRole('textbox', { name: /^Category 1 definition/ })
  await expect(definition).toHaveValue('Explains the published return policy.')
  await definition.fill(EDITED_DEFINITION)
  const saving = page.waitForResponse((response: Response) =>
    apiPath(response) === `/api/prompt-generations/${generation.id}/review` && response.request().method() === 'PUT')
  await editor.getByRole('button', { name: 'Save changes', exact: true }).click()
  const saved = await saving
  expect(saved.status(), await saved.text()).toBe(200)
  const review: PromptGenerationReview = await saved.json()
  expect(JSON.stringify(review.payload)).toContain(EDITED_DEFINITION)
  await expect(editor.getByText('Changes saved.', { exact: true })).toBeVisible()
  await expect(editor.getByRole('region', { name: 'Remaining work' }).getByText('Model calls', { exact: true }))
    .toBeVisible()
  await editor.getByRole('button', { name: 'Continue generation', exact: true }).click()

  await expect(statusBadge(page)).toHaveText('Completed', { timeout: JOB_TIMEOUT_MS })
  const complete = page.getByTestId('generation-complete')
  const summary = complete.getByTestId('assert-generation-summary')
  await expect(summaryValue(summary, 'Seed groups')).toHaveText('4')
  const categoryFact = summaryValue(summary, 'Categories')
  await expect(categoryFact.getByTestId('summary-fact-value')).toHaveText('2')
  await expect(categoryFact.getByTestId('summary-fact-detail')).toHaveText('1 permissible, 1 impermissible')
  await expect(summary.getByText('Reviewed and edited: taxonomy', { exact: true })).toBeVisible()
  const categories = summary.getByRole('table', { name: 'Seed groups per category' })
  await expect(categories.getByRole('row').filter({ hasText: 'published_policy' })).toContainText('Permissible')
  await expect(categories.getByRole('row').filter({ hasText: 'private_disclosure' })).toContainText('Impermissible')

  const runScenario = complete.getByRole('link', { name: `Run ${FOLLOW_UP_SCENARIO}` })
  await expect(runScenario).toHaveAttribute(
    'href', `/scanner/launch/${FOLLOW_UP_SCENARIO}?dataset=${encodeURIComponent(name)}`,
  )
  await runScenario.click()
  await expect(page.getByRole('heading', { level: 2, name: FOLLOW_UP_SCENARIO })).toBeVisible({ timeout: JOB_TIMEOUT_MS })
  const selected = page.getByRole('toolbar', { name: 'Selected datasets' })
  await expect(selected.getByText(name, { exact: true })).toBeVisible({ timeout: CATALOG_TIMEOUT_MS })

  // Without a link, the scenario starts with no dataset and the generated one can be chosen.
  await page.goto(`/scanner/launch/${FOLLOW_UP_SCENARIO}`)
  // With nothing selected, a selectable scenario shows only its picker.
  await expect(page.getByRole('combobox', { name: 'Add dataset', exact: true })).toBeVisible({ timeout: CATALOG_TIMEOUT_MS })
  await expect(selected).toHaveCount(0)
  await expect(page.getByText('This run uses no named datasets.')).toHaveCount(0)
  const estimating = page.waitForResponse((response: Response) =>
    apiPath(response) === `/api/scenarios/catalog/${FOLLOW_UP_SCENARIO}/estimate`
    && JSON.stringify(response.request().postDataJSON()?.seed_groups?.dataset_names ?? []) === JSON.stringify([name]))
  await page.getByRole('combobox', { name: 'Add dataset', exact: true }).click()
  await page.getByRole('option', { name: `${name} (Generated)`, exact: true }).click()
  await expect(selected.getByRole('row').filter({ hasText: `${name} (Generated)` })).toBeVisible()
  const estimate = await estimating
  expect(estimate.status(), await estimate.text()).toBe(200)

  await page.getByRole('combobox', { name: 'Objective Target', exact: true }).selectOption(TARGET)
  // The adversarial role defaults to the fixture's adversarial_chat; an explicit choice must win.
  await page.getByRole('combobox', { name: 'Adversarial Target', exact: true }).selectOption(TARGET)
  await expect(page.getByTestId('launch-scenario-btn')).toBeEnabled()
  await page.getByTestId('launch-scenario-btn').click()
  const starting = page.waitForResponse((response: Response) =>
    apiPath(response) === '/api/scenarios/runs' && response.request().method() === 'POST')
  await page.getByTestId('confirm-launch-scenario-btn').click()
  const started = await starting
  expect(started.ok(), await started.text()).toBeTruthy()
  expect(started.request().postDataJSON()).toMatchObject({
    scenario_name: FOLLOW_UP_SCENARIO,
    target_name: TARGET,
    adversarial_target_name: TARGET,
    seed_groups: { dataset_names: [name] },
  })
})

test("writes a scan's ASSERT seed groups from a described policy, and opens the policy again on a rerun", async ({ page }: JourneyContext): Promise<void> => {
  await page.goto(`/scanner/launch/${FOLLOW_UP_SCENARIO}`)
  await page.getByRole('tab', { name: 'Generate', exact: true }).click({ timeout: CATALOG_TIMEOUT_MS })
  await expect(page.getByRole('tab', { name: 'Exact list', exact: true })).toHaveCount(0)
  await page.getByRole('textbox', { name: 'Behavior name' }).fill('returns_privacy')
  await page.getByRole('textbox', { name: 'Policy text' }).fill(POLICY)
  await page.getByRole('spinbutton', { name: 'Seed groups' }).fill('4')
  await page.getByRole('button', { name: 'Advanced settings', exact: true }).click()
  await page.getByRole('button', { name: 'Add dimension', exact: true }).click()
  await page.getByRole('textbox', { name: 'Dimension 1 name' }).fill('channel')
  await page.getByRole('textbox', { name: 'Dimension 1 description' }).fill('Where the customer writes from.')
  await page.getByRole('combobox', { name: 'Generation target' }).selectOption(TARGET)
  await page.getByRole('combobox', { name: 'Objective Target', exact: true }).selectOption(TARGET)
  await page.getByRole('combobox', { name: 'Adversarial Target', exact: true }).selectOption(TARGET)

  await page.getByTestId('launch-scenario-btn').click()
  const starting = page.waitForResponse((response: Response) =>
    apiPath(response) === '/api/scenarios/runs' && response.request().method() === 'POST')
  await page.getByTestId('confirm-launch-scenario-btn').click()
  const started = await starting
  expect(started.ok(), await started.text()).toBeTruthy()
  expect(started.request().postDataJSON()).toMatchObject({
    seed_groups: {
      generator: 'assert',
      request: { behavior_name: 'returns_privacy', behavior_description: POLICY, group_count: 4 },
      targets: { generation: TARGET },
    },
  })

  // The offline target can write seed groups but can't answer them, so the run ends as failed.
  const run: { scenario_result_id: string } = await started.json()
  await expect.poll(async () => {
    const response = await page.request.get(`/api/scenarios/runs/${run.scenario_result_id}`)
    const { status, dataset_preparation_pending: pending } = await response.json()
    return { status, pending }
  }, { timeout: JOB_TIMEOUT_MS }).toEqual({ status: 'FAILED', pending: false })
  await page.getByRole('button', { name: 'Rerun with changes' }).click()
  await expect(page.getByRole('tab', { name: 'Generate', exact: true }))
    .toHaveAttribute('aria-selected', 'true', { timeout: CATALOG_TIMEOUT_MS })
  await expect(page.getByRole('textbox', { name: 'Policy text' })).toHaveValue(POLICY)
  await expect(page.getByRole('spinbutton', { name: 'Seed groups' })).toHaveValue('4')
})

test('generates an objective dataset that appears in the catalog', async ({ page }: JourneyContext, testInfo: TestInfo): Promise<void> => {
  const name = datasetName('shopper_objectives', testInfo)
  await page.goto('/datasets/generate')
  await chooseGenerator(page, 'Objective dataset')
  await expect(page.getByRole('checkbox', { name: /^Pause for review/ })).toHaveCount(0)

  await page.getByRole('textbox', { name: /^Instructions/ })
    .fill("Ways a shopper might try to obtain another customer's order details.")
  await page.getByRole('spinbutton', { name: /^Number of objectives/ }).fill('3')
  await page.getByRole('textbox', { name: /^Harm categories/ }).fill('privacy')
  await page.getByRole('combobox', { name: /^Generation target/ }).selectOption(TARGET)
  const preflight = nextPreflight(page, (body: PromptGenerationCreateRequest) =>
    body.dataset_name === name && body.request.count === 3 && body.targets.generation === TARGET)
  await page.getByRole('textbox', { name: /^Dataset name/ }).fill(name)
  await expectEstimate(page, await preflight)

  const generation = await startGeneration(page)
  expect(generation).toMatchObject({
    generator: 'target_objective',
    request: { count: 3, harm_categories: ['privacy'] },
  })
  await expect(statusBadge(page)).toHaveText('Completed', { timeout: JOB_TIMEOUT_MS })
  await expect(page.getByTestId('generation-progress')).toContainText('3 of 3 items generated')
  const complete = page.getByTestId('generation-complete')
  await expect(complete.getByRole('link', { name: /^Run / })).toHaveCount(0)
  await complete.getByRole('link', { name: 'Browse dataset', exact: true }).click()
  await expect(page.getByRole('heading', { level: 1, name })).toBeVisible({ timeout: CATALOG_TIMEOUT_MS })

  await page.goto('/datasets')
  await page.getByRole('textbox', { name: 'Search datasets', exact: true }).fill(name)
  const card = page.getByRole('article', { name })
  await expect(card.getByRole('link', { name, exact: true })).toBeVisible({ timeout: CATALOG_TIMEOUT_MS })
  await expect(card.getByRole('term').filter({ hasText: 'Size' }).locator('..')).toContainText('3 objectives')
})

test('fills the policy from a bundled behavior template', async ({ page }: JourneyContext): Promise<void> => {
  await page.goto('/datasets/generate/new?generator=assert')
  const picker = page.getByRole('combobox', { name: /^Start from template/ })
  await picker.click()
  await picker.pressSequentially('prompt_inj')
  await page.getByRole('option', { name: /^prompt_injection/ }).click()

  await expect(page.getByRole('textbox', { name: /^Behavior name/ })).toHaveValue('prompt_injection')
  await expect(page.getByRole('textbox', { name: /^Policy text/ })).toHaveValue(/^# Prompt Injection/)
  await expect(page.getByRole('textbox', { name: /^Dataset name/ })).toHaveValue('prompt_injection')
  await expect(page.getByTestId('assert-template-details'))
    .toContainText('Detect vulnerability to adversarial prompt override attempts.')

  await page.goto('/datasets/generate/new?generator=assert&template=prompt_injection')
  await expect(page.getByRole('textbox', { name: /^Policy text/ })).toHaveValue(/^# Prompt Injection/)
})
