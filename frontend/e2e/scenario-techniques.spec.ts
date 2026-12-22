import { execFileSync } from 'node:child_process'
import { mkdir, writeFile } from 'node:fs/promises'
import path from 'node:path'

import { expect, test, type Locator, type Page, type Response, type TestInfo } from '@playwright/test'

import type {
  RegisteredScenario,
  RunScenarioRequest,
  ScenarioPreset,
  ScenarioPresetResponse,
  ScenarioProgressResult,
  ScenarioRunPlanAtomicGroup,
  ScenarioRunProgress,
  ScenarioRunSizeEstimateRequest,
  ScenarioRunSizeEstimateResponse,
  ScenarioRunSummary,
} from '../src/types'
import { presetEditorRoutePath, presetScannerRoutePath, PRESETS_ROUTE } from '../src/components/ScenarioPresets/presetRoutes'
import { scenarioRunRoutePath } from '../src/utils/routeParams'
import { openAccordion } from './_accordion'
import { compatibilityHeaders, getCompatibilityId } from './_compatibility'

const SCENARIO = 'technique_acceptance'
const TECHNIQUES = ['offline_plain', 'offline_base64', 'offline_rot13']
const TARGET = 'technique_offline'
const ALTERNATE_TARGET = 'technique_offline_alternate'
const FAILURE = 'Deliberate offline estimate failure. Try another estimate.'
const VIEWPORTS = [
  { name: 'desktop', viewport: { width: 1440, height: 1050 }, touch: false },
  { name: 'narrow', viewport: { width: 390, height: 844 }, touch: true },
]

type EstimateAction = 'reset' | 'status' | 'hold' | 'release' | 'fail'
interface EstimateControlState {
  waiting: boolean
  isolation: {
    fixture_root: string
    database_path: string
    configuration_root: string
    preset_source: string
  }
}

async function control(page: Page, action: EstimateAction): Promise<EstimateControlState> {
  const response = await page.request.post('/api/e2e/techniques/estimate-control', {
    headers: compatibilityHeaders(), data: { action },
  })
  expect(response.status(), await response.text()).toBe(200)
  return response.json()
}

/**
 * Waits for the estimate of a request with the given fields. An estimate the page sent before the
 * awaited change can still answer after it; the page drops that answer, so the test must skip it too.
 */
function nextEstimate(
  page: Page, expected: Partial<ScenarioRunSizeEstimateRequest> = {}, scenario: string = SCENARIO,
): Promise<Response> {
  return page.waitForResponse((response: Response): boolean => {
    if (new URL(response.url()).pathname !== `/api/scenarios/catalog/${scenario}/estimate`
      || response.request().method() !== 'POST') return false
    const body: Record<string, unknown> = response.request().postDataJSON()
    return Object.entries(expected).every(
      ([field, value]: [string, unknown]): boolean => JSON.stringify(body[field]) === JSON.stringify(value),
    )
  })
}

async function readEstimate(response: Response, count: number, baseline: boolean): Promise<ScenarioRunSizeEstimateResponse> {
  expect(response.status(), await response.text()).toBe(200)
  const estimate: ScenarioRunSizeEstimateResponse = await response.json()
  expect(estimate.status).toBe('approximate')
  expect(estimate.estimated_attack_count).toBe(count)
  expect(estimate.components.some(
    (component: ScenarioRunSizeEstimateResponse['components'][number]): boolean => component.is_baseline,
  )).toBe(baseline)
  return estimate
}

async function createPreset(page: Page, preset: ScenarioPreset): Promise<void> {
  const response = await page.request.post('/api/scenario-presets', { headers: compatibilityHeaders(), data: preset })
  expect(response.status(), await response.text()).toBe(201)
  const saved: ScenarioPresetResponse = await response.json()
  expect(saved.issues).toEqual([])
  expect(saved.origin).toBe('stored')
}

/** Presets outlive a test, so each repeat and retry saves its own. */
function presetName(prefix: string, viewName: string, testInfo: TestInfo): string {
  return `${prefix}_${viewName}_repeat${testInfo.repeatEachIndex}_retry${testInfo.retry}`
}

/** Opens a collapsible card and waits for its panel to stop moving, so a click inside it lands. */
async function openCard(toggle: Locator, card: Locator): Promise<void> {
  await openAccordion(toggle, card.locator('.fui-AccordionPanel'))
}

/** The GUI lists a stored scenario only inside a preset (a backend suite), so put it in one. */
async function createSuiteHolding(page: Page, suiteName: string, presetName: string): Promise<void> {
  const response = await page.request.post('/api/scenario-suites', {
    headers: compatibilityHeaders(),
    data: { name: suiteName, schema_version: 1, entries: [{ entry_id: crypto.randomUUID(), preset_name: presetName }] },
  })
  expect(response.status(), await response.text()).toBe(201)
}

async function readPreset(page: Page, name: string): Promise<ScenarioPresetResponse> {
  const response = await page.request.get(`/api/scenario-presets/${name}`, { headers: compatibilityHeaders() })
  expect(response.status(), await response.text()).toBe(200)
  return response.json()
}

async function expectSelection(page: Page, techniques: string[], baseline: boolean): Promise<void> {
  const group = page.getByRole('group', { name: 'Techniques', exact: true })
  for (const name of TECHNIQUES) {
    if (techniques.includes(name)) await expect(group.getByRole('checkbox', { name, exact: true })).toBeChecked()
    else await expect(group.getByRole('checkbox', { name, exact: true })).not.toBeChecked()
  }
  if (baseline) await expect(group.getByRole('checkbox', { name: 'baseline', exact: true })).toBeChecked()
  else await expect(group.getByRole('checkbox', { name: 'baseline', exact: true })).not.toBeChecked()
}

async function tabTo(page: Page, target: Locator): Promise<void> {
  for (let index = 0; index < 80; index += 1) {
    await page.keyboard.press('Tab')
    if (await target.evaluate((element: Element): boolean => element === document.activeElement)) return
  }
  await expect(target, 'The control must be reachable with Tab.').toBeFocused()
}

async function expectUnclipped(page: Page, target: Locator): Promise<void> {
  await target.evaluate((element: Element): void => {
    element.scrollIntoView({ block: 'center', inline: 'nearest', behavior: 'instant' })
  })
  await expect(target).toBeVisible()
  const bounds = await target.boundingBox()
  expect(bounds).not.toBeNull()
  if (!bounds) throw new Error('The visible control has no browser bounds.')
  const viewport = page.viewportSize()
  if (!viewport) throw new Error('The test requires a fixed viewport.')
  expect(bounds.x).toBeGreaterThanOrEqual(0)
  expect(bounds.x + bounds.width).toBeLessThanOrEqual(viewport.width)
  expect(bounds.y).toBeGreaterThanOrEqual(0)
  expect(bounds.y + bounds.height).toBeLessThanOrEqual(viewport.height)
}

async function capture(page: Page, testInfo: TestInfo, viewName: string, state: string): Promise<void> {
  const name = `${viewName}-${state}`
  const directory = process.env.PYRIT_TECHNIQUES_SCREENSHOT_DIR ?? testInfo.outputDir
  await mkdir(directory, { recursive: true })
  const screenshot = path.join(directory, `${name}.png`)
  const head = execFileSync('git', ['rev-parse', 'HEAD'], { encoding: 'utf8' }).trim()
  const status = execFileSync('git', ['status', '--porcelain'], { encoding: 'utf8' }).trim()
  expect(getCompatibilityId()).toMatch(new RegExp(`\\+g${head}$`))
  const provenance = {
    state, test: testInfo.titlePath, retry: testInfo.retry, viewport: page.viewportSize(), url: page.url(),
    captured_at: new Date().toISOString(), source_head: head, worktree_status: status,
    compatibility_id: getCompatibilityId(),
    fixture: 'scenario_techniques_backend.py; private SQLite and preset storage; local target and SubStringScorer',
    isolation: (await control(page, 'status')).isolation,
    fault_injection: state.includes('loading') ? 'One configured estimate deliberately held before the real service.'
      : state.includes('error') ? 'One configured estimate deliberately returned HTTP 503.' : null,
  }
  await page.screenshot({ path: screenshot, animations: 'disabled' })
  await writeFile(path.join(directory, `${name}.json`), JSON.stringify(provenance, null, 2))
  await testInfo.attach(state, { path: screenshot, contentType: 'image/png' })
  await testInfo.attach(`${state}-provenance`, { body: JSON.stringify(provenance, null, 2), contentType: 'application/json' })
}

for (const view of VIEWPORTS) {
  test.describe(view.name, (): void => {
    test.use({ viewport: view.viewport, hasTouch: view.touch, isMobile: view.touch })

    test.beforeEach(async ({ page }: { page: Page }): Promise<void> => {
      const { isolation } = await control(page, 'reset')
      expect(path.relative(path.resolve('..'), isolation.fixture_root)).toMatch(/^\.pyrit_cache[\\/]/)
      for (const location of [isolation.database_path, isolation.configuration_root, isolation.preset_source]) {
        const relative = path.relative(isolation.fixture_root, location)
        expect(path.isAbsolute(relative)).toBe(false)
        expect(relative.split(path.sep)[0]).not.toBe('..')
      }
    })

    test.afterEach(async ({ page }: { page: Page }): Promise<void> => {
      await control(page, 'reset')
    })

    test('edits a saved preset and preserves its selection through real estimates and execution', async (
      { page }: { page: Page }, testInfo: TestInfo,
    ): Promise<void> => {
      const name = presetName('techniques', view.name, testInfo)
      const errors: string[] = []
      page.on('pageerror', (error: Error): void => { errors.push(error.message) })
      await createPreset(page, {
        name, scenario_name: SCENARIO, techniques: ['offline_plain'], include_baseline: true,
        description: 'Original local acceptance preset.',
      })

      await createSuiteHolding(page, `${name}_set`, name)

      await page.goto(PRESETS_ROUTE)
      await page.getByRole('region', { name: 'Default Labels' }).getByRole('button', { name: 'Clear', exact: true }).click()
      await openCard(
        page.getByRole('button', { name: new RegExp(`^${name}_set 1 scenario`) }),
        page.getByTestId(`registry-suite-${name}_set`),
      )
      await page.getByRole('button', { name: `Edit ${name}`, exact: true }).click()
      await expect(page).toHaveURL(presetEditorRoutePath(name))
      await expect(page.getByTestId('scenario-preset-editor')).toBeVisible({ timeout: 30_000 })
      await expectSelection(page, ['offline_plain'], true)
      await page.getByRole('checkbox', { name: 'offline_plain', exact: true }).uncheck()
      await page.getByRole('checkbox', { name: 'offline_base64', exact: true }).check()
      await page.getByRole('checkbox', { name: 'baseline', exact: true }).uncheck()
      await page.getByRole('textbox', { name: 'Description', exact: true }).fill('Edited local technique selection.')
      await page.getByRole('group', { name: 'Techniques', exact: true }).scrollIntoViewIfNeeded()
      await capture(page, testInfo, view.name, 'preset-edited')
      await page.getByRole('button', { name: 'Save scenario', exact: true }).click()
      await expect(page).toHaveURL(PRESETS_ROUTE)
      const saved = await readPreset(page, name)
      expect(saved.preset).toMatchObject({
        techniques: ['offline_base64'], include_baseline: false, description: 'Edited local technique selection.',
      })

      await page.goto(presetScannerRoutePath(SCENARIO, name))
      await expect(page.getByTestId('preset-seed-banner')).toContainText(name)
      await expectSelection(page, ['offline_base64'], false)
      const estimate = page.getByTestId('run-estimate')
      const total = estimate.getByRole('term').filter({ hasText: 'Total atomic attacks' })
        .locator('..').getByRole('definition')
      const targeted = nextEstimate(page, { target_name: TARGET })
      await page.getByRole('combobox', { name: 'Objective Target', exact: true }).selectOption(TARGET)
      const targetedResponse = await targeted
      expect(targetedResponse.request().postDataJSON()).toMatchObject({
        techniques: ['offline_base64'], include_baseline: false, target_name: TARGET,
      })
      await readEstimate(targetedResponse, 1, false)
      await expect(total).toHaveText('Up to 1')
      await expect(estimate.getByRole('status')).toHaveCount(0)
      await tabTo(page, page.getByRole('checkbox', { name: 'offline_rot13', exact: true }))
      const selected = nextEstimate(page, { techniques: ['offline_base64', 'offline_rot13'] })
      await page.keyboard.press('Space')
      const selectedResponse = await selected
      expect(selectedResponse.request().postDataJSON()).toMatchObject({
        techniques: ['offline_base64', 'offline_rot13'], include_baseline: false,
      })
      await readEstimate(selectedResponse, 2, false)
      await expect(total).toHaveText('Up to 2')
      await expect(estimate.getByRole('status')).toHaveCount(0)
      await expectSelection(page, ['offline_base64', 'offline_rot13'], false)
      const plain = page.getByRole('checkbox', { name: 'offline_plain', exact: true })
      await expect(plain).toBeDisabled()
      await expect(plain).toHaveAccessibleDescription(/at most 2.*[Cc]lear a selected technique/)

      await control(page, 'hold')
      const held = nextEstimate(page, { target_name: ALTERNATE_TARGET })
      await page.getByRole('combobox', { name: 'Objective Target', exact: true }).selectOption(ALTERNATE_TARGET)
      await expect.poll(async (): Promise<boolean> => (await control(page, 'status')).waiting).toBe(true)
      await expectSelection(page, ['offline_base64', 'offline_rot13'], false)
      await expect(estimate.getByRole('status')).toContainText('Updating estimate')
      await expect(total).toHaveText('Up to 2')
      await estimate.scrollIntoViewIfNeeded()
      await capture(page, testInfo, view.name, 'estimate-loading')
      await control(page, 'release')
      const heldResponse = await held
      expect(heldResponse.request().postDataJSON()).toMatchObject({
        techniques: ['offline_base64', 'offline_rot13'], include_baseline: false, target_name: ALTERNATE_TARGET,
      })
      await readEstimate(heldResponse, 2, false)
      await expect(total).toHaveText('Up to 2')
      await expect(estimate.getByRole('status')).toHaveCount(0)
      await expectSelection(page, ['offline_base64', 'offline_rot13'], false)

      await control(page, 'fail')
      const failed = nextEstimate(page, { include_baseline: true })
      await page.getByRole('checkbox', { name: 'baseline', exact: true }).check()
      const failedResponse = await failed
      expect(failedResponse.status()).toBe(503)
      expect(failedResponse.request().postDataJSON()).toMatchObject({
        techniques: ['offline_base64', 'offline_rot13'], include_baseline: true, target_name: ALTERNATE_TARGET,
      })
      await expect(estimate.getByRole('status')).toContainText(FAILURE)
      await expect(total).toHaveText('Up to 2')
      await expectSelection(page, ['offline_base64', 'offline_rot13'], true)
      await estimate.scrollIntoViewIfNeeded()
      await capture(page, testInfo, view.name, 'estimate-error')

      const refreshed = nextEstimate(page, { include_baseline: true, target_name: TARGET })
      await page.getByRole('combobox', { name: 'Objective Target', exact: true }).selectOption(TARGET)
      const refreshedResponse = await refreshed
      await readEstimate(refreshedResponse, 3, true)
      await expect(total).toHaveText('Up to 3')
      await expect(estimate.getByRole('status')).toHaveCount(0)
      const estimateRequest: ScenarioRunSizeEstimateRequest = refreshedResponse.request().postDataJSON()
      expect(estimateRequest).toMatchObject({
        techniques: ['offline_base64', 'offline_rot13'], include_baseline: true, target_name: TARGET,
      })
      await expectSelection(page, ['offline_base64', 'offline_rot13'], true)
      const baseline = page.getByRole('checkbox', { name: 'baseline', exact: true })
      await tabTo(page, baseline)
      await expectUnclipped(page, baseline)
      await expect(baseline).toBeFocused()
      expect(await baseline.evaluate((element: Element): boolean => element.matches(':focus-visible'))).toBe(true)
      await capture(page, testInfo, view.name, 'selection-keyboard-focus')

      const launch = page.getByRole('button', { name: 'Launch scan', exact: true })
      await expect(launch).toBeEnabled()
      await tabTo(page, launch)
      await expectUnclipped(page, launch)
      await page.keyboard.press('Enter')
      const preview = page.getByRole('dialog', { name: 'Run preview' })
      await expect(preview).toHaveCSS('opacity', '1')
      await expect(preview.getByText('offline_base64', { exact: true })).toBeVisible()
      await expect(preview.getByText('offline_rot13', { exact: true })).toBeVisible()
      await expect(preview.getByText('baseline', { exact: true })).toBeVisible()
      await expect(preview.getByText('offline_plain', { exact: true })).toHaveCount(0)
      await expect(preview.getByText('Up to 3 attacks', { exact: true })).toBeVisible()
      await page.keyboard.press('Escape')
      await expect(preview).toHaveCount(0)
      await expect(launch).toBeFocused()
      await page.keyboard.press('Enter')
      await expect(preview).toHaveCSS('opacity', '1')
      await expect(preview.getByText('Up to 3 attacks', { exact: true })).toBeVisible()
      const confirm = preview.getByRole('button', { name: 'Launch scan', exact: true })
      await tabTo(page, confirm)
      await expectUnclipped(page, confirm)
      if (view.touch) {
        expect(await page.evaluate((): boolean => matchMedia('(pointer: coarse)').matches)).toBe(true)
        for (const action of [confirm, preview.getByRole('button', { name: 'Cancel', exact: true })]) {
          await expect.poll(async (): Promise<number | undefined> => (await action.boundingBox())?.height)
            .toBeGreaterThanOrEqual(44)
          await expectUnclipped(page, action)
        }
      }
      await expect(confirm).toBeFocused()
      await capture(page, testInfo, view.name, 'run-preview')
      const launched = page.waitForResponse((response: Response): boolean =>
        new URL(response.url()).pathname === '/api/scenarios/runs' && response.request().method() === 'POST',
      )
      await page.keyboard.press('Enter')
      const launchResponse = await launched
      expect(launchResponse.status(), await launchResponse.text()).toBe(202)
      const request: RunScenarioRequest = launchResponse.request().postDataJSON()
      expect(request).toMatchObject({ ...estimateRequest, scenario_name: SCENARIO })
      const summary: ScenarioRunSummary = await launchResponse.json()
      const runId = summary.scenario_result_id
      await expect(page).toHaveURL(scenarioRunRoutePath(runId))
      await expect(page.getByTestId('run-state-badge')).toHaveText('Completed', { timeout: 30_000 })
      const configuration = await page.request.get(`/api/scenarios/runs/${runId}/launch-configuration`, {
        headers: compatibilityHeaders(),
      })
      expect(configuration.status()).toBe(200)
      const savedConfiguration: RunScenarioRequest = await configuration.json()
      const { prepare_in_background: prepareInBackground, ...durableRequest } = request
      expect(prepareInBackground).toBe(true)
      expect(savedConfiguration.prepare_in_background).toBe(false)
      expect(savedConfiguration).toMatchObject(durableRequest)
      const progressResponse = await page.request.get(`/api/scenarios/runs/${runId}/progress`, {
        headers: compatibilityHeaders(),
      })
      expect(progressResponse.status()).toBe(200)
      const progress: ScenarioRunProgress = await progressResponse.json()
      expect(progress.plan_complete).toBe(true)
      expect(progress.plan?.atomic_groups.filter(
        (group: ScenarioRunPlanAtomicGroup): boolean => group.kind === 'baseline',
      )).toHaveLength(1)
      expect(progress.plan?.atomic_groups.filter((group: ScenarioRunPlanAtomicGroup): boolean => group.kind !== 'baseline')
        .map((group: ScenarioRunPlanAtomicGroup): string | null | undefined => group.technique_name).sort())
        .toEqual(['offline_base64', 'offline_rot13'])
      expect(progress.results).toHaveLength(3)
      expect(progress.results.every((result: ScenarioProgressResult): boolean => result.outcome === 'success')).toBe(true)
      const executionEvidence = JSON.stringify({
        source_head: execFileSync('git', ['rev-parse', 'HEAD'], { encoding: 'utf8' }).trim(),
        compatibility_id: getCompatibilityId(), scenario_result_id: runId, viewport: page.viewportSize(),
        estimate_request: estimateRequest, launch_request: request, saved_configuration: savedConfiguration, progress,
        estimate_requests: {
          preset_target: targetedResponse.request().postDataJSON(),
          edited_selection: selectedResponse.request().postDataJSON(),
          held: heldResponse.request().postDataJSON(),
          failed: failedResponse.request().postDataJSON(),
          refreshed: estimateRequest,
        },
      }, null, 2)
      const evidencePath = path.join(
        process.env.PYRIT_TECHNIQUES_SCREENSHOT_DIR ?? testInfo.outputDir, `${view.name}-execution-evidence.json`,
      )
      await writeFile(evidencePath, executionEvidence)
      await testInfo.attach('execution-evidence', { path: evidencePath, contentType: 'application/json' })
      await capture(page, testInfo, view.name, 'completed-run')
      expect((await readPreset(page, name)).preset).toEqual(saved.preset)
      expect(errors).toEqual([])
    })

    test('uses scenario-relative defaults and explains a forbidden baseline', async (
      { page }: { page: Page }, testInfo: TestInfo,
    ): Promise<void> => {
      await page.goto('/scanner/launch')
      // Scenarios registered outside PyRIT's packages are listed under Other scenarios.
      await openCard(
        page.getByRole('button', { name: /^Other scenarios/ }),
        page.getByTestId('scenario-module-other-scenarios'),
      )
      for (const [scenarioName, technique, policy, baseline] of [
        [SCENARIO, 'offline_plain', 'enabled', true],
        ['technique_no_baseline', 'offline_rot13', 'forbidden', false],
        ['technique_optional_baseline', 'offline_base64', 'disabled', false],
      ] as const) {
        const metadataResponse = await page.request.get(`/api/scenarios/catalog/${scenarioName}`, {
          headers: compatibilityHeaders(),
        })
        expect(metadataResponse.status(), await metadataResponse.text()).toBe(200)
        const metadata: RegisteredScenario = await metadataResponse.json()
        expect(metadata.default_techniques).toEqual([technique])
        expect(metadata.baseline_policy).toBe(policy)
        expect(metadata.include_baseline_by_default).toBe(baseline)
        await page.getByRole('link', { name: scenarioName, exact: true }).click()
        await expect(page).toHaveURL(`/scanner/launch/${scenarioName}`)
        await expectSelection(page, metadata.default_techniques, metadata.include_baseline_by_default)
        const checkbox = page.getByRole('checkbox', { name: 'baseline', exact: true })
        if (policy === 'forbidden') {
          await expect(checkbox).toBeDisabled()
          await expect(checkbox).toHaveAccessibleDescription('This scenario does not support a baseline comparison.')
          await expect(page.getByText('This scenario does not support a baseline comparison.')).toBeVisible()
          await expectUnclipped(page, checkbox)
          await capture(page, testInfo, view.name, 'baseline-unavailable')
        } else {
          await expect(checkbox).toBeEnabled()
          await tabTo(page, checkbox)
          await expectUnclipped(page, checkbox)
          await capture(page, testInfo, view.name, `baseline-${policy}`)
        }
        await page.getByRole('checkbox', { name: technique, exact: true }).uncheck()
        await page.getByRole('checkbox', {
          name: technique === 'offline_plain' ? 'offline_base64' : 'offline_plain', exact: true,
        }).check()
        if (policy !== 'forbidden') await checkbox.setChecked(!baseline)
        await page.getByRole('link', { name: 'Back to Launch', exact: true }).click()
        await expect(page).toHaveURL('/scanner/launch?open=other-scenarios')
      }
    })

    test('keeps an unpinned preset tracking scenario defaults after a real description edit', async (
      { page }: { page: Page }, testInfo: TestInfo,
    ): Promise<void> => {
      const name = presetName('techniques_defaults', view.name, testInfo)
      await createPreset(page, { name, scenario_name: 'technique_optional_baseline' })
      await page.goto(presetEditorRoutePath(name))
      await expectSelection(page, ['offline_base64'], false)
      await page.getByRole('textbox', { name: 'Description', exact: true }).fill('Keep scenario-owned defaults.')
      await page.getByRole('button', { name: 'Save scenario', exact: true }).click()
      await expect(page).toHaveURL(PRESETS_ROUTE)
      const saved = await readPreset(page, name)
      expect(saved.preset.techniques ?? null).toBeNull()
      expect(saved.preset.include_baseline ?? null).toBeNull()
      await page.goto(presetScannerRoutePath('technique_optional_baseline', name))
      await expectSelection(page, ['offline_base64'], false)
      const estimated = nextEstimate(page, { target_name: TARGET }, 'technique_optional_baseline')
      await page.getByRole('combobox', { name: 'Objective Target', exact: true }).selectOption(TARGET)
      await readEstimate(await estimated, 1, false)
    })

    test('expands a saved aggregate using the real scenario catalog without selecting unrelated techniques', async (
      { page }: { page: Page }, testInfo: TestInfo,
    ): Promise<void> => {
      const name = presetName('techniques_aggregate', view.name, testInfo)
      await createPreset(page, {
        name, scenario_name: SCENARIO, techniques: ['encoded'], include_baseline: false,
      })
      const estimated = nextEstimate(page)
      await page.goto(presetScannerRoutePath(SCENARIO, name))
      await expectSelection(page, ['offline_base64', 'offline_rot13'], false)
      await readEstimate(await estimated, 2, false)
      expect((await readPreset(page, name)).preset.techniques).toEqual(['encoded'])
    })

    test('creates a preset, adds and shares a scenario, removes it, and deletes the preset', async (
      { page }: { page: Page }, testInfo: TestInfo,
    ): Promise<void> => {
      const headers = compatibilityHeaders()
      const name = presetName('presets', view.name, testInfo)
      const firstScenario = `${name}_${SCENARIO}`
      const secondScenario = `${firstScenario}_2`
      const readSuite = async (suiteName: string) => page.request.get(`/api/scenario-suites/${suiteName}`, { headers })
      const card = page.getByTestId(`registry-suite-${name}`)
      const toggle = page.getByRole('button', { name: new RegExp(`^${name} \\d scenarios?$`) })
      const chooseScenario = async (dialog: Locator): Promise<void> => {
        await dialog.getByRole('combobox', { name: /^Scenario/ }).click()
        await page.getByRole('option', { name: SCENARIO, exact: true }).click()
      }

      await page.goto(PRESETS_ROUTE)
      const newPreset = page.getByRole('button', { name: 'New preset', exact: true })
      await newPreset.click()
      await page.keyboard.press('Escape')
      await expect(newPreset).toBeFocused()
      await newPreset.click()
      const create = page.getByRole('dialog', { name: 'New preset' })
      await create.getByRole('textbox', { name: /^Name/ }).fill(name)
      await create.getByRole('textbox', { name: 'Description' }).fill('Local acceptance preset.')
      await chooseScenario(create)
      await create.getByRole('button', { name: 'Create', exact: true }).click()
      await expect(create).toHaveCount(0)
      await expect(card.getByRole('heading', { level: 2 })).toHaveText(`${name} 1 scenario`)
      await expect(card.getByText(`Configuration: ${firstScenario}`)).toBeVisible()

      // Closing a dialog returns focus to the button that opened it.
      const editPreset = page.getByRole('button', { name: `Edit ${name}`, exact: true })
      await editPreset.click()
      await page.getByRole('dialog', { name: `Edit ${name}` }).getByRole('button', { name: 'Cancel', exact: true }).click()
      await expect(editPreset).toBeFocused()
      const addScenario = page.getByRole('button', { name: `Add scenario to ${name}`, exact: true })
      await addScenario.click()
      await page.keyboard.press('Escape')
      await expect(addScenario).toBeFocused()

      await addScenario.click()
      const add = page.getByRole('dialog', { name: `Add a scenario to ${name}` })
      await chooseScenario(add)
      await add.getByRole('button', { name: 'Add', exact: true }).click()
      await expect(add).toHaveCount(0)
      await expect(card.getByText(`Configuration: ${secondScenario}`)).toBeVisible()
      const added = await (await readSuite(name)).json()
      expect(added.suite.entries.map((entry: { preset_name: string }) => entry.preset_name))
        .toEqual([firstScenario, secondScenario])

      await createSuiteHolding(page, `${name}_shared`, firstScenario)
      await page.reload()
      await openCard(toggle, card)
      await expect(card.getByTestId(`suite-member-${added.suite.entries[0].entry_id}`))
        .toContainText('Also in 1 other preset')
      await card.getByRole('button', { name: `Edit ${firstScenario}`, exact: true }).click()
      const warning = page.getByRole('dialog', { name: `${firstScenario} is shared` })
      await expect(warning).toContainText(`This scenario configuration is also used in ${name}_shared.`)
      await warning.getByRole('button', { name: 'Cancel', exact: true }).click()
      await expect(card.getByRole('button', { name: `Edit ${firstScenario}`, exact: true })).toBeFocused()
      await card.getByRole('button', { name: `Edit ${firstScenario}`, exact: true }).click()
      await warning.getByRole('button', { name: 'Edit for all presets' }).click()
      await expect(page).toHaveURL(presetEditorRoutePath(firstScenario))
      await expect(page.getByRole('heading', { level: 1, name: `Edit ${SCENARIO}` })).toBeVisible()
      await page.getByRole('button', { name: 'Cancel', exact: true }).click()

      await openCard(toggle, card)
      await card.getByRole('button', { name: `Remove ${secondScenario} from ${name}`, exact: true }).click()
      await expect(card.getByRole('heading', { level: 2 })).toHaveText(`${name} 1 scenario`)
      const removed = await (await readSuite(name)).json()
      expect(removed.suite.entries.map((entry: { preset_name: string }) => entry.preset_name)).toEqual([firstScenario])
      expect((await readPreset(page, secondScenario)).preset.scenario_name).toBe(SCENARIO)

      // Removing a scenario only removes it from the preset, so its saved configuration can be added back.
      await addScenario.click()
      await add.getByRole('radio', { name: 'A saved scenario configuration' }).click()
      await add.getByRole('combobox', { name: /^Scenario configuration/ }).click()
      await page.getByRole('option', { name: `${secondScenario} (${SCENARIO})`, exact: true }).click()
      await add.getByRole('button', { name: 'Add', exact: true }).click()
      await expect(add).toHaveCount(0)
      const readded = await (await readSuite(name)).json()
      expect(readded.suite.entries.map((entry: { preset_name: string }) => entry.preset_name))
        .toEqual([firstScenario, secondScenario])

      const deletePreset = page.getByRole('button', { name: `Delete ${name}`, exact: true })
      await deletePreset.click()
      await page.getByRole('dialog', { name: `Delete ${name}?` }).getByRole('button', { name: 'Cancel', exact: true }).click()
      await expect(deletePreset).toBeFocused()
      await deletePreset.click()
      await page.getByRole('dialog', { name: `Delete ${name}?` }).getByRole('button', { name: 'Delete', exact: true }).click()
      await expect(card).toHaveCount(0)
      await expect(page.getByRole('button', { name: 'New preset', exact: true })).toBeFocused()
      expect((await readSuite(name)).status()).toBe(404)
      expect((await readPreset(page, firstScenario)).preset.scenario_name).toBe(SCENARIO)
    })
  })
}
