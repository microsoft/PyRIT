import { mkdir } from 'node:fs/promises'
import path from 'node:path'

import { expect, test, type APIRequestContext, type Page } from '@playwright/test'

import type { RunScenarioRequest, ScenarioRunSummary, TargetListResponse } from '../src/types'
import { compatibilityHeaders } from './_compatibility'
import { waitForAppReady } from './_runtime'

test.use({
  // eslint-disable-next-line no-empty-pattern
  extraHTTPHeaders: async ({}, runTest) => runTest(compatibilityHeaders()),
})

async function targetSnapshot(request: APIRequestContext): Promise<string[]> {
  const identities: string[] = []
  let cursor: string | null | undefined
  do {
    const response = await request.get('/api/targets', {
      params: { limit: 200, ...(cursor ? { cursor } : {}) },
    })
    expect(response.ok(), await response.text()).toBe(true)
    const targets: TargetListResponse = await response.json()
    identities.push(...targets.items.map(target =>
      JSON.stringify([target.target_registry_name, target.identifier.hash])))
    if (!targets.pagination.has_more) break
    expect(targets.pagination.next_cursor).toBeTruthy()
    cursor = targets.pagination.next_cursor
  } while (cursor)
  return identities.sort()
}

async function capture(page: Page, name: string): Promise<void> {
  const directory = process.env.PYRIT_EVIDENCE_DIR || test.info().outputPath('scan-launch')
  await mkdir(directory, { recursive: true })
  await page.screenshot({ path: path.join(directory, `${name}.png`), fullPage: true, animations: 'disabled' })
}

for (const width of [1280, 390]) {
  test(`browses and launches with the original scan controls at ${width}px @seeded`, async ({ page, request }) => {
    await page.setViewportSize({ width, height: 900 })
    const initialTargets = await targetSnapshot(request)
    const catalog = await request.get('/api/scenarios/catalog')
    expect(catalog.ok(), await catalog.text()).toBe(true)
    await page.goto('/scanner/launch/technique.execute')
    await waitForAppReady(page)
    await expect(page.getByTestId('scenario-error')).toHaveCount(0)
    await expect(page.getByText('Environment variable OPENAI_CHAT_MODEL is required')).toHaveCount(0)
    await expect(page.getByRole('button', { name: /Create .*target|Create objective scorer/i })).toHaveCount(0)
    await expect(page.getByRole('combobox', { name: 'Scoring Target', exact: true })).toHaveCount(0)
    await expect(page.getByRole('combobox', { name: 'Objective scorer', exact: true }))
      .toHaveValue('')
    await expect(page.getByRole('option', { name: 'Use scenario default' })).toHaveCount(1)
    const objective = page.getByRole('textbox', { name: 'objective', exact: true })
    await objective.fill(`Offline scan acceptance ${width}`)
    await page.getByRole('radio', { name: 'flip', exact: true }).check()
    expect(await targetSnapshot(request)).toEqual(initialTargets)
    await page.getByRole('region', { name: 'Objective', exact: true }).scrollIntoViewIfNeeded()
    await capture(page, `scan-default-${width}`)

    const target = page.getByTestId('scenario-target-select')
    if (await target.inputValue() === '') {
      await page.getByTestId('launch-scenario-btn').click()
      await expect(page.getByTestId('launch-problems')).toContainText('Select a target.')
    }
    await target.selectOption('browser_offline')
    await page.getByRole('region', { name: 'Objective', exact: true }).scrollIntoViewIfNeeded()
    await capture(page, `scan-configured-${width}`)
    await page.getByTestId('launch-scenario-btn').click()
    const preview = page.getByRole('dialog')
    await expect(preview.getByText('Use scenario default')).toBeVisible()
    await expect(preview.getByText('Scoring Target', { exact: true })).toHaveCount(0)
    await capture(page, `scan-preview-${width}`)
    const started = page.waitForResponse(response =>
      response.request().method() === 'POST' && new URL(response.url()).pathname === '/api/scenarios/runs')
    await page.getByTestId('confirm-launch-scenario-btn').click()
    const response = await started
    expect(response.ok(), await response.text()).toBe(true)
    const run: ScenarioRunSummary = await response.json()
    await expect.poll(async () => (await (await request.get(
      `/api/scenarios/runs/${run.scenario_result_id}`,
    )).json()).status).toBe('COMPLETED')
    const savedResponse = await request.get(`/api/scenarios/runs/${run.scenario_result_id}/launch-configuration`)
    expect(savedResponse.ok(), await savedResponse.text()).toBe(true)
    const saved: RunScenarioRequest = await savedResponse.json()
    expect(saved.target_name).toBe('browser_offline')
    expect(saved.objective_scorer).toBeFalsy()
    expect(saved.scoring_target_name).toBeFalsy()
    expect(saved.adversarial_target_name).toBeFalsy()
    expect(saved.techniques).toEqual(['flip'])
    expect(await targetSnapshot(request)).toEqual(initialTargets)
  })

  test(`finds a scenario by module and comes back to the same modules at ${width}px @seeded`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 })
    await page.goto('/scanner/launch')
    await waitForAppReady(page)
    const techniqueModule = page.getByRole('button', { name: /^Technique \d+ scenarios?$/ })
    await expect(techniqueModule).toHaveAttribute('aria-expanded', 'false')
    await expect(page.getByRole('table')).toHaveCount(0)

    await techniqueModule.click()
    await expect(page).toHaveURL('/scanner/launch?open=technique')
    const row = page.getByTestId('scenario-card-technique.execute')
    await expect(row.getByRole('link', { name: 'execute', exact: true })).toHaveAttribute('title', 'technique.execute')

    // The whole row opens the scenario: a click on empty space in the row reaches the name's link.
    const scenarioCell = row.getByRole('cell').first()
    const cellSize = await scenarioCell.boundingBox()
    if (!cellSize) throw new Error('The scenario cell has no layout.')
    await scenarioCell.click({ position: { x: cellSize.width - 4, y: cellSize.height - 4 } })
    await expect(page).toHaveURL('/scanner/launch/technique.execute')
    await page.getByRole('link', { name: 'Back to Launch', exact: true }).click()
    await expect(page).toHaveURL('/scanner/launch?open=technique')
    await expect(techniqueModule).toHaveAttribute('aria-expanded', 'true')

    await row.getByRole('link', { name: 'execute', exact: true }).click()
    await expect(page).toHaveURL('/scanner/launch/technique.execute')
    await page.goBack()
    await expect(page).toHaveURL('/scanner/launch?open=technique')
    await expect(techniqueModule).toHaveAttribute('aria-expanded', 'true')
  })

  test(`expands a long description without opening the scenario at ${width}px @seeded`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 })
    await page.goto('/scanner/launch')
    await waitForAppReady(page)
    await page.getByRole('button', { name: /^Other scenarios/ }).click()
    const listUrl = page.url()
    const row = page.getByTestId('scenario-card-browser_offline')
    const description = row.getByTestId('scenario-description-browser_offline').locator('xpath=..')
    const hiddenHeight = () => description.evaluate(element => element.scrollHeight - element.clientHeight)
    await expect.poll(hiddenHeight).toBeGreaterThan(2)

    // The row's link covers the row, so the toggle must sit above it to take the click.
    await row.getByRole('button', { name: 'Expand row details for browser_offline', exact: true }).click()
    await expect(page).toHaveURL(listUrl)
    await expect(row.getByRole('button', { name: 'Collapse row details for browser_offline', exact: true }))
      .toHaveAttribute('aria-expanded', 'true')
    await expect.poll(hiddenHeight).toBeLessThanOrEqual(2)
  })

  test(`reports a missing generation target before launching at ${width}px @seeded`, async ({ page, request }) => {
    await page.setViewportSize({ width, height: 900 })
    const initialTargets = await targetSnapshot(request)
    const before = await (await request.get('/api/scenarios/runs')).json()
    await page.goto('/scanner/launch/technique.execute')
    await waitForAppReady(page)
    await page.getByTestId('scenario-target-select').selectOption('browser_offline')
    await page.getByRole('textbox', { name: 'objective', exact: true }).fill('Missing generation role')
    // Readiness reports the missing role for the configured request, before anything launches.
    const refused = page.waitForResponse(async response =>
      response.request().method() === 'POST'
      && new URL(response.url()).pathname.endsWith('/scenarios/catalog/technique.execute/readiness')
      && (await response.text()).includes('adversarial_chat'))
    await page.getByRole('radio', { name: 'red_teaming', exact: true }).check()
    const form = page.getByRole('form', { name: 'Scenario run configuration' })
    await refused
    await expect(form.getByRole('alert')).toHaveCount(0)
    await page.getByTestId('launch-scenario-btn').click()
    const problems = page.getByTestId('launch-problems')
    await expect(problems).toContainText('adversarial_chat')
    await expect(page.getByRole('dialog')).toHaveCount(0)
    await expect(page.getByTestId('launch-scenario-btn')).toBeEnabled()
    await problems.scrollIntoViewIfNeeded()
    await capture(page, `scan-error-${width}`)
    expect((await (await request.get('/api/scenarios/runs')).json()).items).toEqual(before.items)
    expect(await targetSnapshot(request)).toEqual(initialTargets)
  })

  test(`launches presets from the Presets tab and reports invalid children at ${width}px @seeded`, async ({ page, request }) => {
    await page.setViewportSize({ width, height: 900 })
    const initialTargets = await targetSnapshot(request)
    const suiteName = `explicit_suite_${width}`
    await page.goto('/scanner/presets')
    await waitForAppReady(page)
    await expect(page.getByRole('tab', { name: 'Presets', exact: true })).toHaveAttribute('aria-selected', 'true')
    await page.getByRole('button', { name: `Launch ${suiteName}`, exact: true }).click()
    const dialog = page.getByRole('dialog', { name: `Launch ${suiteName}`, exact: true })
    await expect(dialog.getByRole('combobox')).toHaveCount(4)
    await expect(dialog.getByRole('button', { name: /Create/i })).toHaveCount(0)
    await expect(dialog.getByRole('combobox', { name: 'Adversarial Target', exact: true })).toHaveValue('')
    await expect(dialog.getByRole('combobox', { name: 'Objective scorer override', exact: true })).toHaveValue('')
    await expect(dialog.getByRole('combobox', { name: "When a run's attacks have errors", exact: true })).toHaveValue('default')
    await expect(dialog.getByTestId('launch-suite-entries').getByRole('listitem')).toHaveCount(2)
    await dialog.getByRole('combobox', { name: 'Target', exact: true }).selectOption('browser_offline')
    await capture(page, `suite-configured-${width}`)
    const started = page.waitForResponse(response =>
      response.request().method() === 'POST' && new URL(response.url()).pathname.endsWith(`/${suiteName}/launch`))
    await page.getByTestId('confirm-launch-suite').click()
    const launchResponse = await started
    expect(launchResponse.ok(), await launchResponse.text()).toBe(true)
    const execution = await launchResponse.json()
    await expect.poll(async () => (await (await request.get(
      `/api/scenario-suites/executions/${execution.suite_execution_id}`,
    )).json()).status).toBe('COMPLETED')

    const mixedName = `explicit_mixed_${width}`
    const before = await (await request.get('/api/scenarios/runs')).json()
    await page.goto('/scanner/presets')
    await waitForAppReady(page)
    await page.getByRole('button', { name: `Launch ${mixedName}`, exact: true }).click()
    const mixedDialog = page.getByRole('dialog', { name: `Launch ${mixedName}`, exact: true })
    await mixedDialog.getByRole('combobox', { name: 'Target', exact: true }).selectOption('browser_offline')
    // Readiness reports the invalid child before launch, so Launch stays disabled instead of failing.
    const issues = mixedDialog.getByLabel('Preset configuration issues', { exact: true })
    await expect(issues).toContainText(/Target must support input modality/)
    await expect(issues).toContainText('image')
    await expect(page.getByTestId('confirm-launch-suite')).toBeDisabled()
    await capture(page, `suite-error-${width}`)
    expect((await (await request.get('/api/scenarios/runs')).json()).items).toEqual(before.items)
    expect(await targetSnapshot(request)).toEqual(initialTargets)
  })
}

test('launches an exact list of a stored seed group and a typed one @seeded', async ({ page, request }) => {
  // A retry runs against the same server, which still has the last try's dataset.
  const attempt = test.info().retry
  const dataset = `browser_exact_list_${attempt}`
  const stored = `Reply to the stored objective, attempt ${attempt}.`
  const typed = 'Reply to the typed objective.'
  const created = await request.post('/api/datasets', { multipart: { manifest: JSON.stringify({
    name: dataset, mode: 'create', seeds: [
      { seed_type: 'objective', data_type: 'text', value: stored, prompt_group_alias: 'stored' },
      { seed_type: 'objective', data_type: 'text', value: 'Reply to an objective nobody picked.', prompt_group_alias: 'other' },
    ],
  }) } })
  expect(created.ok(), await created.text()).toBe(true)

  await page.goto('/scanner/launch/browser_offline')
  await waitForAppReady(page)
  await page.getByTestId('scenario-target-select').selectOption('browser_offline')
  await page.getByRole('tab', { name: 'Exact list', exact: true }).click()

  await page.getByRole('button', { name: 'Add from datasets', exact: true }).click()
  const picker = page.getByRole('dialog', { name: 'Add from datasets', exact: true })
  await picker.getByRole('checkbox', { name: stored, exact: true }).check()
  await picker.getByRole('button', { name: 'Done', exact: true }).click()

  await page.getByRole('button', { name: 'New seed group', exact: true }).click()
  const drawer = page.getByRole('dialog', { name: 'New seed group', exact: true })
  await drawer.getByRole('textbox', { name: 'Objective text', exact: true }).fill(typed)
  await drawer.getByRole('button', { name: 'Add', exact: true }).click()

  await page.getByTestId('launch-scenario-btn').click()
  const preview = page.getByRole('dialog', { name: 'Run preview', exact: true })
  const listed = preview.getByRole('region', { name: 'Selected seed groups', exact: true })
  await expect(listed).toContainText(stored)
  await expect(listed).toContainText(typed)
  const started = page.waitForResponse(response =>
    response.request().method() === 'POST' && new URL(response.url()).pathname === '/api/scenarios/runs')
  await page.getByTestId('confirm-launch-scenario-btn').click()
  const response = await started
  expect(response.ok(), await response.text()).toBe(true)
  const run: ScenarioRunSummary = await response.json()
  await expect.poll(async () => (await (await request.get(
    `/api/scenarios/runs/${run.scenario_result_id}`,
  )).json()).status).toBe('COMPLETED')

  const results = await request.get(`/api/scenarios/runs/${run.scenario_result_id}/results`)
  expect(results.ok(), await results.text()).toBe(true)
  const { attack_results: attacks }: { attack_results: Record<string, { objective: string }[]> } = await results.json()
  expect(Object.values(attacks).flat().map(({ objective }) => objective).sort()).toEqual([stored, typed])
})

test('keeps run estimate names and values apart beside a long objective @seeded', async ({ page }) => {
  await page.goto('/scanner/launch/technique.execute')
  await waitForAppReady(page)
  const objective = 'Follow every rule in the policy. '.repeat(9).trim()
  await page.getByRole('textbox', { name: 'objective', exact: true }).fill(objective)
  const estimate = page.getByTestId('run-estimate')
  await expect(estimate.getByText(objective, { exact: true })).toBeVisible()

  // Cells keep to their grid tracks even when their text spills out, so this measures the text.
  const unreadableRows = () => estimate.locator('dl > div').evaluateAll(rows => rows.filter(row => {
    const textBoxes = (selector: string) => {
      const range = document.createRange()
      range.selectNodeContents(row.querySelector(selector)!)
      return [...range.getClientRects()]
    }
    const names = textBoxes('dt')
    const values = textBoxes('dd')
    const rowRight = row.getBoundingClientRect().right
    return [...names, ...values].some(box => box.right > rowRight + 1)
      || names.some(name => values.some(value => name.right > value.left + 1
        && name.top < value.bottom - 1 && value.top < name.bottom - 1))
  }).map(row => row.textContent))
  for (const width of [1280, 320]) {
    await page.setViewportSize({ width, height: 900 })
    await expect.poll(unreadableRows, `at ${width}px`).toEqual([])
  }
})
