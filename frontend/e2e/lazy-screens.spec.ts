import { readdirSync } from 'node:fs'
import { expect, test } from '@playwright/test'

test('Analytics is downloaded only when clicked', async ({ page }) => {
  // write down every file the browser asks for
  const files: string[] = []
  page.on('request', (request) => files.push(request.url()))

  // open Home
  await page.goto('/')
  await expect(page.getByRole('heading', { name: 'Home', exact: true })).toBeVisible()
  // wait for the early downloads to finish
  await expect.poll(() => files.join(), { timeout: 15000 }).toContain('TargetConfig')
  await page.waitForTimeout(3000)
  expect(files.join()).not.toContain('AnalyticsPage')

  // click Analytics
  await page.getByRole('button', { name: 'Analytics', exact: true }).click()
  await expect(page.getByRole('heading', { name: 'Analytics', exact: true })).toBeVisible()
  expect(files.join()).toContain('AnalyticsPage')
})

test('Datasets is downloaded early, and only once', async ({ page }) => {
  const files: string[] = []
  page.on('request', (request) => files.push(request.url()))
  const datasetFiles = () => files.filter((url) => url.includes('DatasetCatalog')).length

  // open Home and click nothing: the file should arrive by itself
  await page.goto('/')
  await expect.poll(datasetFiles, { timeout: 15000 }).toBe(1)

  // click Datasets: it should not download again
  await page.getByRole('button', { name: 'Datasets', exact: true }).click()
  await expect(page.getByRole('heading', { name: 'Datasets', exact: true })).toBeVisible()
  expect(datasetFiles()).toBe(1)
})

// every screen listed in src/screenLoaders.ts
const screens = [
  'ChatWindow',
  'TargetConfig',
  'ConverterRegistry',
  'TechniqueRegistry',
  'RegistryLayout',
  'ScorerRegistry',
  'ScenarioPresetRegistry',
  'Configuration',
  'AttackHistory',
  'AnalyticsPage',
  'OperationDetailPage',
  'OperationsPage',
  'ScenarioHistory',
  'ScenarioCatalog',
  'ScenarioDetail',
  'ScenarioRunPage',
  'ScanConversationRedirect',
  'ScenarioQueuePage',
  'ScenarioPresetEditor',
  'ScannerPresetsPage',
  'ScenarioSuiteExecutionPage',
  'DatasetCatalog',
  'DatasetSelection',
  'PromptGenerationsPage',
  'NewPromptGenerationPage',
  'PromptGenerationPage',
  'FeedbackDialog',
]

test('The first page does not ask for any screen file', async ({ request }) => {
  // the raw page, before any of the app's code has run
  const html = await (await request.get('/')).text()

  // make sure we really got the built page, so the check below cannot pass on nothing
  expect(html).toContain('/assets/index-')

  for (const screen of screens) {
    expect(html, screen).not.toContain(`/assets/${screen}-`)
  }
})

test('Opening Home does not download any screen', async ({ page }) => {
  // pretend "data saver" is on, so the app skips the early downloads
  await page.addInitScript(() => {
    Object.defineProperty(navigator, 'connection', { value: { saveData: true } })
  })

  const files: string[] = []
  page.on('request', (request) => files.push(request.url()))

  await page.goto('/')
  await expect(page.getByRole('heading', { name: 'Home', exact: true })).toBeVisible()
  await page.waitForTimeout(3000)

  for (const screen of screens) {
    expect(files.join(), screen).not.toContain(`/assets/${screen}-`)
  }
})

test('Every screen has its own file', async () => {
  // the folder where the built website ends up
  const builtFiles = readdirSync('dist/assets')

  for (const screen of screens) {
    expect(builtFiles.some((file) => file.startsWith(`${screen}-`)), screen).toBe(true)
  }
})
