import { readdirSync } from 'node:fs'

import { screenLoaders, type ScreenLoaderName } from '../src/screenLoaders'
import { expect, test, type Page } from './_fixtures'
import { waitForAppReady } from './_runtime'

// The dev server serves source modules, so only a production build has the files checked here.
test.skip(
  process.env.E2E_SEEDED_MODE !== 'true' || process.env.E2E_PRODUCTION_FRONTEND !== 'true',
  'Set E2E_SEEDED_MODE=true and E2E_PRODUCTION_FRONTEND=true to test the production build',
)

// Each loader is named after its component file: chatWindow loads ChatWindow, built as ChatWindow-<hash>.js.
const builtName = (screen: ScreenLoaderName) => `${screen.charAt(0).toUpperCase()}${screen.slice(1)}-`
const screens = Object.keys(screenLoaders) as ScreenLoaderName[]

function recordRequests(page: Page): string[] {
  const urls: string[] = []
  page.on('request', (request) => urls.push(request.url()))
  return urls
}

const requestedScreens = (urls: string[]) =>
  screens.filter((screen) => urls.some((url) => url.includes(`/assets/${builtName(screen)}`)))

test('every screen is built into its own file', () => {
  const builtFiles = readdirSync('dist/assets')

  const missing = screens.filter(
    (screen) => !builtFiles.some((file) => file.startsWith(builtName(screen)) && file.endsWith('.js')),
  )
  expect(missing).toEqual([])
})

test('Home downloads no screen, and a click downloads only the one opened', async ({ page }) => {
  // Data saver turns off background prefetch, so every screen file requested here is needed by the page.
  await page.addInitScript(() => {
    Object.defineProperty(navigator, 'connection', { value: { saveData: true } })
  })
  const urls = recordRequests(page)

  await page.goto('/')
  await waitForAppReady(page)
  await expect(page.getByRole('heading', { name: 'Home', exact: true })).toBeVisible()
  expect(urls.some((url) => url.includes('/assets/index-'))).toBe(true)
  expect(requestedScreens(urls)).toEqual([])

  await page.getByRole('button', { name: 'Analytics', exact: true }).click()
  await expect(page.getByRole('heading', { name: 'Analytics', exact: true })).toBeVisible()
  expect(requestedScreens(urls)).toEqual(['analyticsPage'])
})

test('Datasets is downloaded in the background, and not again when opened', async ({ page }) => {
  const urls = recordRequests(page)
  const datasetDownloads = () =>
    urls.filter((url) => url.includes(`/assets/${builtName('datasetCatalog')}`) && url.endsWith('.js'))

  await page.goto('/')
  await waitForAppReady(page)
  await expect.poll(datasetDownloads, { timeout: 15_000 }).toHaveLength(1)

  await page.getByRole('button', { name: 'Datasets', exact: true }).click()
  await expect(page.getByRole('heading', { name: 'Datasets', exact: true })).toBeVisible()
  expect(datasetDownloads()).toHaveLength(1)
})
