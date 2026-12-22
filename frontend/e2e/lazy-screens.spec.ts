import { expect, test } from '@playwright/test'

test('Analytics is downloaded only when clicked', async ({ page }) => {
  // write down every file the browser asks for
  const files: string[] = []
  page.on('request', (request) => files.push(request.url()))

  // open Home
  await page.goto('/')
  await expect(page.getByRole('heading', { name: 'Home', exact: true })).toBeVisible()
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