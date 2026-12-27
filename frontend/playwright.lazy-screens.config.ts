import process from 'node:process'

import { defineConfig, devices } from '@playwright/test'

import base, { createSeededBackendConfigFile } from './playwright.config'

const frontendPort = Number(process.env.E2E_FRONTEND_PORT ?? '18725')
const backendPort = Number(process.env.PYRIT_E2E_BACKEND_PORT ?? '18726')
for (const port of [frontendPort, backendPort]) {
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    throw new Error('Lazy-screens frontend and backend ports must be valid TCP ports.')
  }
}
const frontendUrl = `http://127.0.0.1:${frontendPort}`
const backendUrl = `http://127.0.0.1:${backendPort}`
// A temporary config keeps the backend away from the recipes saved on the machine running the tests.
// Workers load this file too, but only the main process starts the backend.
const backendConfigFile = process.env.TEST_WORKER_INDEX === undefined ? createSeededBackendConfigFile() : ''

// These tests read which files the browser downloads, so they need the production build:
// the dev server does not split the app into the same files.
export default defineConfig({
  ...base,
  testMatch: 'lazy-screens.spec.ts',
  testIgnore: [],
  use: {
    ...base.use,
    baseURL: frontendUrl,
    storageState: {
      cookies: [],
      origins: [{
        origin: frontendUrl,
        localStorage: [{ name: 'pyrit-tour-completed', value: 'true' }],
      }],
    },
  },
  projects: [{ name: 'lazy-screens', use: { ...devices['Desktop Chrome'] } }],
  webServer: [
    {
      command: 'cd .. && uv run --no-sync python -m pyrit.backend.pyrit_backend '
        + `--auth-mode local --host 127.0.0.1 --port ${backendPort} --log-level warning `
        + `--config-file "${backendConfigFile}"`,
      env: { PYRIT_DEV_MODE: 'true' },
      url: `${backendUrl}/api/health`,
      reuseExistingServer: false,
      timeout: 120_000,
    },
    {
      command: `npx vite preview --host 127.0.0.1 --port ${frontendPort} --strictPort`,
      env: { PYRIT_BACKEND_URL: backendUrl },
      url: frontendUrl,
      reuseExistingServer: false,
      timeout: 120_000,
    },
  ],
})
