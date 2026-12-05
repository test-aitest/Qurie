import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { defineConfig } from '@playwright/test'

const port = 8781
process.env.QURIE_E2E_HOME ??= join(tmpdir(), `qurie-nav-${process.pid}`)
process.env.QURIE_NAV_SHOTS ??= join(tmpdir(), `qurie-nav-shots-${process.pid}`)

export default defineConfig({
  testDir: 'e2e-nav',
  fullyParallel: false,
  workers: 1,
  timeout: 180_000,
  reporter: [['list']],
  use: { baseURL: `http://127.0.0.1:${port}`, viewport: { width: 1440, height: 900 }, channel: 'chrome' },
  webServer: {
    command: `uv run --quiet --directory .. qurie serve --no-open --port ${port}`,
    url: `http://127.0.0.1:${port}/api/health`,
    reuseExistingServer: false,
    timeout: 60_000,
    env: { QURIE_HOME: process.env.QURIE_E2E_HOME, QURIE_ARM: 'sim', QURIE_AGENT: 'none', PYTHONUNBUFFERED: '1' },
  },
})
