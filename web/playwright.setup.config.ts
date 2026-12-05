import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { defineConfig } from '@playwright/test'

const port = 8792
const second = 8791
process.env.SOAK_E2E_HOME ??= join(tmpdir(), `soak-setup-${process.pid}`)
process.env.SOAK_E2E_SKIP_HOME ??= join(tmpdir(), `soak-setup-skip-${process.pid}`)
process.env.SOAK_E2E_SKIP_URL = `http://127.0.0.1:${second}`

const server = (at: number, home: string) => ({
  command: `uv run --quiet --directory .. soak serve --no-open --port ${at}`,
  url: `http://127.0.0.1:${at}/api/health`,
  reuseExistingServer: false,
  timeout: 60_000,
  env: { SOAK_HOME: home, SOAK_ARM: 'sim', SOAK_AGENT: 'none', PYTHONUNBUFFERED: '1' },
})

export default defineConfig({
  testDir: 'e2e-setup',
  fullyParallel: false,
  workers: 1,
  timeout: 120_000,
  reporter: [['list']],
  use: { baseURL: `http://127.0.0.1:${port}`, viewport: { width: 1440, height: 900 }, channel: 'chrome' },
  webServer: [server(port, process.env.SOAK_E2E_HOME), server(second, process.env.SOAK_E2E_SKIP_HOME)],
})
