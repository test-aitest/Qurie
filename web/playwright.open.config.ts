import { mkdirSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { defineConfig } from '@playwright/test'

const port = 8797
const budget = 8793
process.env.QURIE_E2E_HOME ??= join(tmpdir(), `qurie-e2e-open-${process.pid}`)
process.env.QURIE_E2E_BUDGET_HOME ??= join(tmpdir(), `qurie-e2e-open-budget-${process.pid}`)
mkdirSync(process.env.QURIE_E2E_HOME, { recursive: true })
writeFileSync(join(process.env.QURIE_E2E_HOME, 'usage.json'), JSON.stringify({ people: { earlier: { seconds: 120, usd: 0.07 } }, months: {}, tasks: [] }))

const server = (at: number, env: Record<string, string>) => ({
  command: `uv run --quiet --directory .. qurie serve --no-open --port ${at}`,
  url: `http://127.0.0.1:${at}/api/health`,
  reuseExistingServer: false,
  timeout: 60_000,
  env: { QURIE_ARM: 'sim', QURIE_AGENT: 'none', QURIE_LOGIN: 'open', PYTHONUNBUFFERED: '1', ...env },
})

export default defineConfig({
  testDir: 'e2e-open',
  fullyParallel: false,
  workers: 1,
  timeout: 480_000,
  reporter: [['list']],
  use: { baseURL: `http://127.0.0.1:${port}`, viewport: { width: 1440, height: 900 }, channel: 'chrome' },
  projects: [
    { name: 'home', testMatch: 'home-cloud.spec.ts' },
    { name: 'budget', testMatch: 'open.spec.ts', use: { baseURL: `http://127.0.0.1:${budget}` } },
  ],
  webServer: [server(port, { QURIE_HOME: process.env.QURIE_E2E_HOME }), server(budget, { QURIE_HOME: process.env.QURIE_E2E_BUDGET_HOME, QURIE_COMPUTE: 'gpu', QURIE_BUDGET_USD: '1' })],
})
