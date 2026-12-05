import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { expect, type Page, test } from '@playwright/test'

const TASK = 'Lift a 200 g weight 6 times a minute for an hour. It must not overheat.'
const SETUP_TITLE = 'Set up your arm. Only the first time.'
const HEAT_TITLE = 'First, heat calibration on the sim arm'
const SETUP_STAGES = ['pick', 'found', 'pose', 'mirror']
const SHOTS = process.env.QURIE_SHOTS
const errors: string[] = []

type State = { stage: string; path: string[]; pose_deg: number | null }
type Shown = { text: string; inHeatCard: boolean }

function token(home: string): string {
  return JSON.parse(readFileSync(join(home, 'server.json'), 'utf8')).token
}

async function open(page: Page, base: string, home: string) {
  page.on('pageerror', (error) => errors.push(error.message))
  page.on('console', (message) => {
    if (message.type() === 'error') errors.push(message.text())
  })
  await page.goto(`${base}/#t=${token(home)}`)
}

async function send(page: Page, text: string) {
  const box = page.getByRole('textbox', { name: 'What should your robot do?' })
  await box.fill(text)
  await box.press('Enter')
}

async function state(page: Page, home: string): Promise<State> {
  const response = await page.request.get('/api/state', { headers: { Authorization: `Bearer ${token(home)}` } })
  return response.json()
}

async function shot(page: Page, name: string) {
  if (SHOTS) await page.screenshot({ path: join(SHOTS, `${name}.png`) })
}

async function shownTemperatures(page: Page): Promise<Shown[]> {
  return page.evaluate(() => {
    const shown: { text: string; inHeatCard: boolean }[] = []
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT)
    for (let node = walker.nextNode(); node; node = walker.nextNode()) {
      const parent = node.parentElement
      if (!parent || !node.textContent?.includes('°C')) continue
      if (!parent.checkVisibility({ opacityProperty: true, visibilityProperty: true })) continue
      shown.push({ text: parent.textContent ?? '', inHeatCard: parent.closest('.plancard') !== null })
    }
    return shown
  })
}

test.describe.configure({ mode: 'serial' })

test('the first task sets the arm up once, shows no temperature until heat calibration, and the next task goes straight to the plan', async ({ page, baseURL }) => {
  const home = process.env.QURIE_E2E_HOME as string
  await open(page, baseURL as string, home)
  await send(page, TASK)
  const setup = page.locator('.g-setup')
  await expect(setup.getByRole('heading', { name: SETUP_TITLE })).toBeVisible()
  await expect(page.locator('.g-plan .step')).toHaveCount(0)
  await page.getByRole('button', { name: 'Use SO-101' }).click()
  await expect(setup.getByText('All 6 motors answered')).toBeVisible()
  await expect(setup.getByText(/^Power is fine, \d+\.\d V$/)).toBeVisible()
  await expect(page.locator('.view.connect .chip .cf')).toHaveText(/^6 of 6 motors · \d+\.\d V$/)
  await expect(page.getByRole('button', { name: 'Use SO-101' })).toHaveCount(0)
  await expect.poll(() => shownTemperatures(page)).toEqual([])
  await page.waitForTimeout(800)
  await shot(page, 'a-setup-found')

  await page.getByRole('button', { name: 'Bring it in' }).click()
  await expect(setup.getByRole('heading', { name: 'Bring in desk-arm' })).toBeVisible()
  await expect(page.getByRole('button', { name: 'Not now' })).toHaveCount(0)
  await expect(setup.getByRole('heading', { name: 'desk-arm is ready' })).toBeVisible({ timeout: 25_000 })
  await expect(setup.getByText('Saved as desk-arm')).toBeVisible()
  await expect.poll(() => shownTemperatures(page)).toEqual([])
  await page.waitForTimeout(800)
  await shot(page, 'b-setup-ready')

  await setup.getByRole('button', { name: 'Use desk-arm' }).click()
  const heat = page.locator('.plancard')
  await page.getByRole('button', { name: 'Yes, use this motion' }).click({ timeout: 60_000 })
  await expect(heat.getByRole('heading', { name: HEAT_TITLE })).toBeVisible({ timeout: 30_000 })
  await expect(heat).toContainText('Stop at 60 °C')
  await expect(page.getByRole('button', { name: 'Use desk-arm' })).toHaveCount(0)
  await expect(page.locator('.tcall')).toHaveCount(0)
  await expect.poll(async () => (await shownTemperatures(page)).length).toBeGreaterThan(0)
  expect((await shownTemperatures(page)).filter((line) => !line.inHeatCard)).toEqual([])
  await page.waitForTimeout(800)
  await shot(page, 'c-heat-calibration')

  await page.getByRole('button', { name: 'Start a new task' }).click()
  await send(page, TASK)
  await page.getByRole('button', { name: 'Yes, use this motion' }).click({ timeout: 60_000 })
  await expect(page.locator('.plancard').getByRole('heading', { name: HEAT_TITLE })).toBeVisible({ timeout: 30_000 })
  await expect(page.getByRole('heading', { name: SETUP_TITLE })).toBeHidden()
  await expect(setup).toBeHidden()
  await expect(page.locator('.g-pose')).toBeHidden()
  await expect(page.getByRole('button', { name: 'Bring it in' })).toHaveCount(0)
  await expect(page.locator('.g-plan .step.is-ok')).toHaveCount(7)
  const second = await state(page, home)
  expect(second.stage).toBe('plan')
  expect(second.path.filter((stage) => SETUP_STAGES.includes(stage))).toEqual([])
  expect(second.pose_deg).toBeNull()
  expect((await shownTemperatures(page)).filter((line) => !line.inHeatCard)).toEqual([])
  await page.waitForTimeout(800)
  await shot(page, 'd-second-task')
})

test('not now ends the setup and the task goes on to heat calibration', async ({ page }) => {
  const home = process.env.QURIE_E2E_SKIP_HOME as string
  await open(page, process.env.QURIE_E2E_SKIP_URL as string, home)
  await send(page, TASK)
  await page.getByRole('button', { name: 'Use SO-101' }).click()
  await page.getByRole('button', { name: 'Not now' }).click()
  await page.getByRole('button', { name: 'Yes, use this motion' }).click({ timeout: 60_000 })
  await expect(page.locator('.plancard').getByRole('heading', { name: HEAT_TITLE })).toBeVisible({ timeout: 30_000 })
  await expect(page.locator('.g-found')).toContainText('Not now. Saved as desk-arm, so the next task skips this setup.')
  await expect(page.getByRole('button', { name: 'Bring it in' })).toHaveCount(0)
  await expect(page.getByRole('heading', { name: 'Bring in desk-arm' })).toBeHidden()
  expect((await shownTemperatures(page)).filter((line) => !line.inHeatCard)).toEqual([])
  await page.waitForTimeout(800)
  await shot(page, 'e-not-now')
})

test('nothing went to the console as an error', () => {
  expect(errors).toEqual([])
})
