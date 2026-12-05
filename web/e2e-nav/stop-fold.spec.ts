import { mkdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { expect, type Page, test } from '@playwright/test'

const TASK = 'Lift a 200 g weight 6 times a minute for an hour. It must not overheat.'
const SHOTS = process.env.QURIE_NAV_SHOTS ?? 'shots-nav'
const errors: string[] = []

type State = { stage: string; test: { clock_s: number } | null; fold: { state: string; done_share: number } | null }

function token(): string {
  return JSON.parse(readFileSync(join(process.env.QURIE_E2E_HOME as string, 'server.json'), 'utf8')).token
}

async function open(page: Page) {
  page.on('pageerror', (error) => errors.push(error.message))
  page.on('console', (message) => {
    if (message.type() === 'error') errors.push(message.text())
  })
  await page.goto(`/#t=${token()}`)
}

async function state(page: Page): Promise<State> {
  const response = await page.request.get('/api/state', { headers: { Authorization: `Bearer ${token()}` } })
  return response.json()
}

test.describe.serial('Folding the arm back after heat calibration stops', () => {
  test('a stopped heat calibration folds back the way it came and turns the motors off at rest', async ({ page }) => {
    await open(page)
    const text = page.getByRole('textbox', { name: 'What should your robot do?' })
    await text.fill(TASK)
    await text.press('Enter')
    await page.getByRole('button', { name: 'Yes, use this motion' }).click({ timeout: 60_000 })
    await page.getByRole('button', { name: 'Start heat calibration' }).click({ timeout: 60_000 })
    await expect(page.getByRole('heading', { name: 'Heat calibration on the sim arm', exact: true })).toBeVisible()
    await expect.poll(async () => (await state(page)).test?.clock_s ?? 0, { timeout: 30_000 }).toBeGreaterThan(30)

    await page.locator('.top').getByRole('button', { name: /^Stop/ }).click()
    await expect.poll(async () => (await state(page)).stage).toBe('tstopped')
    const card = page.locator('.g-tstopped .card')
    await expect(card.getByRole('heading', { name: /^Heat calibration stopped at \d\d:\d\d$/ })).toBeVisible()
    await expect(card.getByText('The arm is holding still where it was. Nothing moves until you say so.')).toBeVisible()
    const fold = card.getByRole('button', { name: 'Fold it back' })
    const resume = card.getByRole('button', { name: 'Resume' })
    await expect(fold).toHaveClass('go')
    await expect(resume).toHaveClass('quiet')
    mkdirSync(SHOTS, { recursive: true })
    await card.screenshot({ path: join(SHOTS, 'i-heat-stopped-fold-it-back.png') })

    await fold.click()
    await expect(card.getByText('Folded where it rested. The motors are off.')).toBeVisible({ timeout: 30_000 })
    await expect(card.getByRole('button')).toHaveCount(0)
    const folded = await state(page)
    expect(folded.stage).toBe('tstopped')
    expect(folded.fold?.state).toBe('done')
    expect(folded.fold?.done_share).toBe(1)
    await expect(page.locator('.top').getByRole('button', { name: 'Start a new task' })).toBeEnabled()
    await card.screenshot({ path: join(SHOTS, 'j-heat-stopped-folded.png') })
  })

  test('nothing went to the console as an error', () => {
    expect(errors).toEqual([])
  })
})
