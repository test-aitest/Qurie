import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { expect, type Page, test } from '@playwright/test'

const TASK = 'Lift a 200 g weight 6 times a minute for an hour. It must not overheat.'
const SHOTS = process.env.QURIE_SHOTS
const errors: string[] = []

function token(): string {
  return JSON.parse(readFileSync(join(process.env.QURIE_E2E_HOME as string, 'server.json'), 'utf8')).token
}

async function shot(page: Page, name: string) {
  if (SHOTS) await page.screenshot({ path: join(SHOTS, `${name}.png`) })
}

test.describe.configure({ mode: 'serial' })

test('bringing in a new arm shows which joints match, then moves on by itself', async ({ page }) => {
  page.on('pageerror', (error) => errors.push(error.message))
  page.on('console', (message) => {
    if (message.type() === 'error') errors.push(message.text())
  })
  await page.goto(`/#t=${token()}`)
  const box = page.getByRole('textbox', { name: 'What should your robot do?' })
  await box.fill(TASK)
  await box.press('Enter')
  await page.getByRole('button', { name: 'Use SO-101' }).click()
  await shot(page, 'b-found')
  await page.getByRole('button', { name: 'Bring it in' }).click()
  await expect(page.getByRole('heading', { name: 'Bring in desk-arm' })).toBeVisible()
  await expect(page.locator('.jchips .jc')).toHaveCount(6)
  await expect(page.locator('.g-pose-only .hint p')).toContainText(/of 6 joints match|All 6 joints match/)
  await shot(page, 'c-pose')
  await expect(page.locator('.jchips .jc.ok')).toHaveCount(6, { timeout: 20_000 })
  await expect(page.locator('.g-pose-only .hint p')).toContainText('All 6 joints match.')
  await shot(page, 'c-pose-matched')
  await expect(page.getByRole('heading', { name: 'desk-arm is ready' })).toBeVisible({ timeout: 5_000 })
  await expect(page.locator('.jchips')).toHaveCount(0)
  await expect(page.getByText(/Matched the picture within \d\.\d°/)).toBeVisible()
  await page.waitForTimeout(1500)
  await shot(page, 'd-mirror')
  await page.getByRole('button', { name: 'Use desk-arm' }).click()
  await page.getByRole('button', { name: 'Yes, use this motion' }).click({ timeout: 60_000 })
  await expect(page.getByRole('button', { name: 'Start heat calibration' })).toBeVisible({ timeout: 30_000 })
})

test('skipping the pose says it was not checked', async ({ page }) => {
  const home = process.env.QURIE_E2E_SKIP_HOME as string
  const key = JSON.parse(readFileSync(join(home, 'server.json'), 'utf8')).token
  await page.goto(`${process.env.QURIE_E2E_SKIP_URL}/#t=${key}`)
  const box = page.getByRole('textbox', { name: 'What should your robot do?' })
  await box.fill(TASK)
  await box.press('Enter')
  await page.getByRole('button', { name: 'Use SO-101' }).click()
  await page.getByRole('button', { name: 'Bring it in' }).click()
  await page.getByRole('button', { name: 'Skip ahead' }).click()
  await expect(page.getByRole('heading', { name: 'desk-arm is ready' })).toBeVisible()
  await expect(page.getByText('Not checked: the picture pose, you skipped it')).toBeVisible()
  await expect(page.getByText(/Matched the picture within/)).toHaveCount(0)
  await expect(page.locator('.g-pose .ps2 .r')).toHaveText('Skipped')
  await page.waitForTimeout(800)
  await shot(page, 'd-mirror-skipped')
})

test('nothing went to the console as an error', () => {
  expect(errors).toEqual([])
})
