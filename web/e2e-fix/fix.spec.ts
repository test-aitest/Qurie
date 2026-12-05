import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { expect, type Page, test } from '@playwright/test'

const TASK = 'Lift a 300 g weight 6 times a minute for an hour.'
const SHOTS = process.env.QURIE_SHOTS ?? ''
const errors: string[] = []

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

async function fitsAt(page: Page, widths: number[]) {
  for (const width of widths) {
    await page.setViewportSize({ width, height: 900 })
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)
    expect(overflow, `width ${width}`).toBeLessThanOrEqual(0)
  }
  await page.setViewportSize({ width: 1440, height: 900 })
}

async function shot(page: Page, name: string) {
  if (SHOTS) await page.screenshot({ path: join(SHOTS, `${name}.png`) })
}

test.describe.serial('A stalled task gets a cited, lighter fix', () => {
  test('learning stalls and Gemini suggests a lighter task with its sources', async ({ page }) => {
    await open(page)
    const box = page.getByRole('textbox', { name: 'What should your robot do?' })
    await box.fill(TASK)
    await box.press('Enter')
    await page.getByRole('button', { name: 'Use SO-101' }).click()
    await page.getByRole('button', { name: 'Not now' }).click()
    await page.getByRole('button', { name: 'Yes, use this motion' }).click({ timeout: 60_000 })
    await page.getByRole('button', { name: 'Start heat calibration' }).click()
    await expect(page.getByText('Heat calibration passed')).toBeVisible({ timeout: 360_000 })
    await expect(page.locator('.lq-st')).toHaveText(/^Done after \d+ rounds? · best \d+ cycles an hour$/, { timeout: 360_000 })
    await expect(page.locator('.g-learn .fx')).toHaveCount(0)
    const fix = page.locator('.g-ready .fx')
    await expect(fix).toBeVisible({ timeout: 120_000 })
    await expect(fix.locator('.fxby')).toHaveText('Suggested by Gemini, from 4 small tests and the 1,000-world check')
    await expect(fix.getByText('Most tries reach 60 °C at the shoulder near 40 minutes.')).toBeVisible()
    await expect(fix.locator('sup').first()).toHaveText('1 2')
    await expect(fix.locator('.fxch')).toContainText('5 lifts a minute instead of 6')
    await expect(fix.locator('.fxch')).toContainText('300 in the hour instead of 360')
    const sources = page.getByRole('list', { name: 'Sources' }).locator('li')
    await expect(sources).toHaveCount(2)
    await expect(sources.nth(0)).toHaveText('11,000-world check, 81 stopped by heat')
    await expect(sources.nth(1)).toHaveText(/^2(Shoulder pan|Shoulder lift|Elbow flex|Wrist flex|Wrist roll|Gripper) heat calibration, [\d.]+ K\/W$/)
    await expect(page.getByRole('button', { name: 'Try that' })).toBeVisible()
    await expect(page.locator('body')).not.toContainText(/(jobs|fixes|findings|joints)\//)
    await fix.scrollIntoViewIfNeeded()
    await shot(page, 'fix-stalled')
    await fitsAt(page, [1440, 1024, 820])
  })

  test('Try that learns the lighter task, a failed check names why and offers the next fix', async ({ page }) => {
    await open(page)
    await page.getByRole('button', { name: 'Try that' }).click()
    await expect(page.getByRole('heading', { name: 'Not ready for the sim arm' })).toBeVisible({ timeout: 120_000 })
    await expect(page.locator('.g-ready .checks')).toContainText('Held the hour in 912 of 1,000 sim worlds')
    await expect(page.locator('.g-ready .checks')).toContainText(/81 stopped at \d+ °C · 7 missed lifts/)
    await expect(page.getByText(/^It needs 990 of 1,000 to hold the hour/)).toBeVisible()
    await expect(page.getByRole('button', { name: 'Run on the arm' }).and(page.locator('.g-ready button'))).toHaveCount(0)
    const fix = page.locator('.g-ready .fx')
    await expect(fix).toBeVisible({ timeout: 60_000 })
    await expect(fix.locator('.fxby')).toHaveText('Suggested by Gemini, from 4 small tests and the 1,000-world check')
    await expect(fix.locator('.fxch')).toContainText('4 lifts a minute instead of 5')
    await expect(fix.locator('.fxch')).toContainText('240 in the hour instead of 300')
    await expect(page.getByRole('list', { name: 'Sources' }).locator('li').first()).toHaveText('11,000-world check, 81 stopped by heat')
    await expect(page.getByRole('heading', { name: /^Shoulder, the next/ })).toHaveCount(0)
    await expect(page.locator('body')).not.toContainText(/(jobs|fixes|findings|joints)\//)
    await fix.scrollIntoViewIfNeeded()
    await shot(page, 'fix-failed')
    await fitsAt(page, [1440, 1024, 820])
    await page.locator('.g-ready').getByRole('button', { name: 'Not now' }).click()
    await expect(page.locator('.g-ready .fx')).toHaveCount(0)
    await expect(page.getByText(/^It needs 990 of 1,000 to hold the hour/)).toBeVisible()
  })

  test('nothing went to the console as an error', () => {
    expect(errors).toEqual([])
  })
})
