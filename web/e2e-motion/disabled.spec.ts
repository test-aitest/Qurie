import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { expect, test } from '@playwright/test'

const OUT = process.env.QURIE_RECORD_DIR as string

function token(): string {
  return JSON.parse(readFileSync(join(process.env.QURIE_E2E_HOME as string, 'server.json'), 'utf8')).token
}

test('only the SO-101 tile is active', async ({ page }) => {
  await page.goto(`/#t=${token()}`)
  await expect(page.getByRole('heading', { name: /What should your\s*robot do\?/ })).toBeVisible()
  const tiles = page.locator('.hx-mini')
  await expect(tiles).toHaveCount(4)
  await expect(page.locator('.hx-mini.hx-on')).toHaveCount(1)
  await expect(page.locator('.hx-mini[aria-disabled="true"]')).toHaveCount(3)
  await expect(page.locator('.hx-mini.hx-off .hx-tag')).toHaveText(['Coming soon', 'Coming soon', 'Coming soon'])
  await expect(page.locator('.hx-mini').getByRole('button')).toHaveCount(0)
  await page.waitForTimeout(1500)
  await page.screenshot({ path: join(OUT, 'picker-disabled-1440.png') })
  await page.locator('#robots').screenshot({ path: join(OUT, 'picker-disabled-tiles.png') })
  await page.setViewportSize({ width: 390, height: 844 })
  await page.waitForTimeout(800)
  await page.screenshot({ path: join(OUT, 'picker-disabled-390.png') })
  await page.locator('#robots').scrollIntoViewIfNeeded()
  await page.waitForTimeout(500)
  await page.screenshot({ path: join(OUT, 'picker-disabled-390-tiles.png') })
  await page.setViewportSize({ width: 1440, height: 900 })
  const box = page.getByRole('textbox', { name: 'What should your robot do?' })
  await box.fill('Make the Unitree Go2 lift a 200 g weight 6 times a minute for an hour.')
  await box.press('Enter')
  await page.getByRole('button', { name: 'Use SO-101' }).click()
  await page.getByRole('button', { name: 'Not now' }).click()
  await expect(page.locator('.err-msg')).toContainText('Only the SO-101 arm works today.', { timeout: 60_000 })
  await page.waitForTimeout(1000)
  await page.screenshot({ path: join(OUT, 'picker-disabled-other-robot-reply.png') })
})
