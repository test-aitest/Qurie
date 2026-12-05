import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { expect, type Page, test } from '@playwright/test'

const OUT = process.env.QURIE_RECORD_DIR as string
const FIRST = 'Swing the 200 g weight up to head height 6 times a minute for an hour.'
const SECOND = 'Raise the 200 g bag to head height 8 times a minute for an hour.'

function token(): string {
  return JSON.parse(readFileSync(join(process.env.QURIE_E2E_HOME as string, 'server.json'), 'utf8')).token
}

async function home(page: Page) {
  await page.goto(`/#t=${token()}`)
  await page.getByRole('link', { name: 'Home' }).first().click()
  return page.getByRole('textbox', { name: 'What should your robot do?' })
}

for (const width of [1440, 390]) {
  test(`focus lists the examples, picking fills the box, Enter sends, at ${width} px`, async ({ page }) => {
    await page.setViewportSize({ width, height: width > 500 ? 900 : 844 })
    const box = await home(page)
    await expect(box).toHaveValue(FIRST)
    const list = page.getByRole('listbox', { name: 'Example requests' })
    await expect(list).toHaveCount(0)
    await box.click()
    await expect(list).toBeVisible()
    await expect(list.getByRole('option')).toHaveCount(3)
    await expect(box).toHaveAttribute('aria-controls', (await list.getAttribute('id')) as string)
    await page.waitForTimeout(400)
    await page.screenshot({ path: join(OUT, `examples-open-${width}.png`) })
    await page.keyboard.press('Escape')
    await expect(list).toHaveCount(0)
    await page.keyboard.press('ArrowDown')
    await expect(list).toBeVisible()
    await page.keyboard.press('ArrowDown')
    await expect(list.getByRole('option').nth(1)).toHaveAttribute('aria-selected', 'true')
    await expect(box).toHaveAttribute('aria-activedescendant', (await list.getByRole('option').nth(1).getAttribute('id')) as string)
    await page.keyboard.press('Enter')
    await expect(box).toHaveValue(SECOND)
    await expect(list).toHaveCount(0)
    await expect(page.getByRole('heading', { name: /What should your\s*robot do\?/ })).toBeVisible()
    await box.fill('shoulder')
    await expect(list.getByRole('option')).toHaveCount(1)
    await box.fill('push the box')
    await expect(list).toHaveCount(0)
    await box.fill('')
    await expect(box).toHaveAttribute('placeholder', /Lift a 200 g weight/)
    await expect(list.getByRole('option')).toHaveCount(3)
    await list.getByRole('option').first().click()
    await expect(box).toHaveValue(FIRST)
    await expect(box).toBeFocused()
    await page.screenshot({ path: join(OUT, `examples-picked-${width}.png`) })
    await page.keyboard.press('Enter')
    await expect(page.locator('.chat')).toContainText(FIRST, { timeout: 30_000 })
    await expect(page.getByRole('button', { name: /^Use A/ })).toBeVisible({ timeout: 90_000 })
    await expect(page.getByRole('button', { name: /^Use B/ })).toBeVisible()
    await page.waitForTimeout(1200)
    await page.screenshot({ path: join(OUT, `examples-proposal-${width}.png`) })
  })
}
