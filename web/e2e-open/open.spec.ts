import { expect, type Page, test } from '@playwright/test'

const TASK = 'Lift a 200 g weight 6 times a minute for an hour. It must not overheat.'

async function home(page: Page) {
  const errors: string[] = []
  page.on('pageerror', (error) => errors.push(error.message))
  await page.goto('/')
  await expect(page.getByRole('heading', { name: /What should your\s*robot do\?/ })).toBeVisible()
  return errors
}

test('anyone with the address uses Qurie straight away, with no sign-in', async ({ page }) => {
  const errors = await home(page)
  await expect(page.getByText(/sign in|log in|password/i)).toHaveCount(0)
  expect(page.url()).not.toContain('#t=')
  const state = await page.request.get('/api/state')
  expect(state.status()).toBe(200)
  expect(errors).toEqual([])
})

test('two browsers each keep their own work', async ({ browser }) => {
  const first = await browser.newContext()
  const second = await browser.newContext()
  const a = await first.newPage()
  const b = await second.newPage()
  await home(a)
  await home(b)
  const box = a.getByRole('textbox', { name: 'What should your robot do?' })
  await box.fill(TASK)
  await box.press('Enter')
  await expect.poll(async () => (await (await a.request.get('/api/state')).json()).request).toBe(TASK)
  expect((await (await b.request.get('/api/state')).json()).request).toBe('')
  await expect(b.getByRole('heading', { name: /What should your\s*robot do\?/ })).toBeVisible()
  await first.close()
  await second.close()
})

test('when a usage limit is reached the chat says which limit and that learning did not start', async ({ page }) => {
  const errors = await home(page)
  await expect(page.getByText('left of $1.00')).toBeVisible()
  const box = page.getByRole('textbox', { name: 'What should your robot do?' })
  await box.fill('Lift a 200 g weight 6 times a minute for 10 minutes.')
  await box.press('Enter')
  await page.getByRole('button', { name: 'Use SO-101' }).click()
  await page.getByRole('button', { name: 'Not now' }).click()
  await page.getByRole('button', { name: 'Yes, use this motion' }).click({ timeout: 60_000 })
  await page.getByRole('button', { name: 'Start heat calibration' }).click()
  await expect(page.getByText('Heat calibration passed')).toBeVisible({ timeout: 360_000 })
  const notice = page.locator('.g-limit')
  await expect(notice).toHaveText(/^Learning did not start\. This task needs about \$\d+\.\d\d of cloud time and \$1\.00 is left\.$/, { timeout: 30_000 })
  await expect(notice).toBeVisible()
  await expect(page.getByText(/Learning .* next/)).toHaveCount(0)
  await expect(page.locator('.err-msg')).toHaveCount(0)
  expect((await (await page.request.get('/api/state')).json()).stage).toBe('cert')
  await page.waitForTimeout(1000)
  await page.screenshot({ path: 'test-results/limit-notice.png', fullPage: false })
  expect(errors).toEqual([])
})
