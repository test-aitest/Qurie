import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { expect, type Page, test } from '@playwright/test'

const TASK = 'Lift a 200 g weight 6 times a minute for an hour. It must not overheat.'
const errors: string[] = []

function token(): string {
  const home = process.env.QURIE_E2E_HOME as string
  return JSON.parse(readFileSync(join(home, 'server.json'), 'utf8')).token
}

async function open(page: Page) {
  page.on('pageerror', (error) => errors.push(error.message))
  page.on('console', (message) => {
    if (message.type() === 'error') errors.push(message.text())
  })
  await page.goto(`/#t=${token()}`)
}

async function fits(page: Page) {
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)
  expect(overflow).toBeLessThanOrEqual(0)
}

async function send(page: Page, text: string) {
  const box = page.getByRole('textbox', { name: 'What should your robot do?' })
  await box.fill(text)
  await box.press('Enter')
}

test.describe.serial('Qurie screens', () => {
  test('home shows the robots, the connections and this Mac at every width', async ({ page }) => {
    await open(page)
    await expect(page.getByRole('heading', { name: /What should your\s*robot do\?/ })).toBeVisible()
    for (const name of ['Robots', 'Connections', 'This Mac']) await expect(page.getByRole('heading', { name, exact: true })).toBeVisible()
    await expect(page.getByText('MuJoCo Menagerie', { exact: true })).toBeVisible()
    await expect(page.getByText(/^\d+ cores$/)).toBeVisible()
    await page.getByRole('button', { name: 'Check again' }).click()
    await expect(page.getByText(/Checked at/)).toBeVisible()
    for (const width of [1440, 1024, 390]) {
      await page.setViewportSize({ width, height: 900 })
      await fits(page)
    }
    await page.setViewportSize({ width: 1440, height: 900 })
    const card = page.locator('.rob')
    const clipped = await card.evaluate((element) => element.scrollWidth - element.clientWidth)
    expect(clipped).toBeLessThanOrEqual(0)
  })

  test('an empty task shows a hint instead of doing nothing', async ({ page }) => {
    await open(page)
    await page.getByRole('textbox', { name: 'What should your robot do?' }).fill('')
    await page.getByRole('button', { name: 'Start', exact: true }).click()
    await expect(page.getByRole('status').filter({ hasText: 'Type what the robot should do' })).toBeVisible()
  })

  test('a task with no robot yet asks for the robot, then plans the heat test', async ({ page }) => {
    await open(page)
    await send(page, TASK)
    await page.getByRole('button', { name: 'Use SO-101' }).click()
    await page.getByRole('button', { name: 'Not now' }).click()
    await page.getByRole('button', { name: 'Yes, use this motion' }).click({ timeout: 60_000 })
    await expect(page.getByRole('button', { name: 'Start heat calibration' })).toBeVisible({ timeout: 30_000 })
    await expect(page.locator('.g-plan .step.is-ok')).toHaveCount(7)
    await expect(page.getByRole('heading', { name: 'Bring in desk-arm' })).toBeHidden()
    await expect(page.getByText('Desk and a 200 g weight')).toBeVisible()
    await expect(page.getByText(/Worked for \d+ s/)).toBeVisible()
    await fits(page)
  })

  test('the heat test runs, passes and learning starts', async ({ page }) => {
    test.setTimeout(420_000)
    await open(page)
    await page.getByRole('button', { name: 'Start heat calibration' }).click()
    await expect(page.getByRole('heading', { name: 'Heat calibration on the sim arm', exact: true })).toBeVisible()
    await expect(page.locator('.tcall')).toContainText('°C', { timeout: 30_000 })
    await expect(page.getByRole('heading', { name: 'Hottest motor, heat calibration' })).toBeVisible()
    await expect(page.getByText('Heat calibration passed')).toBeVisible({ timeout: 360_000 })
    await expect(page.getByText(/I fit it on the first \d+ min of warming and \d+ min of cooling/)).toBeVisible()
    await expect(page.getByRole('heading', { name: 'Learning in the sim' })).toBeVisible({ timeout: 60_000 })
    await expect(page.getByRole('img', { name: /64 arms/ })).toBeVisible()
    await expect(page.getByRole('button', { name: 'Start a new task' })).toBeDisabled()
  })

  test('learning can be stopped and shows it is waiting', async ({ page }) => {
    await open(page)
    await page.getByRole('button', { name: 'Stop learning' }).click()
    await expect(page.getByText('Paused, waiting for you')).toBeVisible({ timeout: 45_000 })
    await expect(page.getByRole('button', { name: 'Resume learning' })).toBeVisible()
    await expect(page.getByRole('button', { name: 'Start a new task' })).toBeEnabled()
  })

  test('the logo starts a new task once the work is stopped', async ({ page }) => {
    await open(page)
    await page.getByRole('button', { name: 'Start a new task' }).click()
    await expect(page.getByRole('heading', { name: /What should your\s*robot do\?/ })).toBeVisible()
  })

  test('a sentence too vague to pick a motion asks for a video and offers a new task', async ({ page }) => {
    await open(page)
    await send(page, 'Make it nice.')
    await expect(page.getByText('Can you send a short video of the motion you want? A person or another robot doing it is fine.', { exact: false })).toBeVisible({ timeout: 30_000 })
    await expect(page.locator('button.addv')).toBeVisible()
    await expect(page.locator('.err-msg')).toHaveCount(0)
    await page.getByRole('button', { name: 'Start a new task' }).click()
    await expect(page.getByRole('heading', { name: /What should your\s*robot do\?/ })).toBeVisible()
  })

  test('nothing went to the console as an error', () => {
    expect(errors).toEqual([])
  })
})
