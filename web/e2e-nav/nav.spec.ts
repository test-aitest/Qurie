import { mkdirSync, readFileSync, utimesSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { expect, type Page, test } from '@playwright/test'

const TASK = 'Lift a 200 g weight 6 times a minute for an hour. It must not overheat.'
const HOME = /What should your\s*robot do\?/
const SHOTS = process.env.QURIE_NAV_SHOTS ?? 'shots-nav'
const errors: string[] = []

type State = { job: string; stage: string; test: { clock_s: number } | null }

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

async function shot(page: Page, name: string) {
  mkdirSync(SHOTS, { recursive: true })
  await page.screenshot({ path: join(SHOTS, `${name}.png`) })
}

async function inert(page: Page, selector: string): Promise<boolean> {
  return page.locator(selector).first().evaluate((element) => element.closest('[inert]') !== null)
}

async function box(page: Page, selector: string) {
  const found = await page.locator(selector).first().boundingBox()
  if (!found) throw new Error(`${selector} has no box`)
  return found
}

async function fits(page: Page) {
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)
  expect(overflow).toBeLessThanOrEqual(0)
}

async function tag(page: Page) {
  await page.evaluate(() => {
    const thread = document.querySelector('.chat .thread') as (Element & { navProbe?: number }) | null
    if (thread) thread.navProbe = 1
    for (const canvas of document.querySelectorAll('.pv canvas')) (canvas as Element & { navProbe?: number }).navProbe = 1
  })
}

async function tagged(page: Page): Promise<{ thread: boolean; canvases: number; tagged: number }> {
  return page.evaluate(() => {
    const thread = document.querySelector('.chat .thread') as (Element & { navProbe?: number }) | null
    const canvases = [...document.querySelectorAll('.pv canvas')] as (Element & { navProbe?: number })[]
    return { thread: thread?.navProbe === 1, canvases: canvases.length, tagged: canvases.filter((canvas) => canvas.navProbe === 1).length }
  })
}

function seed(name: string, daysAgo: number, files: Record<string, object>) {
  const folder = join(process.env.QURIE_E2E_HOME as string, 'jobs', name)
  mkdirSync(folder, { recursive: true })
  const spec = { cube_kg: 0.25, lift_m: 0.1, cycle_s: 6, minutes: 120, stop_at_c: 60 }
  writeFileSync(join(folder, 'spec.json'), JSON.stringify({ request: 'Lift a 250 g weight 10 times a minute for 2 hours.', spec, cuts_at_c: 70 }))
  for (const [file, body] of Object.entries(files)) writeFileSync(join(folder, file), JSON.stringify(body))
  const at = new Date(Date.now() - daysAgo * 86_400_000)
  for (const file of ['spec.json', ...Object.keys(files)]) utimesSync(join(folder, file), at, at)
  utimesSync(folder, at, at)
}

test.describe.serial('Moving around Qurie', () => {
  test('going Home from a running heat test and back keeps the same chat, sim and job', async ({ page }) => {
    await open(page)
    const text = page.getByRole('textbox', { name: 'What should your robot do?' })
    await text.fill(TASK)
    await text.press('Enter')
    await page.getByRole('button', { name: 'Use SO-101' }).click()
    await page.getByRole('button', { name: 'Not now' }).click()
    await page.getByRole('button', { name: 'Yes, use this motion' }).click({ timeout: 60_000 })
    await page.getByRole('button', { name: 'Start heat calibration' }).click({ timeout: 60_000 })
    await expect(page.getByRole('heading', { name: 'Heat calibration on the sim arm', exact: true })).toBeVisible()
    await expect(page.locator('.pv .view.test canvas').first()).toBeAttached({ timeout: 20_000 })
    await expect.poll(async () => (await state(page)).test?.clock_s ?? 0, { timeout: 30_000 }).toBeGreaterThan(0)
    const before = await state(page)
    expect(before.stage).toBe('test')
    const messages = await page.locator('.chat .msg').count()
    await tag(page)

    const top = page.locator('.top')
    const side = page.locator('.side')
    await expect.poll(() => inert(page, '.side')).toBe(true)
    await expect(top.getByRole('button', { name: 'Show the sidebar' })).toHaveAttribute('aria-expanded', 'false')
    await top.getByRole('button', { name: 'Show the sidebar' }).click()
    await expect(side.getByRole('button', { name: 'Hide the sidebar' })).toBeFocused()
    await expect.poll(() => inert(page, '.side')).toBe(false)
    await expect(side.getByRole('button', { name: 'New task', exact: true })).toBeVisible()
    await expect(side.getByRole('link', { name: 'Home', exact: true })).toBeVisible()
    await expect(side.getByRole('link', { name: 'Robots', exact: true })).toBeVisible()
    const current = side.getByRole('link', { name: /Lift 200 g for an hour/ })
    await expect(current).toBeVisible()
    await expect(current).toContainText('Heat calibration')
    await expect(current).toHaveAttribute('aria-current', 'page')
    await expect(side.getByRole('button', { name: 'New task', exact: true })).toBeDisabled()
    await page.waitForTimeout(600)
    const sideBox = await box(page, '.side')
    expect(sideBox.x).toBeGreaterThanOrEqual(-1)
    expect((await box(page, '.chat')).x).toBeGreaterThanOrEqual(sideBox.x + sideBox.width - 1)
    expect((await box(page, '.top')).x).toBeGreaterThanOrEqual(sideBox.x + sideBox.width - 1)
    expect((await box(page, '.pv')).x).toBeGreaterThan(sideBox.x + sideBox.width)
    await fits(page)
    await shot(page, 'a-task-sidebar-open')

    await side.getByRole('link', { name: 'Home', exact: true }).click()
    await expect(page.getByRole('heading', { name: HOME })).toBeVisible()
    await expect(page).toHaveURL(/#home$/)
    await expect.poll(() => inert(page, '.home')).toBe(false)
    await expect.poll(() => inert(page, '.chat')).toBe(true)
    await expect(page.getByRole('heading', { name: 'Heat calibration on the sim arm', exact: true })).toBeHidden()
    await expect(side.getByRole('link', { name: 'Home', exact: true })).toHaveAttribute('aria-current', 'page')
    await expect(current).not.toHaveAttribute('aria-current', 'page')
    await page.waitForTimeout(600)
    await shot(page, 'b-home-while-testing')
    const away = await state(page)
    expect(away.job).toBe(before.job)
    expect(away.stage).not.toBe('home')

    await page.keyboard.press('Escape')
    await page.waitForTimeout(500)
    expect((await state(page)).stage).not.toBe('tstopped')

    await text.fill('Lift a 100 g weight 3 times a minute for 10 minutes.')
    await text.press('Enter')
    await expect(page.locator('.home .hx-hint')).toContainText('Stop the current task before you start a new one')
    expect((await state(page)).job).toBe(before.job)

    await current.click()
    await expect(page.getByRole('heading', { name: 'Heat calibration on the sim arm', exact: true })).toBeVisible()
    await expect(page).toHaveURL(/#task$/)
    await expect.poll(() => inert(page, '.home')).toBe(true)
    await expect.poll(() => inert(page, '.chat')).toBe(false)
    await expect(page.getByRole('heading', { name: HOME })).toBeHidden()
    expect(await page.locator('.chat .msg').count()).toBeGreaterThanOrEqual(messages)
    const kept = await tagged(page)
    expect(kept.thread).toBe(true)
    expect(kept.canvases).toBeGreaterThan(0)
    expect(kept.tagged).toBe(kept.canvases)
    const back = await state(page)
    expect(back.job).toBe(before.job)
    expect(back.test?.clock_s ?? 0).toBeGreaterThan(before.test?.clock_s ?? 0)
    await expect(top.getByRole('button', { name: 'Start a new task' })).toBeHidden()

    await side.getByRole('button', { name: 'Hide the sidebar' }).click()
    await expect(top.getByRole('button', { name: 'Show the sidebar' })).toBeFocused()
    await expect.poll(() => inert(page, '.side')).toBe(true)
    await expect(top.getByRole('button', { name: 'Start a new task' })).toBeDisabled()
    await page.waitForTimeout(600)
    await shot(page, 'c-task-sidebar-closed')
    await top.getByRole('link', { name: 'Home', exact: true }).click()
    await expect(page.getByRole('heading', { name: HOME })).toBeVisible()
    await expect.poll(() => inert(page, '.side')).toBe(false)
    expect((await state(page)).job).toBe(before.job)
    await current.click()
    await expect(page.getByRole('heading', { name: 'Heat calibration on the sim arm', exact: true })).toBeVisible()
    await expect.poll(() => inert(page, '.side')).toBe(true)
    expect((await tagged(page)).thread).toBe(true)

    await page.keyboard.press('Escape')
    await expect.poll(async () => (await state(page)).stage).toBe('tstopped')
  })

  test('the sidebar opens beside the task at a laptop width too', async ({ page }) => {
    await page.setViewportSize({ width: 1024, height: 800 })
    await open(page)
    await page.locator('.top').getByRole('button', { name: 'Show the sidebar' }).click()
    await page.waitForTimeout(600)
    const sideBox = await box(page, '.side')
    expect((await box(page, '.chat')).x).toBeGreaterThanOrEqual(sideBox.x + sideBox.width - 1)
    expect((await box(page, '.pv')).x).toBeGreaterThan(sideBox.x + sideBox.width)
    await fits(page)
    await shot(page, 'd-task-sidebar-1024')
  })

  test('a new task is offered once the work is stopped and the old one moves to Recent', async ({ page }) => {
    await open(page)
    const before = await state(page)
    const top = page.locator('.top')
    await expect(top.getByRole('button', { name: 'Start a new task' })).toBeEnabled()
    await top.getByRole('button', { name: 'Start a new task' }).click()
    await expect.poll(() => inert(page, '.home')).toBe(false)
    await expect.poll(async () => (await state(page)).stage).toBe('home')
    expect((await state(page)).job).not.toBe(before.job)
    const side = page.locator('.side')
    await expect(side.getByText('Lift 200 g for an hour')).toBeVisible()
    await expect(side.getByText('Planned · today')).toBeVisible()
    await expect(side.getByRole('link', { name: /Lift 200 g for an hour/ })).toHaveCount(0)
    await shot(page, 'e-home-recent')
  })

  test('earlier jobs say how far they got', async ({ page }) => {
    seed('seedrun1', 1, {
      'heat.json': { cert: { passed: true }, log: {} },
      'gate.json': { passed: true },
      'run.json': { arm: 'sim', result: { trip: null } },
    })
    seed('seedsim1', 2, { 'heat.json': { cert: { passed: true }, log: {} }, 'gate.json': { passed: false } })
    await open(page)
    const side = page.locator('.side')
    await expect(side.getByText('Finished on the sim arm · yesterday')).toBeVisible()
    await expect(side.getByText(/^Failed in the sim · \w{3} \d{1,2}$/)).toBeVisible()
    await expect(side.getByText('Lift 250 g for 2 hours')).toHaveCount(2)
    await shot(page, 'f-home-earlier-jobs')
  })

  test('Robots in the sidebar shows the robots on Home', async ({ page }) => {
    await page.setViewportSize({ width: 1440, height: 760 })
    await open(page)
    const side = page.locator('.side')
    await side.getByRole('link', { name: 'Robots', exact: true }).click()
    await expect(page).toHaveURL(/#robots$/)
    await expect(side.getByRole('link', { name: 'Robots', exact: true })).toHaveAttribute('aria-current', 'page')
    await expect(page.getByRole('heading', { name: 'Robots', exact: true })).toBeInViewport()
    await shot(page, 'g-robots')
  })

  test('the sidebar can be resized, and a double click puts it back', async ({ page }) => {
    await open(page)
    const handle = page.getByRole('separator', { name: 'Resize the sidebar' })
    await expect(handle).toBeVisible()
    const start = (await box(page, '.side')).width
    const grip = await handle.boundingBox()
    if (!grip) throw new Error('no grip')
    await page.mouse.move(grip.x + grip.width / 2, grip.y + grip.height / 2)
    await page.mouse.down()
    await page.mouse.move(grip.x + grip.width / 2 + 60, grip.y + grip.height / 2, { steps: 6 })
    await page.mouse.up()
    await expect.poll(async () => Math.round((await box(page, '.side')).width)).toBe(Math.round(start + 60))
    expect((await box(page, '.home')).x).toBeGreaterThanOrEqual(start + 59)
    await handle.dblclick()
    await expect.poll(async () => Math.round((await box(page, '.side')).width)).toBe(Math.round(start))
    await handle.focus()
    await page.keyboard.press('ArrowRight')
    await expect.poll(async () => Math.round((await box(page, '.side')).width)).toBe(Math.round(start + 16))
    await handle.dblclick()
  })

  test('on a phone width the sidebar slides over the page and Escape closes it', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 })
    await open(page)
    await expect(page.getByRole('heading', { name: HOME })).toBeVisible()
    await expect.poll(() => inert(page, '.side')).toBe(true)
    await fits(page)
    await expect(page.locator('.side')).toBeHidden()
    await shot(page, 'h0-phone-home')
    await page.locator('.home').getByRole('button', { name: 'Show the sidebar' }).click()
    await expect.poll(() => inert(page, '.side')).toBe(false)
    await expect(page.locator('.scrim')).toBeVisible()
    await page.waitForTimeout(600)
    const sideBox = await box(page, '.side')
    expect(sideBox.x).toBeGreaterThanOrEqual(-1)
    await fits(page)
    await shot(page, 'h-phone-sidebar')
    await page.keyboard.press('Escape')
    await expect.poll(() => inert(page, '.side')).toBe(true)
    await expect(page.locator('.scrim')).toHaveCount(0)
    await expect(page.locator('.home').getByRole('button', { name: 'Show the sidebar' })).toBeFocused()
  })

  test('nothing went to the console as an error', () => {
    expect(errors).toEqual([])
  })
})
