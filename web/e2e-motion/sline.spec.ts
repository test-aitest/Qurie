import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { expect, test } from '@playwright/test'

const OUT = process.env.QURIE_RECORD_DIR as string

function token(): string {
  return JSON.parse(readFileSync(join(process.env.QURIE_E2E_HOME as string, 'server.json'), 'utf8')).token
}

for (const width of [1440, 390]) {
  test(`a running setup line keeps its spinner and full-width text after planning, at ${width} px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 })
    await page.goto(`/#t=${token()}`)
    await expect(page.locator('.app').first()).toBeVisible()
    const measured = await page.evaluate(() => {
      const app = document.createElement('div')
      app.className = 'app st-test r-plan r-test'
      app.style.cssText = 'display:block;position:fixed;left:0;top:0;width:360px;height:auto;z-index:99999;background:#fff;padding:12px'
      app.innerHTML =
        '<div class="msg g-plan"><ul class="slines">' +
        '<li class="sline is-ok"><span class="si good"></span><span>Checked: 6 motors, 12.0 V, motors off, 25 °C.</span></li>' +
        '<li class="sline is-run"><span class="spn sline-spn"></span><span id="probe-text">The elbow flex carries 15% load where the model expects 3%. I will probe it again before moving.</span></li>' +
        '<li class="step"><span class="st"><span class="spn"></span></span><span>A planning step</span></li>' +
        '</ul></div>'
      document.body.append(app)
      const text = document.getElementById('probe-text') as HTMLElement
      const spinner = app.querySelector('.sline .spn') as HTMLElement
      const step = app.querySelector('.step .spn') as HTMLElement
      return { width: text.getBoundingClientRect().width, spinner: getComputedStyle(spinner).display, step: getComputedStyle(step).display }
    })
    expect(measured.spinner).not.toBe('none')
    expect(measured.step).toBe('none')
    expect(measured.width).toBeGreaterThan(200)
    await page.screenshot({ path: join(OUT, `sline-fix-${width}.png`), clip: { x: 0, y: 0, width: Math.min(width, 400), height: 200 } })
  })
}
