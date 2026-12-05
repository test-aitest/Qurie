import { expect, test } from 'bun:test'
import { armChecks, LOW_VOLTS } from '../src/setup'

test('the found arm says all motors answered and the power is fine, with no temperature', () => {
  const checks = armChecks({ mode: 'sim', speed: 30, motors: 6, volts: 11.94, temp_c: 37 })
  expect(checks).toEqual([
    { text: 'All 6 motors answered', ok: true },
    { text: 'Power is fine, 11.9 V', ok: true },
  ])
  for (const check of checks) expect(`${check.text} ${check.note ?? ''}`).not.toContain('°')
})

test('a motor that did not answer is counted', () => {
  expect(armChecks({ mode: 'real', speed: 1, motors: 5, volts: 12.1, temp_c: 30 })[0]).toEqual({ text: '5 of 6 motors answered', ok: false })
})

test('a low supply is not called fine', () => {
  const power = armChecks({ mode: 'real', speed: 1, motors: 6, volts: LOW_VOLTS - 0.3, temp_c: 30 })[1]
  expect(power).toEqual({ text: 'Power is low, 10.2 V', ok: false, note: 'it stops under 10.5 V' })
  expect(armChecks({ mode: 'real', speed: 1, motors: 6, volts: LOW_VOLTS, temp_c: 30 })[1].ok).toBe(true)
})

test('before the arm answers there is nothing to show', () => {
  expect(armChecks({ mode: 'none', speed: 1 })).toEqual([])
})
