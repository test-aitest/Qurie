import { describe, expect, test } from 'bun:test'
import { BRAND_ORANGE, coolShare, graphTip, heatColor, heatRgb, hottest, lineStops, MOTOR_NAMES, motorTip, nearest, RAMP, rampCss, rgbOf, STOP_RED, stopNote } from '../src/heat'

function luminance([r, g, b]: number[]): number {
  const [lr, lg, lb] = [r, g, b].map((c) => {
    const v = c / 255
    return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4
  })
  return 0.2126 * lr + 0.7152 * lg + 0.0722 * lb
}

function hue([r, g, b]: number[]): number {
  const max = Math.max(r, g, b)
  const min = Math.min(r, g, b)
  if (max === min) return 0
  const raw = max === r ? (g - b) / (max - min) : max === g ? 2 + (b - r) / (max - min) : 4 + (r - g) / (max - min)
  return (raw * 60 + 360) % 360
}

function apart(a: number, b: number): number {
  const d = Math.abs(a - b) % 360
  return Math.min(d, 360 - d)
}

describe('temperature ramp', () => {
  test('ends at the pale rose for 25 °C and the deep wine for 60 °C', () => {
    expect(heatColor(25)).toBe('rgb(252, 221, 226)')
    expect(heatColor(60)).toBe('rgb(122, 20, 41)')
  })

  test('hits every stop of the colour rules exactly', () => {
    for (const [celsius, hex] of RAMP) expect(heatRgb(celsius)).toEqual(rgbOf(hex))
  })

  test('blends linearly between stops', () => {
    expect(heatColor(48)).toBe('rgb(190, 66, 89)')
    expect(heatColor(28)).toBe('rgb(250, 207, 213)')
  })

  test('clamps below 25 °C and above 60 °C, and treats a missing reading as cool', () => {
    expect(heatColor(12)).toBe(heatColor(25))
    expect(heatColor(75)).toBe(heatColor(60))
    expect(heatColor(Number.NaN)).toBe(heatColor(25))
  })

  test('gets darker with every degree, so hotter always reads darker', () => {
    let last = Number.POSITIVE_INFINITY
    for (let celsius = 25; celsius <= 60; celsius += 1) {
      const now = luminance(heatRgb(celsius))
      expect(now).toBeLessThanOrEqual(last)
      last = now
    }
    expect(luminance(heatRgb(25)) / luminance(heatRgb(60))).toBeGreaterThan(10)
  })

  test('keeps its hue away from the brand orange and the stop red', () => {
    for (const [, hex] of RAMP) {
      expect(apart(hue(rgbOf(hex)), hue(rgbOf(BRAND_ORANGE)))).toBeGreaterThan(25)
      expect(apart(hue(rgbOf(hex)), hue(rgbOf(STOP_RED)))).toBeGreaterThan(12)
    }
  })

  test('the scale bar runs the whole ramp from 0% to 100%', () => {
    expect(rampCss()).toBe('linear-gradient(90deg, #FCDDE2 0.0%, #F8C0C8 17.1%, #F09FAB 31.4%, #E27A8A 45.7%, #D0596D 54.3%, #AC2B45 77.1%, #7A1429 100.0%)')
  })

  test('the line starts at a colour that still shows on white and ends at 60 °C', () => {
    const stops = lineStops()
    expect(stops[0]).toEqual({ offset: 0, color: heatColor(41.6) })
    expect(stops[stops.length - 1]).toEqual({ offset: 1, color: '#7A1429' })
    for (let k = 1; k < stops.length; k += 1) expect(stops[k].offset).toBeGreaterThan(stops[k - 1].offset)
  })
})

describe('tooltips', () => {
  test('a motor marker names the motor and its temperature', () => {
    expect(motorTip(1, 44.4)).toBe('Shoulder · 44 °C')
    expect(motorTip(4, 38.5)).toBe('Wrist roll · 39 °C')
    expect(MOTOR_NAMES.map((_, index) => motorTip(index, 30))).toEqual(['Base · 30 °C', 'Shoulder · 30 °C', 'Elbow · 30 °C', 'Wrist · 30 °C', 'Wrist roll · 30 °C', 'Gripper · 30 °C'])
  })

  test('the graph reads minutes, the motor and its temperature', () => {
    expect(graphTip(720, 'Elbow', 47.2)).toBe('12 min · Elbow 47 °C')
    expect(graphTip(0, 'Shoulder', 24.6)).toBe('0 min · Shoulder 25 °C')
    expect(graphTip(1830, 'Shoulder', 52.04, true)).toBe('31 min · Shoulder 52 °C, predicted')
  })

  test('the crosshair snaps to the nearest reading', () => {
    const series: [number, number][] = [
      [0, 25],
      [60, 27],
      [120, 30],
    ]
    expect(nearest(series, 80)).toEqual([60, 27])
    expect(nearest(series, 500)).toEqual([120, 30])
    expect(nearest([], 10)).toBeNull()
  })

  test('the hottest motor is the one with the highest reading', () => {
    expect(hottest([31, 44, 47.5, 40, 35, 36])).toBe(2)
    expect(hottest([30, 30, 30])).toBe(0)
  })
})

describe('the reason for the stop temperature', () => {
  test('reads as one quiet sentence under the stop step', () => {
    expect(stopNote('Stops at 54 °C: above that the shoulder gets too weak to carry 200 g')).toBe('Stops at 54 °C: above that the shoulder gets too weak to carry 200 g.')
  })

  test('shows nothing when the plan has no reason', () => {
    expect(stopNote('')).toBe('')
    expect(stopNote(undefined)).toBe('')
  })
})

describe('waiting for a motor to cool', () => {
  test('the bar fills as the motor cools from where it started to the target', () => {
    expect(coolShare(58, 58, 50)).toBe(0)
    expect(coolShare(58, 54, 50)).toBe(0.5)
    expect(coolShare(58, 50, 50)).toBe(1)
  })

  test('the bar never runs backwards past empty or beyond full', () => {
    expect(coolShare(58, 59, 50)).toBe(0)
    expect(coolShare(58, 48, 50)).toBe(1)
  })

  test('a motor already at the target reads as done', () => {
    expect(coolShare(50, 50, 50)).toBe(1)
    expect(coolShare(49, 49, 50)).toBe(1)
  })
})
