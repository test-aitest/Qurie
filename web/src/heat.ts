import { sentence } from './format'

export const RAMP: readonly (readonly [number, string])[] = [
  [25, '#FCDDE2'],
  [31, '#F8C0C8'],
  [36, '#F09FAB'],
  [41, '#E27A8A'],
  [44, '#D0596D'],
  [52, '#AC2B45'],
  [60, '#7A1429'],
]

export const RAMP_FROM_C = RAMP[0][0]
export const RAMP_TO_C = RAMP[RAMP.length - 1][0]
export const LINE_FROM_C = 41.6
export const BAND_FILL = '#F09FAB'

export const STOP_RED = '#D92D20'
export const BRAND_ORANGE = '#E4570F'

export const MOTOR_NAMES = ['Base', 'Shoulder', 'Elbow', 'Wrist', 'Wrist roll', 'Gripper']

type Rgb = [number, number, number]

export function rgbOf(hex: string): Rgb {
  return [1, 3, 5].map((at) => Number.parseInt(hex.slice(at, at + 2), 16)) as Rgb
}

export function heatRgb(celsius: number): Rgb {
  const at = Math.max(RAMP_FROM_C, Math.min(RAMP_TO_C, Number.isFinite(celsius) ? celsius : RAMP_FROM_C))
  let k = 0
  while (k < RAMP.length - 2 && at > RAMP[k + 1][0]) k += 1
  const [fromC, fromHex] = RAMP[k]
  const [toC, toHex] = RAMP[k + 1]
  const share = (at - fromC) / (toC - fromC)
  const from = rgbOf(fromHex)
  const to = rgbOf(toHex)
  return from.map((channel, index) => Math.round(channel + (to[index] - channel) * share)) as Rgb
}

export function heatColor(celsius: number): string {
  return `rgb(${heatRgb(celsius).join(', ')})`
}

export function rampCss(): string {
  const span = RAMP_TO_C - RAMP_FROM_C
  return `linear-gradient(90deg, ${RAMP.map(([c, hex]) => `${hex} ${(((c - RAMP_FROM_C) / span) * 100).toFixed(1)}%`).join(', ')})`
}

export type Stop = { offset: number; color: string }

export function lineStops(fromC = LINE_FROM_C): Stop[] {
  const span = RAMP_TO_C - fromC
  return [{ offset: 0, color: heatColor(fromC) }, ...RAMP.filter(([c]) => c > fromC).map(([c, hex]) => ({ offset: (c - fromC) / span, color: hex }))]
}

export function lineCss(): string {
  return `linear-gradient(90deg, ${lineStops()
    .map((stop) => `${stop.color} ${(stop.offset * 100).toFixed(1)}%`)
    .join(', ')})`
}

export function hottest(temps: number[]): number {
  return temps.reduce((best, value, index) => (value > temps[best] ? index : best), 0)
}

export function degrees(celsius: number): string {
  return `${Math.round(celsius)} °C`
}

export function motorTip(index: number, celsius: number): string {
  return `${MOTOR_NAMES[index] ?? 'Motor'} · ${degrees(celsius)}`
}

export function graphTip(seconds: number, name: string, celsius: number, predicted = false): string {
  return `${Math.round(seconds / 60)} min · ${name} ${degrees(celsius)}${predicted ? ', predicted' : ''}`
}

export function nearest(series: [number, number][], seconds: number): [number, number] | null {
  if (!series.length) return null
  let best = series[0]
  for (const point of series) if (Math.abs(point[0] - seconds) < Math.abs(best[0] - seconds)) best = point
  return best
}

export function stopNote(reason: string | undefined): string {
  return reason ? sentence(reason) : ''
}

export function coolShare(start: number, now: number, target: number): number {
  if (start <= target) return now <= target ? 1 : 0
  return Math.min(1, Math.max(0, (start - now) / (start - target)))
}
