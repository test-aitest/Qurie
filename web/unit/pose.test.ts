import { expect, test } from 'bun:test'
import { guide, MATCH_POSE, POSE_TOLERANCE_DEG } from '../src/pose'

const deg = (d: number) => (d * Math.PI) / 180

function off(joint: number, degrees: number, base: number[] = MATCH_POSE): number[] {
  return base.map((value, index) => (index === joint ? value + deg(degrees) : value))
}

test('the picture pose matches every joint', () => {
  const result = guide(MATCH_POSE)
  expect(result.matched).toBe(6)
  expect(result.ok).toEqual([true, true, true, true, true, true])
  expect(result.hint).toBe('All 6 joints match.')
})

test('a joint inside the tolerance still matches', () => {
  expect(guide(off(2, POSE_TOLERANCE_DEG - 0.1)).matched).toBe(6)
  expect(guide(off(2, POSE_TOLERANCE_DEG + 0.1)).matched).toBe(5)
})

test('a forearm hanging low is told to come up, a little when close', () => {
  const result = guide(off(2, 9))
  expect(result.ok[2]).toBe(false)
  expect(Math.round(Math.abs(result.off[2]))).toBe(9)
  expect(result.hint).toBe('Raise the elbow a little.')
  expect(guide(off(2, 30)).hint).toBe('Raise the elbow.')
  expect(guide(off(2, -9)).hint).toBe('Lower the elbow a little.')
})

test('the worst joint gets the hint', () => {
  const result = guide(off(4, 4, off(2, 9)))
  expect(result.matched).toBe(4)
  expect(result.hint).toBe('Raise the elbow a little.')
  expect(guide(off(4, 20, off(2, 9))).hint).toBe('Twist the wrist.')
})

test('every joint has its own words', () => {
  expect(guide(off(0, 10)).hint).toBe('Turn the base a little.')
  expect(guide(off(1, -10)).hint).toBe('Lean the shoulder forward a little.')
  expect(guide(off(1, 10)).hint).toBe('Lean the shoulder back a little.')
  expect(guide(off(3, 10)).hint).toBe('Raise the wrist a little.')
  expect(guide(off(5, 10)).hint).toBe('Close the gripper a little.')
  expect(guide(off(5, -10)).hint).toBe('Open the gripper a little.')
})

test('within is the largest gap over all joints', () => {
  expect(guide(MATCH_POSE).within).toBe(0)
  expect(guide(off(4, -2.5, off(2, 1))).within).toBeCloseTo(2.5, 6)
})
