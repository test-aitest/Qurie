import { describe, expect, test } from 'bun:test'
import { secondsLeft } from '../src/format'
import { isBusy, isFolding } from '../src/nav'
import type { Fold, Snapshot } from '../src/types'

function snap(stage: Snapshot['stage'], fold: Fold | null): Snapshot {
  return { stage, fold, learn: { paused: '' } } as Snapshot
}

function folding(state: Fold['state']): Fold {
  return { state, detail: '', done_share: 0.5, left_s: 20 }
}

describe('folding the arm back after heat calibration stops', () => {
  test('the time left is in real seconds, so the sim arm says less', () => {
    expect(secondsLeft(20, 1)).toBe(20)
    expect(secondsLeft(20, 30)).toBe(1)
    expect(secondsLeft(45, 30)).toBe(2)
  })

  test('it never says zero seconds while the arm still moves', () => {
    expect(secondsLeft(0, 1)).toBe(1)
    expect(secondsLeft(0, 30)).toBe(1)
  })

  test('only a fold that is running keeps a new task from starting', () => {
    expect(isFolding(snap('tstopped', folding('run')))).toBe(true)
    expect(isBusy(snap('tstopped', folding('run')))).toBe(true)
    for (const state of ['done', 'stuck', 'stopped', 'off'] as const) {
      expect(isFolding(snap('tstopped', folding(state)))).toBe(false)
      expect(isBusy(snap('tstopped', folding(state)))).toBe(false)
    }
    expect(isBusy(snap('tstopped', null))).toBe(false)
  })
})
