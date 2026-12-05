import { expect, test } from 'bun:test'
import { sentence } from '../src/format'
import { learnShare, roundsOn } from '../src/rounds'
import { LINE_WORDS, splitLines } from '../src/setup'
import type { Rounds, Snapshot } from '../src/types'

const ROUNDS: Rounds = {
  round: 3,
  of: 8,
  where: 'gpu',
  final: false,
  status: 'Round 3 · best so far 312 cycles an hour',
  change: 'rest after each lift 1 s → 2 s, since round 2 hit 60 °C',
  progress: 0.46,
  best: null,
  history: [],
  done: false,
  stopped: '',
  note: '',
}

function snap(learn: Partial<Snapshot['learn']>, rounds?: Rounds): Snapshot {
  return { learn: { progress: 0.41, finished: false, ...learn }, rounds } as Snapshot
}

test('the one progress bar follows the rounds once they start', () => {
  expect(roundsOn(snap({}, ROUNDS))).toBe(true)
  expect(learnShare(snap({}, ROUNDS))).toBe(0.46)
})

test('before the rounds start, or without them, it follows the learning run', () => {
  expect(roundsOn(snap({}, { ...ROUNDS, of: 0 }))).toBe(false)
  expect(learnShare(snap({}, { ...ROUNDS, of: 0 }))).toBe(0.41)
  expect(learnShare(snap({}))).toBe(0.41)
})

test('a finished run is full whatever the rounds say', () => {
  expect(learnShare(snap({ finished: true }, { ...ROUNDS, progress: 0.9 }))).toBe(1)
})

test('the change line reads as one sentence', () => {
  expect(sentence(ROUNDS.change)).toBe('Rest after each lift 1 s → 2 s, since round 2 hit 60 °C.')
  expect(sentence('Done.')).toBe('Done.')
  expect(sentence('  ')).toBe('')
})

test('setup lines split into what was found and what the arm did', () => {
  const lines = ['identify', 'lerobot', 'look', 'checks', 'probe', 'start', 'record'].map((key) => ({ key, state: 'ok' as const, text: key }))
  const { connect, motion } = splitLines(lines)
  expect(connect.map((line) => line.key)).toEqual(['identify', 'lerobot', 'look'])
  expect(motion.map((line) => line.key)).toEqual(['checks', 'probe', 'start', 'record'])
})

test('a failed or stopped line always carries a word, not just a colour', () => {
  expect(LINE_WORDS.fail).toBe('Failed')
  expect(LINE_WORDS.stopped).toBe('Stopped')
  expect(LINE_WORDS.ok).toBeUndefined()
})
