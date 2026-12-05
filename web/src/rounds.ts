import type { Snapshot } from './types'

export function roundsOn(s: Snapshot): boolean {
  return Boolean(s.rounds && s.rounds.of > 0)
}

export function learnShare(s: Snapshot): number {
  if (s.learn.finished) return 1
  return s.rounds && roundsOn(s) ? s.rounds.progress : s.learn.progress
}
