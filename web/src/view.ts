import { useSyncExternalStore } from 'react'
import { act } from './api'
import { type View, viewOf } from './nav'
import type { Snapshot } from './types'

const NARROW = '(max-width: 860px)'

function watchHash(change: () => void) {
  window.addEventListener('hashchange', change)
  return () => window.removeEventListener('hashchange', change)
}

export function useView(): View {
  return useSyncExternalStore(watchHash, () => viewOf(window.location.hash))
}

export function go(view: View) {
  window.location.hash = view
}

export function newTask(s: Snapshot) {
  if (s.stage === 'home') {
    go('home')
    return
  }
  act('new')
    .then(() => go('home'))
    .catch(() => {})
}

function watchWidth(change: () => void) {
  const query = window.matchMedia(NARROW)
  query.addEventListener('change', change)
  return () => query.removeEventListener('change', change)
}

export function useNarrow(): boolean {
  return useSyncExternalStore(watchWidth, () => window.matchMedia(NARROW).matches)
}

export function isNarrow(): boolean {
  return window.matchMedia(NARROW).matches
}
