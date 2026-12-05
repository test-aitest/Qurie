import { useSyncExternalStore } from 'react'
import { connect } from './api'
import type { ArmFrame, FieldFrame, Snapshot } from './types'

type Store = {
  snapshot: Snapshot | null
  link: boolean
  denied: boolean
}

let current: Store = { snapshot: null, link: false, denied: false }
let armFrame: ArmFrame | null = null
let fieldFrame: FieldFrame | null = null
const watchers = new Set<() => void>()
const armWatchers = new Set<(frame: ArmFrame) => void>()
const fieldWatchers = new Set<(frame: FieldFrame) => void>()

function emit() {
  for (const watch of watchers) watch()
}

let started = false
function start() {
  if (started) return
  started = true
  connect({
    state: (snapshot) => {
      current = { ...current, snapshot }
      emit()
    },
    link: (up) => {
      current = { ...current, link: up }
      emit()
    },
    denied: () => {
      current = { ...current, denied: true }
      emit()
    },
    arm: (frame) => {
      armFrame = frame
      for (const watch of armWatchers) watch(frame)
    },
    field: (frame) => {
      fieldFrame = frame
      for (const watch of fieldWatchers) watch(frame)
    },
  })
}

export function useStore(): Store {
  start()
  return useSyncExternalStore(
    (watch) => {
      watchers.add(watch)
      return () => watchers.delete(watch)
    },
    () => current,
  )
}

export function onArm(watch: (frame: ArmFrame) => void): () => void {
  armWatchers.add(watch)
  if (armFrame) watch(armFrame)
  return () => armWatchers.delete(watch)
}

export function onField(watch: (frame: FieldFrame) => void): () => void {
  fieldWatchers.add(watch)
  if (fieldFrame) watch(fieldFrame)
  return () => fieldWatchers.delete(watch)
}
