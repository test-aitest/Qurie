import { followSignIn } from './signin'
import type { ArmFrame, FieldFrame, Snapshot, Upload } from './types'

const KEY = 'qurie.token'

function readToken(): string {
  const hash = new URLSearchParams(window.location.hash.slice(1))
  const fromHash = hash.get('t')
  if (fromHash) {
    sessionStorage.setItem(KEY, fromHash)
    history.replaceState(null, '', window.location.pathname + window.location.search)
    return fromHash
  }
  return sessionStorage.getItem(KEY) ?? ''
}

export const token = readToken()

window.addEventListener('hashchange', () => {
  if (new URLSearchParams(window.location.hash.slice(1)).get('t')) {
    sessionStorage.setItem(KEY, new URLSearchParams(window.location.hash.slice(1)).get('t') ?? '')
    window.location.replace(window.location.pathname)
  }
})

export async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
  const response = await fetch(`/api${path}`, {
    ...init,
    headers: { Authorization: `Bearer ${token}`, 'Content-Type': 'application/json', ...(init.headers ?? {}) },
  })
  if (!response.ok) {
    followSignIn(response)
    const body = await response.json().catch(() => ({ detail: response.statusText }))
    throw new Error(body.detail ?? response.statusText)
  }
  return response.json() as Promise<T>
}

export async function apiBytes(path: string): Promise<ArrayBuffer> {
  const response = await fetch(`/api${path}`, { headers: { Authorization: `Bearer ${token}` } })
  if (!response.ok) {
    followSignIn(response)
    throw new Error(response.statusText)
  }
  return response.arrayBuffer()
}

export function act(action: string, payload: object = {}) {
  return api<{ ok: boolean }>(`/act/${action}`, { method: 'POST', body: JSON.stringify(payload) })
}

export function upload(file: File, type: string) {
  return api<Upload>(`/upload?name=${encodeURIComponent(file.name)}`, { method: 'POST', body: file, headers: { 'Content-Type': type } })
}

function parseField(buffer: ArrayBuffer): FieldFrame | null {
  const view = new DataView(buffer)
  const magic = String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3))
  if (magic !== 'SKF1') return null
  const arms = view.getUint16(4, true)
  const frames = view.getUint16(6, true)
  const cycle = view.getUint16(8, true)
  const at = view.getFloat32(12, true)
  const stopAt = view.getFloat32(16, true)
  let offset = 20
  const joints = new Float32Array(buffer.slice(offset, offset + arms * frames * 6 * 4))
  offset += arms * frames * 6 * 4
  const cubes = new Float32Array(buffer.slice(offset, offset + arms * frames * 3 * 4))
  offset += arms * frames * 3 * 4
  const temps = new Float32Array(buffer.slice(offset, offset + arms * 6 * 4))
  offset += arms * 6 * 4
  const alive = new Uint8Array(buffer.slice(offset, offset + arms))
  return { at, cycle, stopAt, arms, frames, joints, cubes, temps, alive }
}

export type Listener = {
  state: (snapshot: Snapshot) => void
  arm: (frame: ArmFrame) => void
  field: (frame: FieldFrame) => void
  link: (up: boolean) => void
  denied: () => void
}

export function connect(listener: Listener): () => void {
  let socket: WebSocket | null = null
  let closed = false
  let beat = 0
  let retry = 0
  const open = () => {
    const scheme = window.location.protocol === 'https:' ? 'wss' : 'ws'
    socket = new WebSocket(`${scheme}://${window.location.host}/api/stream?token=${encodeURIComponent(token)}`)
    socket.binaryType = 'arraybuffer'
    let opened = false
    socket.onopen = () => {
      opened = true
      listener.link(true)
      beat = window.setInterval(() => {
        if (document.visibilityState === 'visible') socket?.send('beat')
      }, 500)
    }
    socket.onmessage = (event) => {
      if (event.data instanceof ArrayBuffer) {
        const frame = parseField(event.data)
        if (frame) listener.field(frame)
        return
      }
      const message = JSON.parse(event.data)
      if (message.type === 'state') listener.state(message.state)
      else if (message.type === 'arm') listener.arm(message)
    }
    socket.onclose = async () => {
      window.clearInterval(beat)
      listener.link(false)
      if (closed) return
      if (!opened) {
        const probe = await fetch('/api/state', { headers: { Authorization: `Bearer ${token}` } }).catch(() => null)
        if (probe?.status === 401) {
          closed = true
          if (!followSignIn(probe)) listener.denied()
          return
        }
      }
      retry = window.setTimeout(open, 800)
    }
  }
  open()
  return () => {
    closed = true
    window.clearTimeout(retry)
    window.clearInterval(beat)
    socket?.close()
  }
}
