import { useCallback, useRef, useState } from 'react'
import { upload } from './api'
import { type Picked, videoProblem, videoType } from './motion'

function readDuration(file: File): Promise<number | null> {
  return new Promise((resolve) => {
    const url = URL.createObjectURL(file)
    const probe = document.createElement('video')
    const done = (seconds: number | null) => {
      URL.revokeObjectURL(url)
      probe.removeAttribute('src')
      resolve(seconds)
    }
    probe.preload = 'metadata'
    probe.muted = true
    probe.onloadedmetadata = () => done(Number.isFinite(probe.duration) ? probe.duration : null)
    probe.onerror = () => done(null)
    probe.src = url
  })
}

export type VideoPick = {
  picked: Picked | null
  input: React.RefObject<HTMLInputElement | null>
  open: () => void
  clear: () => void
  onChange: React.ChangeEventHandler<HTMLInputElement>
  send: () => Promise<string | null>
}

export function useVideoPick(onProblem: (text: string) => void): VideoPick {
  const [picked, setPicked] = useState<Picked | null>(null)
  const input = useRef<HTMLInputElement>(null)
  const open = useCallback(() => input.current?.click(), [])
  const clear = useCallback(() => {
    setPicked(null)
    if (input.current) input.current.value = ''
  }, [])
  const onChange = useCallback<React.ChangeEventHandler<HTMLInputElement>>(
    (event) => {
      const file = event.target.files?.[0]
      if (!file) return
      const problem = videoProblem(file)
      if (problem) {
        onProblem(problem)
        event.target.value = ''
        return
      }
      const type = videoType(file) ?? 'video/mp4'
      onProblem('')
      setPicked({ file, type, duration_s: null })
      readDuration(file).then((seconds) => setPicked((now) => (now && now.file === file ? { ...now, duration_s: seconds } : now)))
    },
    [onProblem],
  )
  const send = useCallback(async () => (picked ? (await upload(picked.file, picked.type)).id : null), [picked])
  return { picked, input, open, clear, onChange, send }
}
