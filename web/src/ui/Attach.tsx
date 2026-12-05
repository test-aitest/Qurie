import { chipText, VIDEO_ACCEPT } from '../motion'
import type { VideoPick } from '../video'
import * as I from './icons'

export function AttachInput({ pick }: { pick: VideoPick }) {
  return <input ref={pick.input} className="vfile" type="file" accept={VIDEO_ACCEPT} tabIndex={-1} aria-hidden="true" onChange={pick.onChange} />
}

export function AttachButton({ pick, label = 'Add a video' }: { pick: VideoPick; label?: string }) {
  return (
    <button className="tb" type="button" aria-label={label} title={label} onClick={pick.open}>
      <I.Plus />
    </button>
  )
}

export function VideoChip({ name, seconds, onRemove }: { name: string; seconds: number | null | undefined; onRemove?: () => void }) {
  return (
    <span className="vchip">
      <I.Film />
      <span className="vname">{chipText(name, seconds)}</span>
      {onRemove && (
        <button className="vx" type="button" aria-label={`Remove ${name}`} onClick={onRemove}>
          <I.StepFail />
        </button>
      )}
    </span>
  )
}
