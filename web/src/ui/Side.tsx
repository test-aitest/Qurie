import { useEffect, useState } from 'react'
import { api } from '../api'
import { cloudPastStatus, cloudTaskStatus, robotLine } from '../home'
import { isBusy, type PastJob, pastStatus, type Status, taskStatus, taskTitle, type View, when } from '../nav'
import type { Snapshot } from '../types'
import { newTask } from '../view'
import * as I from './icons'

export type Grip = {
  width: number
  onPointerDown: React.PointerEventHandler<HTMLDivElement>
  onKeyDown: React.KeyboardEventHandler<HTMLDivElement>
  onDoubleClick: () => void
}

type Props = {
  s: Snapshot
  view: View
  onHome: boolean
  shown: boolean
  closable: boolean
  grip: Grip
  onClose: () => void
  onNavigate: () => void
}

const TONES = { ok: 'good', idle: 'off', warn: 'warn', live: 'busy' }

function Dot({ status }: { status: Status }) {
  if (status.tone === 'live') return <i className="dot rdot" />
  return <i className={`dot ${TONES[status.tone]}`} />
}

export function Side({ s, view, onHome, shown, closable, grip, onClose, onNavigate }: Props) {
  const [past, setPast] = useState<PastJob[]>([])
  useEffect(() => {
    if (!shown) return
    let open = true
    api<{ jobs: PastJob[] }>('/jobs')
      .then((body) => {
        if (open) setPast(body.jobs)
      })
      .catch(() => {})
    return () => {
      open = false
    }
  }, [shown, s.job])

  const yours = robotLine(s.host, s.robot, s.arm.mode)
  const hasTask = s.stage !== 'home'
  const busy = isBusy(s)
  const cloud = s.host === 'cloud'
  const status = cloud ? cloudTaskStatus(s) : taskStatus(s)
  const here = { home: onHome && view !== 'robots', robots: onHome && view === 'robots', task: !onHome }
  return (
    <aside id="side" className="side" aria-label="Qurie" inert={!shown}>
      <div className="brand">
        <a className="blink mark" href="#home" aria-label="Qurie" onClick={onNavigate}>
          <I.Wordmark />
        </a>
        <span className="sp" />
        {closable && (
          <button className="sbt" type="button" aria-label="Hide the sidebar" aria-controls="side" aria-expanded="true" onClick={onClose}>
            <I.Panel />
          </button>
        )}
      </div>
      <button
        className="newp"
        type="button"
        disabled={busy}
        title={busy ? 'Stop first to start a new task' : undefined}
        onClick={() => {
          onNavigate()
          newTask(s)
        }}
      >
        <I.Plus />
        New task
      </button>
      <nav className="nav" aria-label="Main">
        <a className={here.home ? 'on' : undefined} href="#home" aria-current={here.home ? 'page' : undefined} onClick={onNavigate}>
          <I.Home />
          Home
        </a>
        <a className={here.robots ? 'on' : undefined} href="#robots" aria-current={here.robots ? 'page' : undefined} onClick={onNavigate}>
          <I.Robots />
          Robots
        </a>
      </nav>
      <span className="sh">Your robot</span>
      <div className="rob">
        <span className="pic">
          <I.Robot />
        </span>
        <span>
          <b>{yours.name}</b>
          <span>
            <i className={s.arm.mode === 'none' ? 'dot off' : 'dot good'} />
            {yours.arm}
          </span>
        </span>
      </div>
      {(hasTask || past.length > 0) && (
        <>
          <span className="sh">Recent</span>
          <div className="recent">
            {hasTask && (
              <a className={here.task ? 'on' : undefined} href="#task" aria-current={here.task ? 'page' : undefined} onClick={onNavigate}>
                <span className="rt">{taskTitle(s.spec, s.request)}</span>
                <span className="rm">
                  <Dot status={status} />
                  {status.text}
                </span>
              </a>
            )}
            {past.map((job) => {
              const done = cloud ? cloudPastStatus(job) : pastStatus(job)
              return (
                <div className="past" key={job.job}>
                  <span className="rt">{taskTitle(job, job.request)}</span>
                  <span className="rm">
                    <Dot status={done} />
                    {`${done.text} · ${when(job.at)}`}
                  </span>
                </div>
              )
            })}
          </div>
        </>
      )}
      {cloud && (
        <div className="hx-upg hx-soon">
          <span>
            <b>Upgrade to Pro</b>
            <span className="hx-us">Coming soon</span>
          </span>
          <span className="hx-ui">
            <I.Bolt />
          </span>
        </div>
      )}
      <div
        className="srz"
        role="separator"
        aria-orientation="vertical"
        aria-label="Resize the sidebar"
        aria-valuemin={200}
        aria-valuemax={360}
        aria-valuenow={grip.width}
        tabIndex={0}
        onPointerDown={grip.onPointerDown}
        onKeyDown={grip.onKeyDown}
        onDoubleClick={grip.onDoubleClick}
      />
    </aside>
  )
}
