import { act } from '../api'
import { isBusy, taskTitle } from '../nav'
import type { Snapshot } from '../types'
import { newTask } from '../view'
import * as I from './icons'

export function Top({ s, sideOpen, onToggleSide }: { s: Snapshot; sideOpen: boolean; onToggleSide: () => void }) {
  const title = taskTitle(s.spec, s.request)
  const connected = s.arm.mode !== 'none'
  const canRun = (s.stage === 'ready' || s.stage === 'stopped') && Boolean(s.gate.result?.passed)
  const busy = isBusy(s)
  return (
    <header className="top">
      <div className="lead">
        <a className="homeb" href="#home" aria-label="Home" title="Home">
          <I.Logo />
        </a>
        <button className="sbt" type="button" aria-label={sideOpen ? 'Hide the sidebar' : 'Show the sidebar'} aria-controls="side" aria-expanded={sideOpen} onClick={onToggleSide}>
          <I.Panel />
        </button>
        <button
          className="sbt"
          type="button"
          aria-label="Start a new task"
          title={busy ? 'Stop first to start a new task' : 'Start a new task'}
          disabled={busy}
          onClick={() => newTask(s)}
        >
          <I.Plus />
        </button>
      </div>
      <span className="crumb">
        <b>{s.robot ? 'desk-arm' : 'New task'}</b>
        <span className="sl">/</span>
        <span className="t">{title}</span>
      </span>
      <span className="sp" />
      <span className="conn">
        {connected ? (
          <span className="cn-on is-on">
            <i className="dot good" />
            {s.arm.mode === 'real' ? 'SO-101 connected' : 'Sim arm connected'}
          </span>
        ) : (
          <span className="cn-off is-on">
            <i className="dot off" />
            No robot connected
          </span>
        )}
      </span>
      <button className="run" type="button" aria-disabled={!canRun} onClick={() => canRun && act('run_live').catch(() => {})}>
        <I.Lock />
        Run on the arm
      </button>
      <button className="stopb" type="button" onClick={() => act('stop')} aria-keyshortcuts="Escape">
        <I.StopSquare />
        Stop<kbd>Esc</kbd>
      </button>
    </header>
  )
}
