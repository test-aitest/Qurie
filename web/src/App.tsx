import { useCallback, useEffect, useState } from 'react'
import { act } from './api'
import { joinClasses } from './format'
import { isFolding } from './nav'
import { useStore } from './store'
import type { Snapshot } from './types'
import { Chat } from './ui/Chat'
import { Home } from './ui/Home'
import { Preview } from './ui/Preview'
import { Side } from './ui/Side'
import { Top } from './ui/Top'
import { isNarrow, useNarrow, useView } from './view'

const SIDE = 248
const SIDE_STEP = 16

function stageClasses(s: Snapshot): string[] {
  const key = s.stage === 'stopped' ? 'live' : s.stage === 'tstopped' ? 'test' : s.stage
  const here = s.path.indexOf(key)
  const reached = s.path.slice(0, here + 1).map((step) => `r-${step}`)
  if (s.stage === 'stopped') reached.push('r-stopped')
  if (s.stage === 'tstopped') reached.push('r-tstopped')
  const pastTest = here > s.path.indexOf('test')
  const phase = s.test?.phase
  const test = pastTest || phase === 'done' ? 'tpdone' : phase === 'cool' ? 'tp2' : 'tp1'
  return [`st-${s.stage}`, ...reached, test, s.connected ? 'cx' : '', s.learn.finished ? 'lfin' : '', isFolding(s) ? 'folding' : '']
}

function focusSoon(selector: string) {
  requestAnimationFrame(() => document.querySelector<HTMLElement>(selector)?.focus())
}

function clampSide(value: number): number {
  return Math.round(Math.max(200, Math.min(360, value)))
}

function drag(event: React.PointerEvent<HTMLDivElement>, from: number, set: (width: number) => void, done: () => void) {
  event.preventDefault()
  const start = event.clientX
  const move = (next: PointerEvent) => set(from + next.clientX - start)
  const up = () => {
    window.removeEventListener('pointermove', move)
    window.removeEventListener('pointerup', up)
    window.removeEventListener('pointercancel', up)
    done()
  }
  window.addEventListener('pointermove', move)
  window.addEventListener('pointerup', up)
  window.addEventListener('pointercancel', up)
}

export default function App() {
  const { snapshot, link, denied } = useStore()
  const view = useView()
  const narrow = useNarrow()
  const [sideOpen, setSideOpen] = useState(false)
  const [sideWidth, setSideWidth] = useState(0)
  const [chatWidth, setChatWidth] = useState(0)
  const [resizing, setResizing] = useState<'' | 'chat' | 'side'>('')
  const onHome = !snapshot || snapshot.stage === 'home' || view !== 'task'

  const openSide = useCallback(() => {
    setSideOpen(true)
    focusSoon('#side .brand .sbt')
  }, [])

  const closeSide = useCallback(() => {
    setSideOpen(false)
    focusSoon(onHome ? '.home .hsb' : '.top .lead .sbt')
  }, [onHome])

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return
      if (sideOpen && isNarrow()) {
        closeSide()
        return
      }
      if (!onHome && snapshot && (['test', 'live', 'learn'].includes(snapshot.stage) || isFolding(snapshot))) act('stop').catch(() => {})
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [snapshot, sideOpen, onHome, closeSide])

  const onResize = useCallback(
    (event: React.PointerEvent<HTMLDivElement>) => {
      if (event.button !== 0) return
      const beside = sideOpen && !isNarrow() ? sideWidth || SIDE : 0
      const clamp = (value: number) => Math.round(Math.max(300, Math.min(640, window.innerWidth - 480 - beside, value)))
      drag(
        event,
        chatWidth || (event.currentTarget.parentElement?.offsetWidth ?? 404),
        (width) => setChatWidth(clamp(width)),
        () => setResizing(''),
      )
      setResizing('chat')
    },
    [chatWidth, sideOpen, sideWidth],
  )

  const onSideResize = useCallback((event: React.PointerEvent<HTMLDivElement>) => {
    if (event.button !== 0) return
    drag(
      event,
      event.currentTarget.parentElement?.offsetWidth ?? SIDE,
      (width) => setSideWidth(clampSide(width)),
      () => setResizing(''),
    )
    setResizing('side')
  }, [])

  const onSideKey = useCallback(
    (event: React.KeyboardEvent<HTMLDivElement>) => {
      const step = event.key === 'ArrowLeft' ? -SIDE_STEP : event.key === 'ArrowRight' ? SIDE_STEP : 0
      if (!step) return
      event.preventDefault()
      setSideWidth(clampSide((sideWidth || SIDE) + step))
    },
    [sideWidth],
  )

  const closeIfOver = useCallback(() => {
    if (isNarrow()) setSideOpen(false)
  }, [])

  if (denied) {
    return (
      <div className="app st-home boot">
        <div className="boot-note denied" role="alert">
          <b>This link is from an earlier start of Qurie.</b>
          <span>
            Open the link that <code>qurie serve</code> printed in your terminal.
          </span>
        </div>
      </div>
    )
  }

  if (!snapshot) {
    return (
      <div className="app st-home boot">
        <p className="boot-note">{link ? 'Loading' : 'Connecting to Qurie'}</p>
      </div>
    )
  }

  const sideShown = sideOpen || (onHome && !narrow)
  const className = joinClasses(
    'app',
    ...stageClasses(snapshot),
    onHome && 'v-home',
    sideOpen && 'side-on',
    resizing === 'chat' && 'rzing',
    resizing === 'side' && 'srzing',
    !link && 'offline',
  )
  const style = { '--cw': chatWidth ? `${chatWidth}px` : 'initial', '--sw': sideWidth ? `${sideWidth}px` : 'initial' } as React.CSSProperties
  return (
    <div className={className} style={style} data-stage={snapshot.stage}>
      <Side
        s={snapshot}
        view={view}
        onHome={onHome}
        shown={sideShown}
        closable={!onHome || narrow}
        grip={{ width: sideWidth || SIDE, onPointerDown: onSideResize, onKeyDown: onSideKey, onDoubleClick: () => setSideWidth(0) }}
        onClose={closeSide}
        onNavigate={closeIfOver}
      />
      <div className="layer" inert={!onHome}>
        <Home s={snapshot} onShowSide={openSide} />
      </div>
      <div className="layer" inert={onHome}>
        <Top s={snapshot} sideOpen={sideOpen} onToggleSide={sideOpen ? closeSide : openSide} />
        <Chat s={snapshot} onResize={onResize} />
        <Preview s={snapshot} />
      </div>
      {sideOpen && narrow && <div className="scrim" onClick={closeSide} />}
      {!link && (
        <div className="linkdown" role="status">
          Lost the link to Qurie. Trying again.
        </div>
      )}
    </div>
  )
}
