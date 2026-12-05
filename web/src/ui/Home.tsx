import { Fragment, useCallback, useEffect, useId, useRef, useState } from 'react'
import { act, api } from '../api'
import { joinClasses, learnPlace } from '../format'
import { aiModel, armChip, budget, type DoctorRow, EXAMPLES, examplesFor, type Pick, robotTile, simulator, tone, type Usage } from '../home'
import { sendProblem } from '../motion'
import { isBusy } from '../nav'
import type { Snapshot } from '../types'
import { go } from '../view'
import { useVideoPick } from '../video'
import { AttachButton, AttachInput, VideoChip } from './Attach'
import * as I from './icons'

const ROBOTS = [
  { file: 'robotstudio_so101', name: 'SO-101' },
  { file: 'unitree_go2', name: 'Go2' },
  { file: 'unitree_g1', name: 'G1' },
  { file: 'aloha', name: 'ALOHA' },
]

const CONNECTIONS = [
  { check: 'Arm on USB', title: 'USB serial', icon: I.Usb, ok: (row: DoctorRow) => (row.detail.startsWith('Using the simulated') ? 'Sim arm' : 'Connected') },
  { check: 'MuJoCo', title: 'MuJoCo', icon: I.Physics, ok: () => 'Ready' },
  { check: 'Robot model', title: 'MuJoCo Menagerie', icon: I.Models, ok: () => 'Built in' },
  { check: 'Agent CLI', title: 'Agent CLI', icon: I.Terminal, ok: () => 'Found' },
]

const LINKS = [
  { name: 'GitHub', logo: '/logos/github.svg', size: 18, detail: 'Your robot repos · URDF, MJCF' },
  { name: 'Hugging Face', logo: '/logos/huggingface.svg', size: 20, detail: 'Your models and datasets' },
]

const MAC_ROWS = ['Python', 'Free disk', 'Screens']

const EXAMPLE = 'Lift a 200 g weight 6 times a minute for an hour. It must not overheat.'

function Picker({ title, pick }: { title: string; pick: Pick }) {
  const [open, setOpen] = useState(false)
  const [active, setActive] = useState(0)
  const button = useRef<HTMLButtonElement>(null)
  const list = useRef<HTMLUListElement>(null)
  const id = useId()

  useEffect(() => {
    if (open) list.current?.focus()
  }, [open])

  const close = () => {
    setOpen(false)
    button.current?.focus()
  }

  const choose = (index: number) => {
    if (!pick.options[index].soon) close()
  }

  const onKey = (event: React.KeyboardEvent<HTMLUListElement>) => {
    const last = pick.options.length - 1
    if (event.key === 'Escape') close()
    else if (event.key === 'Tab') setOpen(false)
    else if (event.key === 'ArrowDown') setActive((index) => Math.min(last, index + 1))
    else if (event.key === 'ArrowUp') setActive((index) => Math.max(0, index - 1))
    else if (event.key === 'Home') setActive(0)
    else if (event.key === 'End') setActive(last)
    else if (event.key === 'Enter' || event.key === ' ') choose(active)
    else return
    if (event.key !== 'Tab') event.preventDefault()
  }

  return (
    <span
      className="hx-pk"
      onBlur={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setOpen(false)
      }}
    >
      <button
        ref={button}
        type="button"
        className="hx-dd"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-label={`${title}: ${pick.label}. Change`}
        onClick={() => {
          setActive(0)
          setOpen((shown) => !shown)
        }}
      >
        {pick.label}
        <I.Caret />
      </button>
      {open && (
        <ul ref={list} className="hx-menu hx-dm" role="listbox" tabIndex={-1} aria-label={title} aria-activedescendant={`${id}-${active}`} onKeyDown={onKey}>
          {pick.options.map((item, index) => (
            <li
              id={`${id}-${index}`}
              key={item.name}
              role="option"
              aria-selected={!item.soon}
              aria-disabled={item.soon || undefined}
              className={joinClasses('hx-mi', index === active && 'hx-hv', item.soon && 'hx-off')}
              onPointerEnter={() => setActive(index)}
              onClick={() => choose(index)}
            >
              {item.logo ? <img src={item.logo} alt="" width="18" height="18" /> : <span />}
              <span>{item.name}</span>
              {item.soon ? <span className="hx-tag">Coming soon</span> : <I.Check />}
            </li>
          ))}
        </ul>
      )}
    </span>
  )
}

function BudgetCard({ usage, checking, onCheck }: { usage: Usage | undefined; checking: boolean; onCheck: () => void }) {
  const shown = usage ? budget(usage) : null
  return (
    <>
      <div className="hx-pnh">
        <h2>Your budget</h2>
        <span>you pay only while Qurie works</span>
        <span className="hx-sp" />
        <button className="hx-ib" type="button" aria-label="Check again" title="Check again" onClick={onCheck} disabled={checking}>
          <I.Refresh />
        </button>
      </div>
      <div className="hx-big">
        <b>{shown ? shown.left : '–'}</b>
        <span>{shown?.of ?? ''}</span>
      </div>
      <div className="hx-bar" role="img" aria-label={shown ? shown.label : 'Checking'}>
        <i style={{ width: `${(shown?.used ?? 0).toFixed(1)}%` }} />
      </div>
      {shown && (
        <>
          <dl>
            {shown.rows.map(([name, value]) => (
              <Fragment key={name}>
                <dt>{name}</dt>
                <dd>{value}</dd>
              </Fragment>
            ))}
          </dl>
          <p className="hx-nt">{shown.note}</p>
        </>
      )}
    </>
  )
}

export function Home({ s, onShowSide }: { s: Snapshot; onShowSide: () => void }) {
  const [text, setText] = useState(EXAMPLES[0].text)
  const [typed, setTyped] = useState(false)
  const [listing, setListing] = useState(false)
  const [active, setActive] = useState(-1)
  const listId = useId()
  const [hint, setHint] = useState('')
  const [rows, setRows] = useState<DoctorRow[]>([])
  const [usage, setUsage] = useState<Usage | null | undefined>(undefined)
  const [checkedAt, setCheckedAt] = useState('')
  const box = useRef<HTMLTextAreaElement>(null)
  const pick = useVideoPick(setHint)

  const load = useCallback(() => {
    api<{ checks: DoctorRow[]; usage?: Usage }>('/doctor')
      .then((body) => {
        setRows(body.checks)
        setUsage(body.usage ?? null)
      })
      .catch(() => setRows([]))
      .finally(() => setCheckedAt(new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })))
  }, [])

  useEffect(load, [load])

  const check = () => {
    setCheckedAt('')
    load()
  }

  const byName = Object.fromEntries(rows.map((row) => [row.name, row])) as Record<string, DoctorRow | undefined>
  const cores = byName.Compute?.detail.match(/^(\d+) cores, (.*)$/)?.slice(1)

  const usb = rows.find((row) => row.name === 'Arm on USB')
  const onUsb = usb?.status === 'ok' && !usb.detail.startsWith('Using the simulated')
  const cloud = s.host === 'cloud'
  const sim = simulator(byName.MuJoCo)
  const model = aiModel(byName.Reading)
  const examples = examplesFor(typed ? text : '')
  const listed = listing && examples.length > 0

  const showList = () => {
    setListing(true)
    setActive(-1)
  }

  const hideList = () => {
    setListing(false)
    setActive(-1)
  }

  const pickExample = (index: number) => {
    setText(examples[index].text)
    setTyped(false)
    setHint('')
    hideList()
  }

  const onBoxKey = (event: React.KeyboardEvent<HTMLTextAreaElement>) => {
    const last = examples.length - 1
    if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault()
      if (listed && active >= 0) pickExample(active)
      else send()
    } else if (event.key === 'ArrowDown' && (listed || examples.length > 0)) {
      event.preventDefault()
      setListing(true)
      setActive((index) => (listed ? Math.min(last, index + 1) : 0))
    } else if (event.key === 'ArrowUp' && listed) {
      event.preventDefault()
      setActive((index) => (index < 0 ? last : index - 1))
    } else if (event.key === 'Escape' && listed) {
      event.preventDefault()
      hideList()
    } else if (event.key === 'Tab') hideList()
  }

  const send = () => {
    const value = text.trim()
    const problem = sendProblem(value, Boolean(pick.picked))
    if (problem) {
      setHint(problem)
      box.current?.focus()
      return
    }
    const replacing = s.stage !== 'home'
    if (replacing && isBusy(s)) {
      setHint('Stop the current task before you start a new one')
      return
    }
    const start = async () => {
      if (replacing) await act('new')
      if (pick.picked) setHint('Sending the video')
      const video = await pick.send()
      await act('send', video ? { text: value, video } : { text: value })
      setText('')
      setHint('')
      pick.clear()
      go('task')
    }
    start().catch((error: Error) => setHint(error.message))
  }

  return (
    <main className="home">
      <button className="sbt hsb" type="button" aria-label="Show the sidebar" aria-controls="side" aria-expanded="false" onClick={onShowSide}>
        <I.Panel />
      </button>
      <h1 className="hero">
        What should your
        <br />
        robot do<em>?</em>
      </h1>
      <div className="box">
        <textarea
          ref={box}
          className="txt"
          aria-label="What should your robot do?"
          aria-autocomplete="list"
          aria-haspopup="listbox"
          aria-controls={listed ? listId : undefined}
          aria-activedescendant={listed && active >= 0 ? `${listId}-${active}` : undefined}
          placeholder={EXAMPLE}
          value={text}
          rows={2}
          onFocus={showList}
          onClick={() => setListing(true)}
          onBlur={hideList}
          onChange={(event) => {
            setText(event.target.value)
            setTyped(true)
            setHint('')
            showList()
          }}
          onKeyDown={onBoxKey}
        />
        {listed && (
          <ul id={listId} className="hx-menu hx-ex" role="listbox" aria-label="Example requests">
            {examples.map((example, index) => (
              <li
                id={`${listId}-${index}`}
                key={example.label}
                role="option"
                aria-selected={index === active}
                className={joinClasses('hx-mi', index === active && 'hx-hv')}
                onMouseDown={(event) => event.preventDefault()}
                onPointerEnter={() => setActive(index)}
                onClick={() => pickExample(index)}
              >
                <b>{example.label}</b>
                <span>{example.text}</span>
              </li>
            ))}
          </ul>
        )}
        <span className="hx-sr" role="status">
          {listed ? `${examples.length} example ${examples.length === 1 ? 'request' : 'requests'}. Up and down to choose, Enter to use.` : ''}
        </span>
        {pick.picked && <VideoChip name={pick.picked.file.name} seconds={pick.picked.duration_s} onRemove={pick.clear} />}
        <div className="tools">
          <AttachInput pick={pick} />
          <AttachButton pick={pick} />
          <span className="robot">
            <i className={onUsb ? 'dot good' : 'dot off'} />
            {armChip(s.host, Boolean(s.robot), onUsb)}
          </span>
          <span className="sp" />
          <button className="send" type="button" aria-label="Start" onClick={send}>
            <I.Send />
          </button>
        </div>
        {hint && (
          <div className="hx-hint" role="status">
            {hint}
          </div>
        )}
      </div>
      <section className="hx-band" aria-label={cloud ? 'Robots, connections and learning' : 'Robots and this computer'}>
        <div className="hx-bandg">
          <div className="hx-pn" id="robots">
            <div className="hx-pnh">
              <h2>Robots</h2>
              <span>from MuJoCo Menagerie</span>
            </div>
            <div className="hx-minis">
              {ROBOTS.map((robot) => {
                const tile = robotTile(robot.file, robot.name, onUsb)
                return (
                  <span className={joinClasses('hx-mini', tile.active ? 'hx-on' : 'hx-off')} key={robot.file} aria-disabled={tile.active ? undefined : true}>
                    <img className="hx-simv" src={`/robots/${robot.file}.webp`} alt={tile.alt} width="480" height="300" decoding="async" />
                    <span className="hx-rid">{robot.name}</span>
                    {tile.active ? (
                      <span className="hx-ron">
                        <i className="dot good" />
                        {tile.badge}
                      </span>
                    ) : (
                      <span className="hx-tag">{tile.badge}</span>
                    )}
                  </span>
                )
              })}
            </div>
          </div>
          <div className="hx-pn hx-cx">
            <div className="hx-pnh">
              <h2>Connections</h2>
              <span>{cloud ? 'on the Qurie server' : 'on this Mac'}</span>
            </div>
            <ul className="hx-ig">
              {cloud && (
                <>
                  <li>
                    <span className="hx-ii hx-lgf">{sim.logo && <img src={sim.logo} alt="" width="30" height="30" />}</span>
                    <span className="hx-nm">
                      <b>Simulator</b>
                      <span>{sim.detail}</span>
                    </span>
                    <Picker title="Simulator" pick={sim} />
                  </li>
                  <li>
                    <span className={joinClasses('hx-ii', model.logo && 'hx-lg')}>{model.logo ? <img src={model.logo} alt="" width="18" height="18" /> : <I.Reads />}</span>
                    <span className="hx-nm">
                      <b>AI model</b>
                      <span>{model.detail}</span>
                    </span>
                    <Picker title="AI model" pick={model} />
                  </li>
                  {LINKS.map((link) => (
                    <li key={link.name}>
                      <span className="hx-ii hx-lg">
                        <img src={link.logo} alt="" width={link.size} height={link.size} />
                      </span>
                      <span className="hx-nm">
                        <b>{link.name}</b>
                        <span>{link.detail}</span>
                      </span>
                      <button type="button" className="hx-cn" disabled aria-label={`Connect ${link.name}, coming soon`}>
                        Coming soon
                      </button>
                    </li>
                  ))}
                </>
              )}
              {!cloud &&
                CONNECTIONS.map(({ check, title, icon: Icon, ok }) => {
                  const row = byName[check]
                  return (
                    <li key={check}>
                      <span className="hx-ii">
                        <Icon />
                      </span>
                      <span className="hx-nm">
                        <b>{title}</b>
                        <span>{row ? row.detail : 'Checking'}</span>
                      </span>
                      <span className="hx-st">
                        <i className={`dot ${tone(row)}`} />
                        {row ? (row.status === 'ok' ? ok(row) : row.status === 'warn' ? 'Not found' : 'Needs a fix') : ''}
                      </span>
                    </li>
                  )
                })}
            </ul>
            {cloud && <p className="hx-note">Connecting GitHub or Hugging Face is coming soon, to bring in robots you build yourself.</p>}
          </div>
          <div className="hx-pn hx-cr">
            {cloud && usage !== null ? (
              <BudgetCard usage={usage} checking={!checkedAt} onCheck={check} />
            ) : cloud ? (
              <>
                <div className="hx-pnh">
                  <h2>Learning</h2>
                  <span>on {learnPlace(s.host, s.learn.where)}</span>
                </div>
                <div className="hx-big">
                  <b>{s.learn.worlds.toLocaleString('en-US')}</b>
                  <span>worlds learn at once</span>
                </div>
              </>
            ) : (
              <>
                <div className="hx-pnh">
                  <h2>This Mac</h2>
                  <span>runs the sim and the learning</span>
                </div>
                <div className="hx-big">
                  <b>{cores ? `${cores[0]} cores` : '–'}</b>
                  <span>{cores ? cores[1] : ''}</span>
                </div>
                <dl>
                  {MAC_ROWS.map((name) => (
                    <Fragment key={name}>
                      <dt>{name}</dt>
                      <dd>{byName[name]?.detail ?? '–'}</dd>
                    </Fragment>
                  ))}
                </dl>
              </>
            )}
            {!cloud && (
              <div className="hx-ft">
                <span>{checkedAt ? `Checked at ${checkedAt}` : 'Checking'}</span>
                <button className="hx-qb" type="button" onClick={check} disabled={!checkedAt}>
                  <I.Refresh />
                  Check again
                </button>
              </div>
            )}
          </div>
        </div>
      </section>
    </main>
  )
}
