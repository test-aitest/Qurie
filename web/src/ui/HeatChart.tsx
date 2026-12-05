import { useId, useState } from 'react'
import { BAND_FILL, graphTip, heatColor, LINE_FROM_C, lineStops, nearest, STOP_RED } from '../heat'

type Props = {
  name: string
  series: [number, number][]
  predicted: [number, number][] | null
  fitSpans: [number, number][]
  stopAt: number
  foldAt: number | null
  totalS: number
  passed: boolean
  band?: number
  label?: string
}

type Hover = { at: number; celsius: number; predicted: boolean }

const W = 380
const H = 170
const L = 30
const R = 10
const T = 10
const B = 22
const YMIN = 20
const YMAX = 65
const STOP_LABEL_W = 120
const TIP_FLIP_X = 250

function pct(value: number, of: number): string {
  return `${((value / of) * 100).toFixed(2)}%`
}

export function HeatChart({ name, series, predicted, fitSpans, stopAt, foldAt, totalS, passed, band = 0, label }: Props) {
  const gradient = `heat${useId().replace(/[^a-zA-Z0-9_-]/g, '')}`
  const [hover, setHover] = useState<Hover | null>(null)
  const span = Math.max(totalS, series.length ? series[series.length - 1][0] : 1)
  const x = (t: number) => L + (t / span) * (W - L - R)
  const y = (c: number) => T + ((YMAX - c) / (YMAX - YMIN)) * (H - T - B)
  const path = (points: [number, number][]) => points.map(([t, c], i) => `${i ? 'L' : 'M'}${x(t).toFixed(1)},${y(c).toFixed(1)}`).join(' ')
  const guess = passed && predicted ? predicted : null
  const last = series[series.length - 1]
  const ribbon =
    guess && band > 0
      ? `${guess.map(([t, c], i) => `${i ? 'L' : 'M'}${x(t).toFixed(1)},${y(c + band).toFixed(1)}`).join(' ')} ${[...guess]
          .reverse()
          .map(([t, c]) => `L${x(t).toFixed(1)},${y(c - band).toFixed(1)}`)
          .join(' ')} Z`
      : ''
  const stopOnRight = foldAt !== null && x(foldAt) < L + STOP_LABEL_W
  const minutes = Math.round(span / 60)
  const read = series.length ? series : (guess ?? [])

  const onMove = (event: React.PointerEvent<HTMLDivElement>) => {
    const box = event.currentTarget.getBoundingClientRect()
    const xv = ((event.clientX - box.left) / box.width) * W
    const point = xv < L - 8 || xv > W - R + 8 ? null : nearest(read, ((xv - L) / (W - L - R)) * span)
    setHover(point ? { at: point[0], celsius: point[1], predicted: !series.length } : null)
  }

  return (
    <div className="mwrap" onPointerMove={onMove} onPointerLeave={() => setHover(null)}>
      <svg
        className="mchart"
        viewBox={`0 0 ${W} ${H}`}
        width="100%"
        role="img"
        aria-label={label ?? `${name} temperature during heat calibration. It warms to ${stopAt} degrees, then the arm rests and cools.`}
      >
        <defs>
          <linearGradient id={gradient} gradientUnits="userSpaceOnUse" x1="0" y1={y(LINE_FROM_C)} x2="0" y2={y(60)}>
            {lineStops().map((stop) => (
              <stop key={stop.offset} offset={stop.offset} stopColor={stop.color} />
            ))}
          </linearGradient>
        </defs>
        {passed &&
          fitSpans.map(([from, to], index) => (
            <g key={from}>
              <rect x={x(from)} y={T} width={Math.max(1, x(to) - x(from))} height={H - T - B} fill="#F3EFE8" />
              {index === fitSpans.length - 1 && (
                <text x={x(from) + 4} y={H - B - 6} className="ax">
                  Used to fit
                </text>
              )}
            </g>
          ))}
        {[30, 45, 60].map((c) => (
          <g key={c}>
            <line x1={L} x2={W - R} y1={y(c)} y2={y(c)} stroke="#EFEAE2" />
            <text x={L - 5} y={y(c) + 4} textAnchor="end" className="ax">
              {c} °C
            </text>
          </g>
        ))}
        <text x={L} y={H - 5} textAnchor="start" className="ax">
          0
        </text>
        <text x={(L + W - R) / 2} y={H - 5} textAnchor="middle" className="ax">
          {Math.round(minutes / 2)}
        </text>
        <text x={W - R} y={H - 5} textAnchor="end" className="ax">
          {minutes} min
        </text>
        <line x1={L} x2={W - R} y1={y(stopAt)} y2={y(stopAt)} stroke={STOP_RED} strokeWidth="1.5" strokeDasharray="4 3" />
        <text x={stopOnRight ? W - R - 4 : L + 4} y={y(stopAt) - 5} textAnchor={stopOnRight ? 'end' : 'start'} className="ax">
          Stops at {stopAt} °C
        </text>
        {foldAt !== null && (
          <g>
            <line x1={x(foldAt)} x2={x(foldAt)} y1={T} y2={H - B} stroke="#D9D3C9" />
            <text x={x(foldAt) + 5} y={T + 12} className="ax">
              Fold and cool
            </text>
          </g>
        )}
        {ribbon && <path d={ribbon} fill={BAND_FILL} fillOpacity="0.35" stroke="none" />}
        {series.length > 0 && <path d={path(series)} fill="none" stroke={`url(#${gradient})`} strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />}
        {guess && <path d={path(guess)} fill="none" stroke={`url(#${gradient})`} strokeWidth="1.8" strokeDasharray="5 4" />}
      </svg>
      {last && <span className="mdot" style={{ left: pct(x(last[0]), W), top: pct(y(last[1]), H), background: heatColor(last[1]) }} />}
      {hover && (
        <>
          <span className="gx" style={{ left: pct(x(hover.at), W) }} />
          <span className="gxd" style={{ left: pct(x(hover.at), W), top: pct(y(hover.celsius), H), background: heatColor(hover.celsius) }} />
          <span className={x(hover.at) > TIP_FLIP_X ? 'gtip l' : 'gtip r'} style={{ left: pct(x(hover.at), W) }}>
            {graphTip(hover.at, name, hover.celsius, hover.predicted)}
          </span>
        </>
      )}
    </div>
  )
}
