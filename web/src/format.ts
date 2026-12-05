export function clock(seconds: number): string {
  const whole = Math.max(0, Math.floor(seconds))
  return `${String(Math.floor(whole / 60)).padStart(2, '0')}:${String(whole % 60).padStart(2, '0')}`
}

export function plural(count: number, one: string, many: string): string {
  return `${count.toLocaleString('en-US')} ${count === 1 ? one : many}`
}

export function joinClasses(...parts: (string | false | null | undefined)[]): string {
  return parts.filter(Boolean).join(' ')
}

export function span(minutes: number, full = false): string {
  if (minutes === 60) return full ? 'the full hour' : 'the hour'
  return minutes % 60 === 0 ? `all ${minutes / 60} hours` : `all ${minutes} minutes`
}

export function stretch(minutes: number): string {
  if (minutes === 60) return 'the hour'
  return minutes % 60 === 0 ? `${minutes / 60} hours` : `${minutes} minutes`
}

export function serverPlace(host: 'mac' | 'cloud'): string {
  return host === 'mac' ? 'this Mac' : 'the Qurie server'
}

export function learnPlace(host: 'mac' | 'cloud', where: 'mac' | 'gpu'): string {
  return where === 'gpu' ? 'a cloud GPU' : serverPlace(host)
}

export function minutesLeft(learn: { of: number; iteration: number; per_iteration_s: number }): number | null {
  return learn.of && learn.iteration ? Math.max(1, Math.round(((learn.of - learn.iteration) * learn.per_iteration_s * 1.6) / 60)) : null
}

export function secondsLeft(armSeconds: number, speed: number): number {
  return Math.max(1, Math.ceil(armSeconds / speed))
}

export function sentence(text: string): string {
  const trimmed = text.trim()
  if (!trimmed) return ''
  const head = trimmed[0].toUpperCase() + trimmed.slice(1)
  return /[.!?]$/.test(head) ? head : `${head}.`
}
