const DAY = 86_400_000

export function shortDate(iso: string | null | undefined): string {
  if (!iso) return ''
  const d = new Date(iso)
  return d.toLocaleDateString(undefined, { day: 'numeric', month: 'short', timeZone: 'UTC' })
}

export function dateTime(iso: string | null | undefined): string {
  if (!iso) return ''
  const d = new Date(iso)
  const date = d.toLocaleDateString(undefined, { day: 'numeric', month: 'short', timeZone: 'UTC' })
  const time = d.toLocaleTimeString(undefined, {
    hour: '2-digit',
    minute: '2-digit',
    hour12: false,
    timeZone: 'UTC',
  })
  return `${date}, ${time} UTC`
}

export function ago(iso: string | null | undefined, now: Date = new Date()): string {
  if (!iso) return ''
  const ms = now.getTime() - new Date(iso).getTime()
  if (ms < 0) return shortDate(iso)
  if (ms < 3_600_000) return `${Math.max(1, Math.round(ms / 60_000))} min ago`
  if (ms < DAY) return `${Math.round(ms / 3_600_000)} h ago`
  if (ms < 30 * DAY) return `${Math.round(ms / DAY)} d ago`
  return shortDate(iso)
}

export function duration(fromIso: string, toIso: string): string {
  const ms = new Date(toIso).getTime() - new Date(fromIso).getTime()
  if (ms < 3_600_000) return `${Math.max(1, Math.round(ms / 60_000))} min`
  if (ms < 2 * DAY) return `${Math.round(ms / 3_600_000)} h`
  return `${Math.round(ms / DAY)} days`
}

export const count = (n: number) => n.toLocaleString('en-US')

/** A probability as a percentage: one decimal below ten percent, none above, never a false zero or a false certainty. */
export function percent(p: number): string {
  const v = 100 * p
  if (v > 0 && v < 0.1) return '<0.1%'
  if (v >= 99.5) return '>99%'
  return v < 10 ? `${v.toFixed(1)}%` : `${Math.round(v)}%`
}

/** The part of a node id after its root: "R1.H2.R1.H1". */
export function tail(id: string, root: string): string {
  return id.startsWith(root + '.') ? id.slice(root.length + 1) : id
}

export type State = 'solved' | 'open' | 'no_target'

export function stateOf(node: { solved_at: string | null; has_target?: boolean; target_at?: string | null }): State {
  if (node.solved_at) return 'solved'
  const hasTarget = node.has_target ?? Boolean(node.target_at)
  return hasTarget ? 'open' : 'no_target'
}

export const STATE_LABEL: Record<State, string> = {
  solved: 'Solved',
  open: 'Open',
  no_target: 'No formal target',
}

export const OUTCOME_LABEL: Record<string, string> = {
  open: 'New result, confirmed',
  pending: 'Proof accepted, statement under review',
  misstated: 'Formal statement mis-stated',
  known: 'Already known',
  step: 'Reduction step',
  warmup: 'Warm-up',
}

/** "A", "A or B", "A, B or C". */
export function anyOf(names: string[]): string {
  if (names.length <= 1) return names[0] ?? ''
  return `${names.slice(0, -1).join(', ')} or ${names[names.length - 1]}`
}

/** The name a node goes by in a list: the problem's title, with the step's place in the tree after it. */
export function nodeName(n: { id: string; root: string; kind: string; title: string | null }): string {
  const base = n.title || n.root
  return n.kind === 'step' ? `${base} · ${tail(n.id, n.root)}` : base
}
