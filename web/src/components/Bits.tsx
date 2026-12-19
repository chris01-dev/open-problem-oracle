import type { ReactNode } from 'react'
import { OUTCOME_LABEL, STATE_LABEL, type State } from '../format'
import type { Loaded } from '../hooks'

export function StateChip({ state }: { state: State }) {
  return <span className={`chip chip-${state}`}>{STATE_LABEL[state]}</span>
}

export function OutcomeChip({ outcome }: { outcome: string | null | undefined }) {
  if (!outcome || outcome === 'step') return null
  return <span className={`chip outcome-${outcome}`}>{OUTCOME_LABEL[outcome] ?? outcome}</span>
}

export function Meter({ done, total, label }: { done: number; total: number; label?: string }) {
  const pct = total > 0 ? Math.round((100 * done) / total) : 0
  return (
    <span className="meter" title={label ?? `${done} of ${total}`}>
      <span className="meter-track">
        <span className="meter-fill" style={{ width: `${pct}%` }} />
      </span>
      <span className="meter-text">
        {done}/{total}
      </span>
    </span>
  )
}

export function Lean({ code, wrap = true }: { code: string; wrap?: boolean }) {
  return (
    <pre className={wrap ? 'lean wrap' : 'lean'}>
      <code>{code}</code>
    </pre>
  )
}

export function Section({ title, aside, children }: { title: string; aside?: ReactNode; children: ReactNode }) {
  return (
    <section className="section">
      <header className="section-head">
        <h2>{title}</h2>
        {aside && <div className="section-aside">{aside}</div>}
      </header>
      {children}
    </section>
  )
}

/** Render a loaded value, or say plainly that it is loading or why it failed. */
export function Async<T>({ value, children }: { value: Loaded<T>; children: (data: T) => ReactNode }) {
  if (value.state === 'loading') return <p className="muted pad">Loading…</p>
  if (value.state === 'error')
    return (
      <div className="notice" role="alert">
        <strong>{value.status === 503 ? 'Not ready' : 'Could not load this'}</strong>
        <span>{value.message}</span>
      </div>
    )
  return <>{children(value.data)}</>
}
