import { useEffect, useState } from 'react'
import { getHealth, type Health } from './api'

type Load = { state: 'loading' } | { state: 'ready'; health: Health } | { state: 'down' }

function StatusRow({ label, ok }: { label: string; ok: boolean }) {
  return (
    <li>
      <span className={ok ? 'dot ok' : 'dot'} aria-hidden="true" />
      {label}
      <span className="muted">{ok ? 'ready' : 'not built yet'}</span>
    </li>
  )
}

export default function App() {
  const [load, setLoad] = useState<Load>({ state: 'loading' })

  useEffect(() => {
    const ctl = new AbortController()
    getHealth(ctl.signal)
      .then((health) => setLoad({ state: 'ready', health }))
      .catch(() => {
        if (!ctl.signal.aborted) setLoad({ state: 'down' })
      })
    return () => ctl.abort()
  }, [])

  return (
    <div className="page">
      <header>
        <h1>Open-problem oracle</h1>
        <p className="muted">Retrieval and forecasts for open mathematical problems.</p>
      </header>
      <main>
        <section className="card">
          <h2>System</h2>
          {load.state === 'loading' && <p className="muted">Checking the API…</p>}
          {load.state === 'down' && (
            <p>
              The API is not reachable. Start it with <code>uv run opo serve</code>.
            </p>
          )}
          {load.state === 'ready' && (
            <ul className="status">
              <StatusRow label="API" ok={load.health.status === 'ok'} />
              <StatusRow label="Warehouse" ok={load.health.warehouse} />
              <StatusRow label="Search index" ok={load.health.index} />
            </ul>
          )}
        </section>
      </main>
      <footer className="muted">{load.state === 'ready' ? `v${load.health.version}` : ''}</footer>
    </div>
  )
}
