import { useEffect, useState } from 'react'
import { ApiError } from './api'

export type Loaded<T> =
  | { state: 'loading' }
  | { state: 'ready'; data: T }
  | { state: 'error'; message: string; status: number | null }

/** Run a fetch whenever its key changes; an outdated request is aborted and its answer ignored. */
export function useLoad<T>(key: string, load: (signal: AbortSignal) => Promise<T>): Loaded<T> {
  const [result, setResult] = useState<{ key: string; value: Loaded<T> }>({
    key,
    value: { state: 'loading' },
  })

  useEffect(() => {
    const ctl = new AbortController()
    load(ctl.signal)
      .then((data) => setResult({ key, value: { state: 'ready', data } }))
      .catch((e: unknown) => {
        if (ctl.signal.aborted) return
        const status = e instanceof ApiError ? e.status : null
        const message = e instanceof Error ? e.message : 'Request failed'
        setResult({ key, value: { state: 'error', message, status } })
      })
    return () => ctl.abort()
    // The key stands for everything the loader depends on.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key])

  return result.key === key ? result.value : { state: 'loading' }
}

export function useDebounced<T>(value: T, ms: number): T {
  const [held, setHeld] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setHeld(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return held
}
