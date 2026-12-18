export type Health = {
  status: string
  version: string
  warehouse: boolean
  index: boolean
}

export async function getJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  const res = await fetch(path, { signal, headers: { Accept: 'application/json' } })
  if (!res.ok) throw new Error(`${path}: ${res.status}`)
  return (await res.json()) as T
}

export const getHealth = (signal?: AbortSignal) => getJson<Health>('/api/health', signal)
