export type Health = { status: string; version: string; warehouse: boolean; index: boolean }

export type Facet = { name: string | null; n: number }
export type Facets = { sources: Facet[]; kinds: Facet[]; fields: Facet[] }

export type ProblemRow = {
  id: string
  title: string | null
  source: string | null
  kind: string | null
  fields: string[] | null
  excerpt: string | null
  has_target: boolean
  solved_at: string | null
  outcome: string | null
  steps: number
  open_steps: number
  pulls: number
  last_event_at: string | null
  chance: number | null
}
export type ProblemPage = { total: number; items: ProblemRow[] }

export type Solve = {
  pr: number | null
  handle: string | null
  agent: string | null
  model: string | null
  polarity: string | null
  solved_at: string | null
  outcome: string | null
}
export type Review = {
  verdict: string
  reviewer: string
  reviewed_on: string | null
  reason: string | null
  evidence: string[]
}
export type Reduction = {
  id: string
  idx: number | null
  strategy: string | null
  credit: string | null
  n_hypotheses: number
  n_solved: number
  merged_at: string | null
}
export type Pull = {
  number: number
  title: string
  state: string
  author: string | null
  created_at: string | null
  merged_at: string | null
  closed_at: string | null
  model_family: string | null
}
export type NodeDetail = {
  id: string
  kind: 'problem' | 'step'
  root: string
  reduction: string | null
  target: string | null
  depth: number
  claim: string | null
  created_at: string | null
  created_basis: string | null
  target_at: string | null
  target_basis: string | null
  solved_at: string | null
  solved_pr: number | null
  title: string | null
  source: string | null
  catalogue_kind: string | null
  fields: string[] | null
  statement: string | null
  ref: string | null
  prize: string | null
  context: string | null
  module_doc: string | null
  claim_doc: string | null
  stated_by: string | null
  role: string | null
  k: number | null
  solves: Solve[]
  reviews: Review[]
  reductions: Reduction[]
  pulls: Pull[]
  proof: { polarity: string | null; credit: string | null; lines: number; tactics: string } | null
  source_record: SourceRecord | null
}
export type SourceRecord = { solved: number; reviewed: number; new: number; known: number; misstated: number }
export type TreeNode = {
  id: string
  kind: 'problem' | 'step'
  target: string | null
  reduction: string | null
  depth: number
  claim: string | null
  created_at: string | null
  solved_at: string | null
  role: string | null
  k: number | null
  below?: number
  open_below?: number
  chance?: number | null
}
export type Tree = { root: string; total?: number; partial?: boolean; nodes: TreeNode[] }

export type Track = { low: number; high: number; n: number; solved: number }
export type Forecast = {
  node: string
  landmark: string
  made_at: string
  live: boolean
  hours_open: number | null
  horizons: { days: number; chance: number; track: Track | null }[]
  systems: { system: string; name: string; share: number; chance: number }[]
  focus: { names: string[]; share: number; horizons: { days: number; chance: number }[] } | null
  finish: {
    system: string
    name: string
    chance: number
    focus: boolean
    if_attempted: number | null
    own_log: boolean
  }[]
  attempt_log: AttemptRate | null
}
export type AttemptRate = {
  attempts: number
  submitted: number
  solved: number
  rate: number
  low: number
  high: number
}
export type NodeFacts = {
  id: string
  kind: 'problem' | 'step'
  root: string
  title: string | null
  source: string | null
  role: string | null
  target_at: string | null
  solved_at: string | null
  outcome: string | null
  chance: number | null
}
export type SearchHit = NodeFacts & { excerpt: string; score: number; ranks: Record<string, number> }
export type SearchResponse = { relation: string; reranked: boolean; results: SearchHit[] }
export type SimilarItem = NodeFacts & { similarity: number }
export type TriageItem = NodeFacts & { target: string; closes_problem: boolean; hypotheses: number }
export type TriagePage = { total: number; items: TriageItem[] }
export type Evidence = {
  node: string
  lemmas: { name: string; proofs: number; of: number }[]
  strategies: (NodeFacts & { similarity: number; text: string; hypotheses?: number })[]
  reviews: (NodeFacts & { similarity: number; text: string; verdict?: string; reviewer?: string })[]
}
export type ScoreBin = { low: number; high: number; n: number; forecast: number; solved: number }
export type ScoreDay = { landmark: string; live: boolean; n: number; solved: number; forecast: number }
export type ScoreHorizon = {
  n: number
  solved: number
  forecast: number
  auc: number
  brier: number
  brier_skill: number | null
  calibration_error: number
  days: ScoreDay[]
  bins: ScoreBin[]
  ages: { age: string; n: number; solved: number; forecast: number }[]
}
export type ScoreSystem = {
  system: string
  name: string
  horizon_days: number
  n: number
  delivered: number
  forecast: number
  auc: number
}
export type FocusHorizon = {
  n: number
  delivered: number
  forecast: number
  auc: number
  calibration_error: number
  bins: ScoreBin[]
  days: { landmark: string; n: number; delivered: number; forecast: number }[]
}
export type FocusScore = { systems: string[]; names: string[]; horizons: Record<string, FocusHorizon> }
export type SystemProfile = {
  system: string
  name: string
  proofs: number
  last_week: number
  problems: number
  steps: number
  long_open: number
  after_failures: number
  reviewed: number
  new: number
  known: number
  misstated: number
}
export type FinishScore = {
  n: number
  solved: number
  forecast: number
  auc: number
  brier: number
  calibration_error: number
  window_days: number
  days: number
  brier_of_system_averages: number
  auc_of_system_averages: number
  bins: ScoreBin[]
  systems: { system: string; name: string; starts: number; finished: number; forecast: number }[]
}
export type Scoreboard = {
  attempts?: { all: AttemptRate; systems: Record<string, AttemptRate> } | Record<string, never>
  finish?: FinishScore | Record<string, never>
  neighbour_evidence?: boolean
  focus?: FocusScore | null
  profiles?: SystemProfile[]
  known_until?: string
  made_at?: string
  latest: string | null
  live_days: number
  replayed_days: number
  ledger_problems: string[]
  horizons: Record<string, ScoreHorizon>
  systems: ScoreSystem[]
}
export type NodeEvent = { happened_at: string; type: string; pr: number | null; detail: string | null }
export type Status = {
  sources: Record<string, string>
  nodes: { kind: string; total: number; with_target: number; solved: number; open: number }[]
  last_event_at: string | null
}

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

export async function getJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  const res = await fetch(path, { signal, headers: { Accept: 'application/json' } })
  if (!res.ok) {
    let detail = res.statusText
    try {
      const body = await res.json()
      if (typeof body?.detail === 'string') detail = body.detail
    } catch {
      // the body was not JSON; keep the status text
    }
    throw new ApiError(res.status, detail)
  }
  return (await res.json()) as T
}

const enc = (id: string) => id.split('/').map(encodeURIComponent).join('/')

export type ProblemQuery = {
  q?: string
  state?: string
  source?: string
  field?: string
  kind?: string
  sort?: string
  limit?: number
  offset?: number
}

export function problemsUrl(query: ProblemQuery): string {
  const params = new URLSearchParams()
  for (const [key, value] of Object.entries(query)) {
    if (value !== undefined && value !== '' && value !== null) params.set(key, String(value))
  }
  return `/api/problems?${params}`
}

export const api = {
  health: (s?: AbortSignal) => getJson<Health>('/api/health', s),
  status: (s?: AbortSignal) => getJson<Status>('/api/status', s),
  facets: (s?: AbortSignal) => getJson<Facets>('/api/facets', s),
  problems: (q: ProblemQuery, s?: AbortSignal) => getJson<ProblemPage>(problemsUrl(q), s),
  node: (id: string, s?: AbortSignal) => getJson<NodeDetail>(`/api/nodes/${enc(id)}`, s),
  tree: (id: string, s?: AbortSignal) => getJson<Tree>(`/api/nodes/${enc(id)}/tree`, s),
  forecast: (id: string, s?: AbortSignal) => getJson<Forecast>(`/api/forecasts/${enc(id)}`, s),
  scoreboard: (s?: AbortSignal) => getJson<Scoreboard>('/api/scoreboard', s),
  evidence: (id: string, s?: AbortSignal) => getJson<Evidence>(`/api/nodes/${enc(id)}/evidence`, s),
  triage: (closes: string, sort: string, offset: number, s?: AbortSignal) =>
    getJson<TriagePage>(`/api/triage?${new URLSearchParams({ closes, sort, offset: String(offset), limit: '30' })}`, s),
  similar: (id: string, s?: AbortSignal) =>
    getJson<{ node: string; items: SimilarItem[] }>(`/api/nodes/${enc(id)}/similar`, s),
  search: (q: string, relation: string, rerank: boolean, s?: AbortSignal) =>
    getJson<SearchResponse>(
      `/api/search?${new URLSearchParams({ q, relation, rerank: String(rerank), limit: '20' })}`,
      s,
    ),
  events: (id: string, s?: AbortSignal) =>
    getJson<{ node: string; events: NodeEvent[] }>(`/api/nodes/${enc(id)}/events`, s),
}
