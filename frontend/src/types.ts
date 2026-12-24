// 對映後端 Pydantic / Store 回傳。檢索結果欄位是 Store 動態拼裝的 metadata,
// 以寬鬆但具名的介面表達,可選欄位用 ?。

export interface Paper {
  conf: string
  id: string | number
  title: string
  title_zh?: string
  venue: string
  type: string
  topic: string
  category?: string
  subcategory?: string
  insight?: string
  abstract?: string
  note_path?: string
  url?: string
  pdf_url?: string
  code_url?: string
  path?: string
  llm_related?: string
  tech_tags?: string[]
  benchmarks?: string[]
  score?: number | string
  lex_hits?: number
}

export interface RouteInfo {
  route: string
  query_en: string
  keywords: string[]
  confs: string[]
  types: string[]
  llm_only: boolean
}

export interface AskFigure {
  name: string
  url: string
  paper_index: number
  paper_title: string
  conf: string
  pid: string
  caption: string
}

export interface AskResponse {
  pdf?: { key: string; pages: number[] } | null
  answer: string
  sources: Paper[]
  route: string
  keywords?: string[]
  total?: number
  tree_paths?: string[]
  concept_names?: string[]
  mode?: string
  model?: string | null
  edges_used?: number
  topics_used?: string[]
  embed_warning?: string | null
  figures?: AskFigure[]
}

export interface SearchResponse {
  results: Paper[]
  route: RouteInfo
}

export interface FacetValue {
  v: string
  n: number
}

export interface SubFacetValue {
  v: string
  label: string
  n: number
}

export interface Facets {
  benchmarks: FacetValue[]
  confs: FacetValue[]
  types: FacetValue[]
  topics: FacetValue[]
  subtopics_by_topic?: Record<string, SubFacetValue[]>
  tech_tags: FacetValue[]
  total: number
  matched?: number
  llm: number
  noted: number
  note_status: { noted: number; insight: number; abstract: number }
}

export interface BrowseResponse {
  total: number
  offset: number
  limit: number
  results: Paper[]
}

export interface BrowseParams {
  confs?: string[]
  types?: string[]
  topics?: string[]
  subtopics?: string[]
  tech_tags?: string[]
  benchmarks?: string[]
  llm_only?: boolean
  note_only?: boolean
  note_status?: string
  kw?: string
  sort?: string
  offset?: number
  limit?: number
}

export interface Stats {
  total: number
  by_conf: Record<string, number>
  by_type: Record<string, number>
  by_topic: Record<string, Record<string, number>>
  llm_related: number
  with_note: number
}

// 研究地圖點:[x,y,conf,type,topic,title,id,has_note]
export type MapPoint = [
  number, number, string, string, string, string, string | number, number,
  string?, string?,
]

export interface TreeNode {
  id: string
  name: string
  count: number
  note_count?: number
  kind?: 'category' | 'subcategory'
  category?: string
  subcategory?: string
  children?: TreeNode[]
}

export interface ConceptSummary {
  node_id: string
  name: string
  path: string
  size: number
  key_insight: string
}

export interface PaperDetail extends Paper {
  related?: {
    conf: string
    id: string | number
    title: string
    title_zh?: string
    venue: string
    type: string
    score: number
    note: boolean
  }[]
  note_md?: string
  /** 這篇抽出來、但筆記正文沒引用的圖檔(總覽圖卡在前);前端補顯示 */
  note_figs?: string[]
}

// ── 會議管理 ──
export type VenueKind = 'virtual' | 'anthology' | 'aaai'
export type StepStatus = 'pending' | 'running' | 'done' | 'partial' | 'failed' | 'skipped'
export type JobStatus = 'queued' | 'running' | 'done' | 'partial' | 'failed' | 'cancelled'

export interface JobStep {
  key: string
  label: string
  status: StepStatus
  started: string | null
  ended: string | null
}

export interface NoteProgress {
  stage: 'prepare' | 'extract' | 'figures' | 'compose' | 'relate' | 'save'
  figures_done: number
  figures_total: number
  gcc_jobs: Array<{
    id: string
    status: string
    percent: number
    phase: string | null
    node_id: string | null
  }>
}

export interface BatchConference {
  key: string
  label: string
  total: number
  pending: number
  pending_ai: number
}

export interface ConferenceScope {
  ai_only: boolean
  paper_type: string
  topic: string
  tech_tags: string[]
}

export interface BatchSettings {
  size: number
  paused: boolean
}

export interface StandaloneBatch {
  id: string
  picks: string
  size: number | null
  paused: boolean
  progress: { total: number; completed: number } | null
}

export interface BatchProgress {
  total: number
  completed: number
  failed: number
  running: number
  waiting_for_network: boolean
}

export interface GccJob {
  id: string
  title: string
  operation: string
  model: string
  source: string
  status: 'running' | 'queued'
  node: string | null
  phase: string | null
  chunks: number | null
  progress: number | null
  created: string
}

export interface Job {
  id: string
  venue: string
  label: string
  kind?: string
  paper?: string
  question?: string
  result_topic_id?: string | null
  result_paper?: { conf: string; id: string; title: string; note_path: string }
  source_url?: string
  status: JobStatus
  created: string
  started: string | null
  ended: string | null
  error: string
  resumed: boolean
  note_progress?: NoteProgress
  models?: { chat: string; vision: string }
  batch?: BatchSettings
  batch_conference?: {
    key: string; label: string; ai_only: boolean; limit: number | null
    paper_type?: string; topic?: string; tech_tags?: string[]
  }
  batch_progress?: BatchProgress
  cancel_requested?: boolean
  steps: JobStep[]
  log?: string[]
}

export interface Venue {
  key: string
  label: string
  managed: boolean
  status: 'ready' | 'importing' | 'failed' | 'cancelled' | 'pending' | 'done'
  kind: VenueKind | null
  year: number | null
  source: string
  root: string
  papers: number
  llm: number
  noted: number
  job: Job | null
}

export interface VenuePreset {
  key: string
  label: string
  kind: VenueKind
  year: number
  venue: string
  volume: number | null
  taxonomy: string
}

export interface VenuesResponse {
  venues: Venue[]
  presets: VenuePreset[]
  taxonomies: Record<string, string[]>
  active: Job | null
  data_dir: string
}

export interface ProbeInput {
  kind: VenueKind
  year: number
  site?: string
  slug?: string
  venue?: string
  volume?: number | null
}

export interface ProbeResult {
  ok: boolean
  url?: string
  error?: string
  count?: number | null
  with_topic?: number
  with_abstract?: number | null
  types?: Record<string, number>
  volumes?: number
  issues?: number
  samples?: string[]
}

export interface VenueInput extends ProbeInput {
  key: string
  label: string
  root?: string
  taxonomy: string[]
  start?: boolean
}

// ── 會議時程 ──
export type MilestoneKind = 'abstract' | 'paper' | 'rebuttal' | 'decision'

export interface Milestone {
  kind: MilestoneKind
  at: string | null // UTC ISO；null 表示待公布
  round: number
  comment: string
}

export interface CalConf {
  id: string
  name: string
  full: string
  group: string
  rank: { ccf: string; core: string }
  year: number
  link: string
  place: string
  date_text: string
  start: string | null
  end: string | null
  timezone: string
  milestones: Milestone[]
  library: string | null
}

export interface CalendarResponse {
  conferences: CalConf[]
  groups: Record<string, string>
  source: string
  fetched: string
  stale: boolean
}

// ── 共享收藏 ──
export type ReadStatus = 'todo' | 'reading' | 'done'

export interface LibraryItem {
  digest_url?: string
  digest_cover?: string
  digest_kind?: string
  digest_note?: boolean
  key: string
  conf: string
  id: string
  title: string
  title_zh?: string
  venue: string
  type: string
  topic: string
  category?: string
  subcategory?: string
  insight: string
  llm_related: string
  has_note: boolean
  missing: boolean
  saved: boolean
  status: ReadStatus
  tags: string[]
  collections: string[]
  note: string
  created: string
  updated: string
}

export interface LibraryCollection { id: string; name: string; count: number }

export interface LibraryResponse {
  items: LibraryItem[]
  read_keys: string[]
  collections: LibraryCollection[]
  tags: { name: string; count: number }[]
}

export interface LibraryPatch {
  status?: ReadStatus
  tags?: string[]
  collections?: string[]
  note?: string
}

// ── 四層筆記融合 (Synthesis v2) 與權威概念 ──
export interface UserNote {
  id: string
  text: string
  relation_id?: string | null
  created_at: string
}

export interface FusionCandidate {
  id: string
  conf: string
  pid: string
  title: string
  title_zh: string
  venue: string
  topic: string
  tech_tags: string[]
  benchmarks: string[]
  note_version: string
  has_claims: boolean
  excerpt: string
}

export interface FusionReadinessItem extends FusionCandidate {
  ready: boolean
  note_job: { id: string; status: JobStatus; error: string; cancel_requested?: boolean } | null
}

export interface FusionReadiness {
  items: FusionReadinessItem[]
  not_found: string[]
  ready: number
  missing: number
}

export interface FusionClaim {
  id: string
  source_id?: string
  source_title?: string
  claim: string
  conditions: {
    model?: string
    dataset?: string
    task?: string
    budget_or_setting?: string
  }
  evidence_type: 'experiment' | 'ablation' | 'theory' | 'observation' | 'speculation' | string
  metric_or_number: string
  location: { section?: string; quote?: string }
  facets?: {
    problem?: string
    method_family?: string
    task?: string
    models?: string[]
    benchmarks?: string[]
  }
  verified: boolean
  concept_ids?: string[]
  /** 已定位過的原文頁碼（/api/writing/locate-claims） */
  pdf?: { page: number; url: string }
}

export interface MatrixDimension {
  key: string
  label: string
  description: string
}

export interface MatrixRow {
  source_type: string
  source_id: string
  source_title: string
  stem: string
  cells: Record<string, string>
  location_hint: string
}

export interface SynthesisMatrix {
  dimensions: MatrixDimension[]
  rows: MatrixRow[]
}

export type RelationKind =
  | 'consensus'
  | 'complementary'
  | 'condition_diff'
  | 'conflict'
  | 'terminology_diff'
  | 'gap'

export interface SynthesisRelation {
  id: string
  kind: RelationKind
  title: string
  plain_takeaway?: string
  so_what?: string
  summary: string
  source_ids: string[]
  claim_ids: string[]
  conditions_compared: string
  user_notes: UserNote[]
}

export interface SynthesisDecisionRule {
  when: string
  do: string
  why: string
  source_ids: string[]
}

export type HypothesisStatus = 'open' | 'testing' | 'confirmed' | 'refuted'

export interface SynthesisHypothesis {
  hypothesis: string
  next_experiment: string
  basis_sources: string[]
  status?: HypothesisStatus
  result_note?: string
  updated_at?: string
}

export interface SynthesisInsightBlock {
  summary: string
  decision_rules?: SynthesisDecisionRule[]
  current_understanding: { text: string; source_ids: string[] }[]
  inferences: { text: string; basis_sources: string[]; confidence: 'high' | 'medium' }[]
  hypotheses: SynthesisHypothesis[]
  reading_order: { source_id: string; why: string }[]
}

export interface PaperSectionItem {
  id: string
  title: string
  body: string
}

export interface PaperSectionsResponse {
  id: string
  conf: string
  pid: string
  title: string
  title_zh: string
  venue: string
  sections: PaperSectionItem[]
}

export interface SynthesisRevision {
  revision: number
  created_at: string
  paper_count: number
  added_papers: string[]
  change_summary: string
  belief_shift: string
}

export interface SynthesisConceptRef {
  slug: string
  canonical_zh: string
  canonical_en: string
  plain_summary?: string
  scope_note: string
  aliases: string[]
  source_count: number
  angles: { source_id: string; angle: string; location: string; note: string }[]
}

export interface ConceptPeer {
  slug: string
  canonical_zh: string
  canonical_en: string
}

export interface ConceptPageSummary {
  slug: string
  canonical_zh: string
  canonical_en: string
  aliases: string[]
  plain_summary?: string
  why_it_matters?: string
  scope_note: string
  definition: string
  broader_slugs: string[]
  narrower_slugs: string[]
  related_slugs: string[]
  source_count: number
  synthesis_count: number
  angle_count: number
  revision: number
  updated_at?: string
}

export interface ConceptRelativeIndexEntry {
  source_type?: string
  source_id: string
  source_title?: string
  source_stem?: string
  angle: string
  domain_path: string
  location: string
  note: string
  paper?: {
    id: string
    conf: string
    pid: string
    title: string
    title_zh: string
    venue: string
  } | null
}

export interface ConceptPageDetail {
  slug: string
  canonical_zh: string
  canonical_en: string
  aliases: string[]
  plain_summary?: string
  why_it_matters?: string
  concrete_example?: string
  scope_note: string
  definition: string
  mechanism: string
  broader: ConceptPeer[]
  narrower: ConceptPeer[]
  related: ConceptPeer[]
  domain_tags: string[]
  relative_index: ConceptRelativeIndexEntry[]
  failure_modes: string[]
  open_questions: string[]
  claims: FusionClaim[]
  syntheses: { id: string; name: string; question: string; paper_count: number }[]
  user_notes: UserNote[]
  revision: number
  md: string
  updated_at?: string
}

export interface LintProblem {
  kind: string
  target: string
  message: string
}

export interface LintReport {
  checked_syntheses: number
  checked_concepts: number
  checked_claims: number
  problems: LintProblem[]
  ok: boolean
}
