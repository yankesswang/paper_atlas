import axios from 'axios'
import type {
  AskResponse, BrowseParams, BrowseResponse, ConceptSummary, Facets,
  MapPoint, PaperDetail, SearchResponse, Stats, TreeNode, Paper,
  BatchConference, BatchSettings, ConferenceScope, FacetValue, GccJob, Job, ProbeInput, StandaloneBatch, ProbeResult, VenueInput, VenuesResponse, CalendarResponse,
  LibraryResponse, LibraryItem, LibraryPatch, LibraryCollection,
  FusionCandidate, FusionClaim, FusionReadiness, SynthesisMatrix, SynthesisRelation,
  SynthesisInsightBlock, SynthesisRevision, SynthesisConceptRef,
  UserNote, ConceptPageSummary, ConceptPageDetail, LintReport,
  PaperSectionsResponse, SynthesisHypothesis, HypothesisStatus,
} from '../types'

// 相對路徑，經 Vite dev proxy 轉送到 FastAPI。
export const api = axios.create({ baseURL: '' })

export interface NotePreferenceRule { id: string; title: string; text: string; enabled: boolean }
export interface NotePreferenceSnapshot { rules: NotePreferenceRule[]; notes: string }
export interface NotePreferenceHistory {
  id: string; revision: number; at: string; reason: string;
  before: NotePreferenceSnapshot | null; after: NotePreferenceSnapshot
}
export interface NotePreferences extends NotePreferenceSnapshot {
  revision: number; updated: string; pipeline_applied: boolean; history: NotePreferenceHistory[]
}
export interface NoteChange {
  id: string; at: string; source: string; instruction: string; note_name: string;
  paper?: { conf: string; id: string }; backup_version: string; before_revision: string; after_revision: string; diff?: string
}
function noteSettingsHeaders() {
  try { return { 'X-Note-Edit-Key': sessionStorage.getItem('paperatlas_edit_key') || '' } }
  catch { return {} }
}
export async function getNotePreferences() {
  // Same-origin POST includes Origin, as required by the existing local-edit permission check.
  return (await api.post<NotePreferences>('/api/settings/note-preferences/read', {}, { headers: noteSettingsHeaders() })).data
}
export async function saveNotePreferences(body: NotePreferenceSnapshot & { revision: number; reason: string }) {
  return (await api.put<NotePreferences>('/api/settings/note-preferences', body, { headers: noteSettingsHeaders() })).data
}
export async function getNoteChanges(offset = 0) {
  return (await api.post<{ items: NoteChange[]; total: number; offset: number }>('/api/settings/note-preferences/changes', {},
    { params: { offset, limit: 20 }, headers: noteSettingsHeaders() })).data
}
export async function getNoteChange(id: string) {
  return (await api.post<NoteChange>('/api/settings/note-preferences/changes/' + encodeURIComponent(id), {},
    { headers: noteSettingsHeaders() })).data
}

export interface EmbeddingProfile {
  id: string
  label: string
  model: string
  api: string
  dim: number
  note: string
  indexed: number
  total: number
  ready: boolean
  online: boolean
  active: boolean
}
export interface EmbeddingReindexStatus {
  running: boolean
  profile?: string
  model?: string
  done?: number
  total?: number
  rate?: number
  error?: string | null
  started_at?: string
  finished_at?: string
  updated_at?: string
}
export interface EmbeddingSettings {
  active_id: string
  total_papers: number
  profiles: EmbeddingProfile[]
  reindex: EmbeddingReindexStatus
}
export async function getEmbeddingSettings() {
  const { data } = await api.get<EmbeddingSettings>('/api/settings/embeddings')
  return data
}
export async function switchEmbedding(activeId: string) {
  const { data } = await api.post<EmbeddingSettings>('/api/settings/embeddings', { active_id: activeId })
  return data
}
export async function startEmbeddingReindex(profileId: string, opts?: { force?: boolean; activateOnDone?: boolean }) {
  const { data } = await api.post<EmbeddingSettings>('/api/settings/embeddings/reindex', {
    profile_id: profileId,
    force: opts?.force ?? false,
    activate_on_done: opts?.activateOnDone ?? true,
  })
  return data
}

export interface AskModelOption {
  id: string; label: string; group: string
}
export async function getAskModels() {
  const { data } = await api.get<{ models: AskModelOption[]; default: string }>('/api/ask/models')
  return data
}

export interface ChatTurn {
  role: 'user' | 'assistant'
  content: string
}

export interface AskOpts {
  reasoning_effort?: 'off'
  note?: { conf: string; id: string }
  allow_note_edit?: boolean
  confs?: string[]
  types?: string[]
  categories?: string[]
  note_only?: boolean
  llm_only?: boolean
  topk?: number
  model?: string
  history?: ChatTurn[]
  conversation?: { chat: string; position: number; turn_id: string; replace?: string }
}

export type AskStreamEvent =
  | { type: 'status'; text: string }
  | ({ type: 'meta' } & Omit<AskResponse, 'answer'>)
  | { type: 'delta'; text: string }
  | { type: 'done' }
  | { type: 'error'; text: string }
  | { type: 'note_saved'; conf: string; id: string; revision: string; backup_version: string }

export async function ask(query: string, opts: AskOpts = {}) {
  const { data } = await api.post<AskResponse>('/api/ask', { query, ...opts })
  return data
}

export async function askStream(
  query: string,
  opts: AskOpts,
  onEvent: (ev: AskStreamEvent) => void,
  signal?: AbortSignal,
  chatKey?: string,
) {
  const base = (api.defaults.baseURL || '').replace(/\/$/, '')
  let editKey = ''
  if (opts.note && opts.allow_note_edit) {
    try { editKey = sessionStorage.getItem('paperatlas_edit_key') || '' } catch { /* Local editing can work without a key. */ }
  }
  const resp = await fetch(`${base}/api/ask/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream', ...(chatKey ? { 'X-Chat-Key': chatKey } : {}),
      ...(editKey ? { 'X-Note-Edit-Key': editKey } : {}) },
    body: JSON.stringify({ query, ...opts }),
    signal,
  })
  if (!resp.ok || !resp.body) {
    const txt = await resp.text().catch(() => '')
    throw new Error(txt || `伺服器回應 ${resp.status}`)
  }
  const reader = resp.body.getReader()
  const decoder = new TextDecoder()
  let buf = ''
  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buf += decoder.decode(value, { stream: true })
    const parts = buf.split('\n\n')
    buf = parts.pop() ?? ''
    for (const part of parts) {
      for (const line of part.split('\n')) {
        if (!line.startsWith('data:')) continue
        const body = line.slice(5).trim()
        if (!body) continue
        let event: AskStreamEvent
        try { event = JSON.parse(body) } catch { continue }
        onEvent(event)
      }
    }
  }
}

export async function search(query: string, opts: AskOpts = {}) {
  const { data } = await api.post<SearchResponse>('/api/search', { query, ...opts })
  return data
}

// browse 與 facets 共用的篩選參數(facets 帶入後,各選項計數會反映目前其他篩選條件)
function filterQuery(params: BrowseParams): Record<string, string> {
  const q: Record<string, string> = {}
  const csv = (a?: string[]) => (a && a.length ? a.join(',') : undefined)
  if (csv(params.confs)) q.confs = csv(params.confs)!
  if (csv(params.types)) q.types = csv(params.types)!
  if (csv(params.topics)) q.topics = csv(params.topics)!
  if (csv(params.subtopics)) q.subtopics = csv(params.subtopics)!
  if (csv(params.tech_tags)) q.tech_tags = csv(params.tech_tags)!
  if (csv(params.benchmarks)) q.benchmarks = csv(params.benchmarks)!
  if (params.llm_only) q.llm_only = 'true'
  if (params.note_only) q.note_only = 'true'
  if (params.note_status) q.note_status = params.note_status
  if (params.kw) q.kw = params.kw
  return q
}

export async function getFacets(params: BrowseParams = {}) {
  const { data } = await api.get<Facets>('/api/facets', { params: filterQuery(params) })
  return data
}

export async function browse(params: BrowseParams) {
  const q = filterQuery(params)
  q.sort = params.sort ?? 'conf'
  q.offset = String(params.offset ?? 0)
  q.limit = String(params.limit ?? 40)
  const { data } = await api.get<BrowseResponse>('/api/browse', { params: q })
  return data
}

export async function getStats() {
  const { data } = await api.get<Stats>('/api/stats')
  return data
}

export async function getMap() {
  const { data } = await api.get<{ points: MapPoint[] }>('/api/map')
  return data.points
}

export interface TreeResponse {
  tree: TreeNode[]
  venues: string[]
  total: number
  total_notes: number
}
export async function getTree() {
  const { data } = await api.get<TreeResponse>('/api/tree')
  return data
}

export async function getNode(id: string) {
  const { data } = await api.get<{ papers: Paper[] }>('/api/node', { params: { id } })
  return data.papers
}

export async function getConcepts() {
  const { data } = await api.get<{ concepts: ConceptSummary[] }>('/api/concepts')
  return data.concepts
}

export async function getPaper(conf: string, id: string | number) {
  const { data } = await api.get<PaperDetail>('/api/paper', {
    params: { conf, id: String(id) },
  })
  return data
}

// ── 共享收藏 ──
export async function getLibrary() {
  const { data } = await api.get<LibraryResponse>('/api/library')
  return data
}

export async function getPaperImport() {
  const { data } = await api.get<{ job: Job | null }>('/api/library/import')
  return data.job
}

export async function startPaperImport(url: string) {
  const { data } = await api.post<{ job: Job }>('/api/library/import', { url })
  return data.job
}

export async function saveLibraryItem(conf: string, id: string | number, patch: LibraryPatch, readOnly = false) {
  const { data } = await api.put<LibraryItem>('/api/library/item', patch, {
    params: { conf, id: String(id), read_only: readOnly || undefined },
  })
  return data
}

export async function removeLibraryItem(conf: string, id: string | number) {
  await api.delete('/api/library/item', { params: { conf, id: String(id) } })
}

export async function createCollection(name: string) {
  const { data } = await api.post<LibraryCollection>('/api/library/collections', { name })
  return data
}

export async function renameCollection(id: string, name: string) {
  await api.patch(`/api/library/collections/${encodeURIComponent(id)}`, { name })
}

export async function deleteCollection(id: string) {
  await api.delete(`/api/library/collections/${encodeURIComponent(id)}`)
}

export async function renameTag(oldName: string, newName: string) {
  await api.post('/api/library/tags/rename', { old: oldName, new: newName })
}

export async function deleteTag(name: string) {
  await api.delete('/api/library/tags', { params: { name } })
}

// ── 會議時程 ──
export async function getCalendar() {
  const { data } = await api.get<CalendarResponse>('/api/calendar')
  return data
}

// ── 會議管理 ──
export async function getVenues() {
  const { data } = await api.get<VenuesResponse>('/api/venues')
  return data
}

export async function probeVenue(body: ProbeInput) {
  const { data } = await api.post<ProbeResult>('/api/venues/probe', body)
  return data
}

export async function createVenue(body: VenueInput) {
  const { data } = await api.post<{ key: string; job: Job | null }>('/api/venues', body)
  return data
}

export async function resumeVenue(key: string) {
  const { data } = await api.post<{ job: Job }>(`/api/venues/${encodeURIComponent(key)}/import`)
  return data
}

export async function deleteVenue(key: string) {
  const { data } = await api.delete<{ removed: string }>(`/api/venues/${encodeURIComponent(key)}`)
  return data
}

export async function listJobs() {
  const { data } = await api.get<{ jobs: Job[] }>('/api/jobs')
  return data.jobs
}

export async function listGccJobs() {
  const { data } = await api.get<{ jobs: GccJob[] }>('/api/jobs/gcc')
  return data.jobs
}

export async function listBatchInputs() {
  const { data } = await api.get<{
    standalone: StandaloneBatch[]; occupied_conferences: string[]; max_size: number
  }>('/api/jobs/batches')
  return data
}

export async function pauseStandaloneBatch(id: string, paused: boolean) {
  await api.patch(`/api/jobs/standalone/${encodeURIComponent(id)}`, { paused })
}

export async function listBatchConferences() {
  const { data } = await api.get<{ conferences: BatchConference[] }>('/api/jobs/conferences')
  return data.conferences
}

export async function getConferenceScope(conference: string, scope: ConferenceScope) {
  const { data } = await api.get<{ types: string[]; topics: string[]; tech_tags: FacetValue[]; pending: number }>(
    `/api/jobs/conferences/${encodeURIComponent(conference)}/scope`,
    { params: scope, paramsSerializer: { indexes: null } },
  )
  return data
}

export async function startConferenceBatch(
  conference: string, size: number, scope: ConferenceScope, limit: number | null, models: NoteModelSelection,
) {
  const { data } = await api.post<Job>('/api/jobs/conferences', { conference, size, ...scope, limit, ...models })
  return data
}

export async function updateNoteBatch(id: string, settings: Partial<BatchSettings>) {
  const { data } = await api.patch<Job>(`/api/jobs/${encodeURIComponent(id)}/batch`, settings)
  return data
}

export async function getJob(id: string) {
  const { data } = await api.get<Job>(`/api/jobs/${id}`)
  return data
}

export type NoteModel = { id: string; label: string; runtime: string; runtimes?: string[] }
export type NoteModelSelection = { chat: string; vision: string }

export async function getNoteModels() {
  const { data } = await api.get<{
    chat: NoteModel[]; vision: NoteModel[]; defaults: NoteModelSelection
  }>('/api/paper/note/models')
  return data
}

export async function getPaperNoteJob(conf: string, id: string) {
  const { data } = await api.get<{ job: Job | null }>('/api/paper/note', { params: { conf, id } })
  return data.job
}

export async function startPaperNote(conf: string, id: string, models: NoteModelSelection) {
  const { data } = await api.post<{ job: Job }>('/api/paper/note', models, { params: { conf, id } })
  return data.job
}

export async function cancelJob(id: string) {
  const { data } = await api.post<{ ok: boolean }>(`/api/jobs/${id}/cancel`)
  return data
}

export interface RecItem {
  rank: number; paper_id: string; conf: string; id: string; venue: string; type: string; title: string; title_zh: string
  score: number; knn: number; tagsim: number | null; nearest_note: string; nearest_folder: string
  matched: string[]; tags: string[]; tech_tags: string[]; note: 'v1' | 'v2' | null
}
export async function getRecommend(conf: string, limit = 300) {
  const { data } = await api.get<{ conf: string; total: number; mtime: number; items: RecItem[] }>(
    '/api/recommend', { params: { conf, limit } })
  return data
}
export async function getRecommendConfs() {
  const { data } = await api.get<{ conf: string; venue: string; mtime: number }[]>('/api/recommend/confs')
  return data
}

// ── 知識網 ──
export interface KEdge {
  source: string; target: string; relation: string; status: string; confidence: number | null
  insight: string; conditions: string[]; evidence_a: string; evidence_b: string; page_a: number | null
  page_b?: number | null; section_a?: string; section_b?: string
}
export interface KNode {
  id: string; kind: 'note' | 'ext' | 'topic'; title: string; title_zh?: string; conf?: string; pid?: string
  venue?: string; folder?: string; topics?: string[]; summary?: string; papers?: string[]
  keywords?: string[]; scope?: string
}
export interface KPaperEdge extends KEdge {
  outgoing: boolean
  other: { id: string; conf: string; pid: string; title: string; title_zh?: string; venue?: string; has_note: boolean }
}
export async function getKnowledgeGraph(includeExt: boolean, opts?: { q?: string; venue?: string; maxNodes?: number }) {
  const params: Record<string, string | number | boolean> = { include_ext: includeExt }
  if (opts?.q?.trim()) params.q = opts.q.trim()
  if (opts?.venue) params.venue = opts.venue
  if (opts?.maxNodes != null) params.max_nodes = opts.maxNodes
  const { data } = await api.get<{ nodes: KNode[]; edges: KEdge[]; venues?: string[]; counts: Record<string, number> }>(
    '/api/knowledge/graph', { params })
  return data
}
export interface KPaperBrief {
  id: string; conf: string; pid: string; title: string; title_zh?: string; venue?: string
  category?: string; subcategory?: string; has_note: boolean
}
export interface KEdgeItem extends KEdge {
  paper_a: KPaperBrief
  paper_b: KPaperBrief
}
export interface KHub extends KPaperBrief {
  degree: number; contradicts: number; builds_on: number
}
export interface KEdgePage {
  items: KEdgeItem[]
  total: number
  counts: Record<string, number>
  venues: string[]
  categories: { name: string; count: number }[]
  subcategories: { name: string; count: number }[]
  hubs: KHub[]
}
export async function getKnowledgeEdges(opts: {
  relation?: string; category?: string; subcategory?: string; q?: string; venue?: string; crossVenue?: boolean
  includeExt?: boolean; sort?: 'priority' | 'confidence' | 'recent'
  offset?: number; limit?: number
}) {
  const params: Record<string, string | number | boolean> = {
    offset: opts.offset ?? 0,
    limit: opts.limit ?? 24,
    sort: opts.sort ?? 'priority',
  }
  if (opts.relation) params.relation = opts.relation
  if (opts.category) params.category = opts.category
  if (opts.subcategory) params.subcategory = opts.subcategory
  if (opts.q?.trim()) params.q = opts.q.trim()
  if (opts.venue) params.venue = opts.venue
  if (opts.crossVenue) params.cross_venue = true
  if (opts.includeExt) params.include_ext = true
  const { data } = await api.get<KEdgePage>('/api/knowledge/edges', { params })
  return data
}
export async function getPaperLinks(conf: string, id: string) {
  const { data } = await api.get<{ paper?: KPaperBrief; edges: KPaperEdge[]; topics: { id: string; name: string; summary: string }[] }>(
    `/api/knowledge/paper/${encodeURIComponent(conf)}/${encodeURIComponent(id)}`)
  return data
}
export interface TopicSummary {
  id: string; name: string; summary: string; scope?: string; area?: string | null; style?: string
  question?: string; revision?: number; concept_count?: number; relation_count?: number; snapshot_count?: number
  papers: { id: string; title: string }[]
}
export interface TopicPaper {
  id: string; conf: string; pid: string; title: string; title_zh: string; venue: string; type: string; has_note: boolean
  stem: string  // 筆記檔名,對應整合筆記裡的 [[stem]]
}
// 精讀摘要(從論文筆記固定章節抽出):研究缺口、核心想法、主要發現(舊直覺→論文發現)、侷限
export interface PaperDigest {
  problem: string[]; idea: string; limits: string[]
  findings: { t: string; before: string; after: string }[]
}
// papers:整合筆記在該路線下點名的論文;auto:未被點名、依向量相似度歸入的論文
export interface TopicRoute { name: string; intro: string; papers: string[]; auto: string[] }
export interface TopicDetail {
  id: string; name: string; summary: string; scope?: string; papers: TopicPaper[]; edges: number; md: string
  area: { id: string; name: string } | null
  cards: Record<string, string>  // paper id → 該論文筆記的 TL;DR(markdown)
  digests: Record<string, PaperDigest>
  findings: TopicFinding[]
  style?: string  // "agent" | "synthesis-v2"
  agent?: { papers_read: number; tool_calls: number; findings: number; unsupported_after: number } | null
  routes: TopicRoute[]           // 整合筆記「方法路線」解析結果;舊版筆記為空
  question?: string
  revision?: number
  matrix?: SynthesisMatrix
  relations?: SynthesisRelation[]
  synthesis?: SynthesisInsightBlock
  revisions?: SynthesisRevision[]
  verification?: { numbers_checked: number; unsupported_before: number; unsupported_after: number; model: string; seconds: number } | null
  user_notes?: UserNote[]
  concepts?: SynthesisConceptRef[]
  claims_by_source?: Record<string, FusionClaim[]>
  snapshot_count?: number
}
export interface TopicCompareMetrics {
  style: string
  revision?: number | null
  md_chars: number
  section_count: number
  wiki_links: number
  papers: number
  papers_read?: number | null
  deep_read?: number | null
  outliers?: number | null
  findings?: number | null
  routes?: number | null
  relations_count?: number | null
  single_source_relations?: number | null
  matrix_rows?: number | null
  matrix_dims?: number | null
  sparse_cells?: number | null
  numbers_checked?: number | null
  unsupported_before?: number | null
  unsupported_after?: number | null
  critic_applied?: number | null
}
export interface TopicSnapshotItem {
  id: string
  label: string
  style: string
  revision?: number | null
  reason?: string
  captured_at?: string | null
  source_updated_at?: string | null
  md: string
  metrics: TopicCompareMetrics
}
export interface TopicSnapshotsResponse {
  topic_id: string
  name: string
  style: string
  current: {
    label: string
    style: string
    revision?: number | null
    updated_at?: string | null
    md: string
    metrics: TopicCompareMetrics
  }
  snapshots: TopicSnapshotItem[]
  revisions: SynthesisRevision[]
}
// 發現 → 依據論文。kind:core 核心問題 / consensus 多篇一致 / conflict 看似矛盾 / insight 合看洞見 / open 尚未解決
export interface TopicFinding { kind: string; title: string; text: string; papers: string[] }
export interface AreaSummary {
  id: string; name: string; summary: string; scope: string; topics: string[]; n_papers: number; has_note: boolean
}
export interface AreaDetail {
  id: string; name: string; summary: string; scope: string; n_papers: number; md: string
  topics: { id: string; name: string; summary: string; n_papers: number }[]
}
export async function getAreas() {
  const { data } = await api.get<AreaSummary[]>('/api/knowledge/areas')
  return data
}
export async function getArea(aid: string) {
  const { data } = await api.get<AreaDetail>(`/api/knowledge/area/${encodeURIComponent(aid)}`)
  return data
}
export const isAreaId = (id: string) => id.startsWith('area:')
export interface TopicGraphEdge {
  a: string; b: string; weight: number; relations: Record<string, number>
  label: string; summary: string; stale: boolean
}
export interface TopicGraph {
  scope: string
  areas: { id: string; name: string; summary: string }[]
  topics: { id: string; name: string; summary: string; area: string; n_papers: number; intra: number }[]
  edges: TopicGraphEdge[]
  /** 研究領域(topic_domains.py):比大主題更大、可重疊;primary = 以此為主要領域的子主題 */
  domains: { id: string; name: string; summary: string; topics: string[]; primary: string[] }[]
  /** 主題樹(topic_tree.py):由資料自動分群、分層;children = 下一層群組,leaf_topics = 直接掛在這層的子主題 */
  tree: { root: string; nodes: Record<string, TopicTreeNode> } | null
  summarized: number
}
export interface TopicTreeNode {
  id: string; name: string; summary: string; depth: number
  children: string[]; leaf_topics: string[]; topics: string[]
}
export async function getTopicGraph(scope = '') {
  const { data } = await api.get<TopicGraph>('/api/knowledge/topic-graph', { params: scope ? { scope } : {} })
  return data
}
export interface TopicLinkPair {
  a_paper: string; b_paper: string; a_title: string; b_title: string
  relation: string; a_is_source: boolean; insight: string; confidence: number | null
}
export interface TopicLinkDetail {
  a: string; b: string; weight: number; relations: Record<string, number>
  label: string; summary: string; stale: boolean
  groups: { theme: string; takeaway: string; pairs: TopicLinkPair[] }[]
  others: TopicLinkPair[]; others_total: number
}
export async function getTopicLink(a: string, b: string) {
  const { data } = await api.get<TopicLinkDetail>('/api/knowledge/topic-link', { params: { a, b } })
  return data
}
export async function getTopics() {
  const { data } = await api.get<TopicSummary[]>('/api/knowledge/topics')
  return data
}
export async function getTopic(tid: string) {
  const { data } = await api.get<TopicDetail>(`/api/knowledge/topic/${encodeURIComponent(tid)}`)
  return data
}
export async function getTopicSnapshots(tid: string) {
  const { data } = await api.get<TopicSnapshotsResponse>(`/api/knowledge/topic/${encodeURIComponent(tid)}/snapshots`)
  return data
}
// 問題融合(fusion:*)有自己的區塊 /fusions;其他主題在 /topics
export const topicHref = (tid: string) => `/${tid.startsWith('fusion:') ? 'fusions' : 'topics'}/${encodeURIComponent(tid)}`
export async function getNoteIndex() {
  const { data } = await api.get<Record<string, string>>('/api/knowledge/note-index')
  return data
}

// ── 四層筆記融合與權威概念頁 ──
export async function getFusionCandidates(q = '', conf = '', limit = 40) {
  const { data } = await api.get<{ items: FusionCandidate[]; total_noted: number }>(
    '/api/knowledge/candidates', { params: { q, conf, limit } })
  return data
}

/** 比較前的就緒檢查：哪些論文已有深度筆記、哪些還在補。 */
export async function getFusionReadiness(paperIds: string[]) {
  const { data } = await api.post<FusionReadiness>('/api/knowledge/readiness', { paper_ids: paperIds })
  return data
}

export async function startFusion(body: {
  question: string; paper_ids: string[]; title?: string; model?: string
}) {
  const { data } = await api.post<{ job: Job }>('/api/knowledge/fuse', body)
  return data.job
}

export async function augmentTopic(tid: string, body: {
  add_paper_ids: string[]; question?: string; model?: string
}) {
  const { data } = await api.post<{ job: Job }>(`/api/knowledge/topic/${encodeURIComponent(tid)}/augment`, body)
  return data.job
}

export async function getFusionJobs() {
  const { data } = await api.get<{ items: Job[] }>('/api/knowledge/fusion-jobs')
  return data.items
}

export async function appendTopicNote(tid: string, text: string, relationId?: string) {
  const { data } = await api.post<{ note: UserNote; user_notes: UserNote[]; relations: SynthesisRelation[] }>(
    `/api/knowledge/topic/${encodeURIComponent(tid)}/notes`,
    { text, relation_id: relationId ?? null },
  )
  return data
}

export async function getConceptPages(q = '') {
  const { data } = await api.get<{ items: ConceptPageSummary[]; total: number }>(
    '/api/knowledge/concepts', { params: { q } })
  return data
}

export async function getConceptPage(slug: string) {
  const { data } = await api.get<ConceptPageDetail>(`/api/knowledge/concepts/${encodeURIComponent(slug)}`)
  return data
}

export async function patchConceptPage(slug: string, body: {
  aliases?: string[]; plain_summary?: string; why_it_matters?: string; concrete_example?: string
  scope_note?: string; definition?: string
  broader_slugs?: string[]; narrower_slugs?: string[]; related_slugs?: string[]
}) {
  const { data } = await api.patch<ConceptPageDetail>(`/api/knowledge/concepts/${encodeURIComponent(slug)}`, body)
  return data
}

export async function appendConceptNote(slug: string, text: string) {
  const { data } = await api.post<{ note: UserNote; user_notes: UserNote[] }>(
    `/api/knowledge/concepts/${encodeURIComponent(slug)}/notes`, { text })
  return data
}

export async function getKnowledgeLint() {
  const { data } = await api.get<LintReport>('/api/knowledge/lint')
  return data
}

export async function getPaperSections(conf: string, pid: string) {
  const { data } = await api.get<PaperSectionsResponse>(
    `/api/knowledge/paper-sections/${encodeURIComponent(conf)}/${encodeURIComponent(pid)}`)
  return data
}

export async function patchHypothesis(tid: string, idx: number, body: {
  status: HypothesisStatus; result_note?: string
}) {
  const { data } = await api.patch<{ hypotheses: SynthesisHypothesis[] }>(
    `/api/knowledge/topic/${encodeURIComponent(tid)}/hypothesis/${idx}`, body)
  return data.hypotheses
}

// ── Repo 解析(DeepWiki MCP)──
export type RepoStatus = 'queued' | 'running' | 'done' | 'error'
export interface RepoMeta {
  full_name?: string; description?: string; stars?: number | null; forks?: number | null
  language?: string; license?: string; topics?: string[]; homepage?: string
  default_branch?: string; pushed_at?: string; archived?: boolean
}
export interface RepoSection { key: string; title: string; md: string; source_url: string; error: string }
export interface RepoEngine {
  kind: 'deepwiki' | 'local'; note?: string; hint?: string; model?: string
  files?: string[]; context_chars?: number; status?: string; reduced?: string[]
}
export interface RepoLesson {
  version: number; title: string; intro: string; exercise: string; source: string
  initial: Record<string, unknown>
  modules: { name: string; role: string; detail: string; path: string; key: string; inputs: string[]; value: unknown; line: number }[]
}
export interface RepoDoc {
  lesson?: RepoLesson; lesson_status?: 'pending' | 'running' | 'error' | 'done'
  repo: string; status: RepoStatus; error?: string; meta?: RepoMeta; toc?: string; engine?: RepoEngine | null
  sections?: RepoSection[]; progress?: { done: number; total: number }
  created?: string; updated?: string
}
export interface RepoSummary {
  repo: string; status: RepoStatus; description: string; stars?: number | null; language: string
  sections: number; progress?: { done: number; total: number }; updated?: string; error: string
}
export interface RepoCandidate {
  repo: string; summary: string; category: string; date: string; note_path: string; status?: RepoStatus | null
}

export async function listRepos() {
  const { data } = await api.get<{ items: RepoSummary[] }>('/api/repos')
  return data.items
}

export async function getRepoCandidates() {
  const { data } = await api.get<{ items: RepoCandidate[] }>('/api/repos/candidates')
  return data.items
}

export async function getRepo(repo: string) {
  const { data } = await api.get<RepoDoc>(`/api/repos/${repo.split('/').map(encodeURIComponent).join('/')}`)
  return data
}

export async function analyzeRepo(repo: string, refresh = false) {
  const { data } = await api.post<RepoDoc>('/api/repos', { repo, refresh })
  return data
}

export async function generateRepoLesson(repo: string) {
  const { data } = await api.post<RepoDoc>(repoUrl(repo) + '/lesson')
  return data
}

export async function deleteRepo(repo: string) {
  const { data } = await api.delete<{ deleted: number }>(`/api/repos/${repo.split('/').map(encodeURIComponent).join('/')}`)
  return data
}

export interface RepoPathHit {
  text: string; kind: 'file' | 'dir'; matches: string[]; line: number | null; line_end: number | null
}
export interface RepoFile {
  path: string; ref: string; content: string; truncated: boolean; lines: number; language: string; html_url: string
}

const repoUrl = (repo: string) => `/api/repos/${repo.split('/').map(encodeURIComponent).join('/')}`

export async function resolveRepoPaths(repo: string, texts: string[]) {
  const { data } = await api.post<{ repo: string; ref: string; items: Record<string, RepoPathHit> }>(
    `${repoUrl(repo)}/resolve`, { texts })
  return data
}

export async function getRepoFile(repo: string, path: string) {
  const { data } = await api.get<RepoFile>(`${repoUrl(repo)}/file`, { params: { path } })
  return data
}

// ── 新聞庫（/api/news）：AI Digest 7 分以上的新聞，一篇一份結構化筆記 ──
export interface NewsPoint { label: string; text: string }
export interface NewsFigure { src: string; explain?: string; caption?: string; w?: number; h?: number }
export interface NewsItem {
  id: string; url: string; title: string; title_zh: string; title_en: string
  lead: string; points: NewsPoint[]; why: string; background?: string; community?: string
  topic: string; news_type: string; entities: string[]; tags: string[]
  score: number | null; section: string; source: string; source_type: string
  published: string | null; image: string; full_zh?: string; figures?: NewsFigure[]
  digest_dates: string[]; first_seen: number; note_path: string
}
export interface NewsFacets {
  topics: Record<string, number>; types: Record<string, number>; entities: { name: string; n: number }[]
}
export interface NewsQuery { q?: string; topic?: string; type?: string; entity?: string; limit?: number; offset?: number }

export async function listNews(params: NewsQuery) {
  const { data } = await api.get<{ total: number; items: NewsItem[]; facets: NewsFacets }>('/api/news', { params })
  return data
}

export async function getNews(id: string) {
  const { data } = await api.get<NewsItem>(`/api/news/${encodeURIComponent(id)}`)
  return data
}

// ── 回訪提醒：問題融合可加入的新論文 ──
export interface FusionUpdatePaper { id: string; conf: string; pid: string; title: string; title_zh: string; venue: string }
export async function getFusionUpdateCounts() {
  const { data } = await api.get<{ items: Record<string, number>; pending: boolean }>('/api/knowledge/fusion-updates')
  return data
}
export async function getFusionUpdates(tid: string) {
  const { data } = await api.get<{ items: FusionUpdatePaper[] }>(`/api/knowledge/fusion-updates/${encodeURIComponent(tid)}`)
  return data.items
}
export async function markFusionUpdatesSeen(topicId: string) {
  await api.post('/api/knowledge/fusion-updates/seen', { topic_id: topicId })
}

// ── 依需求補筆記：常被問答引用、但還沒有深度筆記的論文 ──
export interface NoteDemandItem { id: string; conf: string; pid: string; title: string; title_zh: string; venue: string; cited: number }
export async function getNoteDemand(limit = 20) {
  const { data } = await api.get<{ items: NoteDemandItem[]; turns: number }>('/api/knowledge/note-demand', { params: { limit } })
  return data
}
