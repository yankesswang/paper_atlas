import { api } from './client'

/* 寫作助手 API（backend/app/routers/writing.py） */

export interface PaperBrief { id: string; conf: string; pid: string; title: string; title_zh: string; venue: string; has_note: boolean }
export type Verdict = 'consistent' | 'number_mismatch' | 'condition_mismatch' | 'overclaim' | 'no_support' | 'error'

export interface CitationCheckItem {
  sentence: string
  verdict: Verdict
  verdict_label: string
  explanation: string
  suggestion: string
  paper: PaperBrief | null
  evidence: {
    claim: string; metric: string; conditions: Record<string, string>
    page: number | null; url: string; snippet: string
  } | null
  candidates: PaperBrief[]
}
export interface CitationCheck { items: CitationCheckItem[]; skipped: number; counts?: Record<string, number>; message?: string }

export interface RelatedWork {
  topic: { id: string; name: string }
  sections: { heading: string; paragraph: string }[]
  gap: string; latex: string; bibtex: string
  cited: string[]; uncited: string[]; removed_keys: string[]
}

export type Level = 'high' | 'medium' | 'low'
export interface Novelty {
  overlap: Level; summary: string; suggestions: string[]
  papers: (PaperBrief & { similarity: Level; overlap: string; difference: string })[]
}

export interface ExperimentPlan {
  hypothesis: string; setup: string; baselines: string[]; datasets: string[]
  metrics: string[]; ablations: string[]; risks: string
}
export interface Experiments {
  context: string; hypotheses: string[]; n_papers: number; n_claims: number
  datasets: { name: string; count: number }[]; models: { name: string; count: number }[]
  plans: ExperimentPlan[]
}

export interface VenueSuggestion {
  venue: string; count: number; share: number; full: string; group: string
  rank: { ccf?: string; core?: string }
  examples: PaperBrief[]
  next_deadline: { at: string; year: number; link: string; place: string } | null
}

export interface FusionTopicOption { id: string; name: string; question: string; n_papers: number }

export interface ClaimLocation { key: string | null; page: number | null; snippet: string; found: boolean; url: string }

export async function getFusionTopicOptions() {
  const { data } = await api.get<{ items: FusionTopicOption[] }>('/api/writing/fusion-topics')
  return data.items
}
export async function checkCitations(text: string, model?: string) {
  const { data } = await api.post<CitationCheck>('/api/writing/check-citations', { text, model: model || undefined })
  return data
}
export async function draftRelatedWork(topic_id: string, lang: 'en' | 'zh', model?: string) {
  const { data } = await api.post<RelatedWork>('/api/writing/related-work', { topic_id, lang, model: model || undefined })
  return data
}
export async function checkNovelty(idea: string, model?: string) {
  const { data } = await api.post<Novelty>('/api/writing/novelty', { idea, model: model || undefined })
  return data
}
export async function designExperiments(body: { topic_id?: string; idea?: string; model?: string }) {
  const { data } = await api.post<Experiments>('/api/writing/experiments', body)
  return data
}
export async function suggestVenues(idea: string) {
  const { data } = await api.post<{ items: VenueSuggestion[]; n_similar: number; note: string }>('/api/writing/venues', { idea })
  return data
}
export async function getBibtex(ids: string[]) {
  const { data } = await api.get<{ bibtex: string; keys: Record<string, string> }>('/api/writing/bibtex', { params: { ids: ids.join(',') } })
  return data
}
export async function locateClaims(paperId: string) {
  const { data } = await api.post<{ paper_id: string; locations: Record<string, ClaimLocation>; found: number; total: number }>(
    '/api/writing/locate-claims', { paper_id: paperId })
  return data
}
