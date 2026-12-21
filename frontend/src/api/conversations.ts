import { api } from './client'
import type { AskFigure, AskResponse, Paper } from '../types'

export interface NoteRef { conf: string; id: string }

export interface Turn {
  note_edit?: { revision: string; backup_version: string }
  pdf?: AskResponse['pdf']
  note?: NoteRef
  id: string
  query: string
  answer: string
  status: string
  streaming: boolean
  error: string
  route?: string
  model?: string | null
  total?: number
  keywords?: string[]
  sources: Paper[]
  edges_used?: number
  topics_used?: string[]
  embed_warning?: string | null
  figures?: AskFigure[]
}

export interface ChatSummary {
  note?: NoteRef & { title?: string; title_zh?: string; venue?: string }
  id: string
  title: string
  latest: string
  updated: string
  count: number
}

const keyName = 'paperatlas_chat_key'
export function randomId() {
  return Array.from(crypto.getRandomValues(new Uint8Array(32)), b => b.toString(16).padStart(2, '0')).join('')
}

export function getChatKey() {
  const existing = localStorage.getItem(keyName)
  if (existing) return existing
  const key = randomId()
  localStorage.setItem(keyName, key)
  return key
}

const url = '/api/conversations'
const config = (key: string) => ({ headers: { 'X-Chat-Key': key } })

export async function switchChatKey(key: string) {
  const { data } = await api.get<ChatSummary[]>(url, config(key))
  if (!data.length) throw new Error('找不到對話')
  localStorage.setItem(keyName, key)
  location.reload()
}

export async function readChat(key: string, id: string) {
  return (await api.get<Turn[]>(url + '/' + encodeURIComponent(id), config(key))).data
}

export async function deleteChat(key: string, id: string) {
  await api.delete(url + '/' + encodeURIComponent(id), config(key))
}

function legacy(storage: Storage, name: string) {
  try {
    const value = JSON.parse(storage.getItem(name) ?? '[]')
    return Array.isArray(value) ? value : []
  } catch { return [] }
}

export function recentQueries(): string[] {
  return legacy(localStorage, 'paperatlas_recent')
}

export function saveRecent(queries: string[]) {
  localStorage.setItem('paperatlas_recent', JSON.stringify(queries))
}

async function importLegacy(key: string) {
  // 同一段對話會有多份不同長度的快照。以首輪 ID 合併，重試匯入時沿用相同 ID。
  const snapshots: Turn[][] = [...legacy(localStorage, 'paperatlas_recent_answers'), legacy(sessionStorage, 'paperatlas_chat_turns')]
  const chats = new Map<string, Turn[]>()
  for (const snapshot of snapshots) {
    if (!Array.isArray(snapshot)) continue
    const turns = snapshot.filter(t => t?.id && t.answer && !t.streaming && !t.error && !t.status)
    if (!turns.length) continue
    const id = 'legacy-' + turns[0].id
    if ((chats.get(id)?.length ?? 0) < turns.length) chats.set(id, turns)
  }
  for (const [id, turns] of [...chats].reverse()) {
    await api.put(url + '/' + encodeURIComponent(id) + '/import', turns, config(key))
  }
  if (chats.size) {
    const migrated = new Set([...chats.values()].flat().map(t => t.query))
    saveRecent(recentQueries().filter(q => !migrated.has(q)))
    localStorage.removeItem('paperatlas_recent_answers')
    sessionStorage.removeItem('paperatlas_chat_turns')
  }
}

export async function listChats(key: string) {
  const importFailed = await importLegacy(key).then(() => false, () => true)
  const { data } = await api.get<ChatSummary[]>(url, config(key))
  return { chats: data, importFailed }
}
