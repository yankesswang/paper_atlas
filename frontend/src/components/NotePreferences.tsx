import { useState } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { isAxiosError } from 'axios'
import { Link } from 'react-router-dom'
import {
  getNoteChange, getNoteChanges, getNotePreferences, saveNotePreferences,
  type NotePreferenceRule, type NotePreferences as Preferences, type NoteChange,
} from '../api/client'
import { ErrorState, Spinner } from './ui'

const when = (date: string) => new Date(date).toLocaleString('zh-TW', { hour12: false })
const message = (error: unknown) => isAxiosError(error) && typeof error.response?.data?.detail === 'string'
  ? error.response.data.detail : error instanceof Error ? error.message : '操作失敗，請重試。'

export default function NotePreferences() {
  const qc = useQueryClient()
  const q = useQuery({ queryKey: ['note-preferences'], queryFn: getNotePreferences })
  const [key, setKey] = useState('')
  const locked = isAxiosError(q.error) && q.error.response?.status === 403
  return <section className="np-section" aria-labelledby="note-preferences-title">
    <div className="np-heading"><div><h2 id="note-preferences-title">筆記偏好</h2>
      <p>集中記錄閱讀偏好與實際改動，作為未來調整筆記 pipeline 的依據。</p></div>
      <span className="sbadge muted">尚未套用到生成流程</span></div>
    {q.isLoading && <Spinner label="讀取筆記偏好…" />}
    {locked ? <form className="np-unlock" onSubmit={e => {
      e.preventDefault(); sessionStorage.setItem('paperatlas_edit_key', key); void q.refetch()
    }}><p>請使用原有筆記編輯金鑰存取偏好與修改紀錄。</p>
      <input className="input" type="password" aria-label="筆記偏好編輯金鑰" value={key} onChange={e => setKey(e.target.value)} />
      <button className="btn" disabled={!key.trim()}>解鎖筆記偏好</button></form>
      : q.error && <ErrorState error={q.error} onRetry={() => q.refetch()} />}
    {q.data && <PreferenceEditor key={q.data.revision} data={q.data} saved={data => {
      qc.setQueryData(['note-preferences'], data)
    }} />}
  </section>
}

function PreferenceEditor({ data, saved }: { data: Preferences; saved: (data: Preferences) => void }) {
  const [rules, setRules] = useState(data.rules)
  const [notes, setNotes] = useState(data.notes)
  const [reason, setReason] = useState('')
  const [tab, setTab] = useState<'preferences' | 'history' | 'changes'>('preferences')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const dirty = JSON.stringify(rules) !== JSON.stringify(data.rules) || notes !== data.notes
  const patch = (id: string, update: Partial<NotePreferenceRule>) => setRules(rules.map(r => r.id === id ? { ...r, ...update } : r))
  function addRule(text = '') {
    setRules(prev => [...prev, { id: crypto.randomUUID(), title: '', text, enabled: true }])
    setTab('preferences')
  }
  async function save() {
    setBusy(true); setError('')
    try { saved(await saveNotePreferences({ revision: data.revision, rules, notes, reason })) }
    catch (e) { setError(message(e)) }
    finally { setBusy(false) }
  }
  async function exportRecords() {
    setBusy(true); setError('')
    try {
      const edits: NoteChange[] = []
      let offset = 0
      while (true) {
        const page = await getNoteChanges(offset)
        for (const entry of page.items) edits.push(await getNoteChange(entry.id))
        offset += 20
        if (offset >= page.total) break
      }
      const blob = new Blob([JSON.stringify({ exported_at: new Date().toISOString(), preferences: data, note_changes: edits }, null, 2)], { type: 'application/json' })
      const url = URL.createObjectURL(blob)
      const link = document.createElement('a'); link.href = url; link.download = 'note-preferences-and-changes.json'; link.click()
      setTimeout(() => URL.revokeObjectURL(url), 1000)
    } catch (e) { setError(message(e)) }
    finally { setBusy(false) }
  }
  return <>
    <div className="np-toolbar">
      <div className="np-tabs" role="group" aria-label="筆記偏好內容">
        <button className={tab === 'preferences' ? 'is-active' : ''} onClick={() => setTab('preferences')}>格式偏好</button>
        <button className={tab === 'history' ? 'is-active' : ''} onClick={() => setTab('history')}>偏好版本（{data.history.length}）</button>
        <button className={tab === 'changes' ? 'is-active' : ''} onClick={() => setTab('changes')}>筆記改動</button>
      </div>
      <button className="btn btn-sm" disabled={busy || dirty} title={dirty ? '先儲存偏好再匯出' : '匯出偏好、版本及筆記修改差異'} onClick={exportRecords}>匯出紀錄</button>
    </div>
    <p className="np-meta" role="status">已儲存版本 {data.revision} · {when(data.updated)}{dirty ? ' · 有尚未儲存的修改' : ''}</p>
    {tab === 'preferences' && <form onSubmit={e => { e.preventDefault(); void save() }}>
      <fieldset className="np-fields" disabled={busy}>
        {rules.map(rule => <div className="np-rule" key={rule.id}>
          <label className="np-check"><input type="checkbox" checked={rule.enabled} onChange={e => patch(rule.id, { enabled: e.target.checked })} />收錄此偏好</label>
          <label>偏好名稱<input className="input" aria-label={'偏好名稱 ' + rule.id} required maxLength={120} value={rule.title} onChange={e => patch(rule.id, { title: e.target.value })} /></label>
          <label>具體規則<textarea className="input" aria-label={'具體規則 ' + rule.id} required rows={3} maxLength={4000} value={rule.text} onChange={e => patch(rule.id, { text: e.target.value })} /></label>
          <button type="button" className="np-remove" onClick={() => setRules(rules.filter(r => r.id !== rule.id))}>移除此偏好</button>
        </div>)}
        <button type="button" className="btn" disabled={rules.length >= 60} onClick={() => addRule()}>新增偏好</button>
        <label>待觀察與 pipeline 優化方向<textarea className="input" rows={3} maxLength={12000} value={notes} onChange={e => setNotes(e.target.value)} placeholder="例如：哪些段落仍難讀、希望調整的提示詞或評估方式" /></label>
        <label>本次修改原因<input className="input" required maxLength={1000} value={reason} onChange={e => setReason(e.target.value)} placeholder="說明為什麼調整，方便比較後續效果" /></label>
        <button className="btn btn-primary" disabled={!dirty || !reason.trim() || rules.some(r => !r.title.trim() || !r.text.trim())}>{busy ? '儲存中…' : '儲存偏好並記錄版本'}</button>
      </fieldset>
    </form>}
    {tab === 'history' && <div className="np-history">{[...data.history].reverse().map(h => <details key={h.id}>
      <summary>版本 {h.revision} · {when(h.at)}<span>{h.reason}</span></summary>
      <div className="np-version"><div><h3>修改前</h3><pre>{h.before ? JSON.stringify(h.before, null, 2) : '初次建立'}</pre></div>
        <div><h3>修改後</h3><pre>{JSON.stringify(h.after, null, 2)}</pre></div></div>
    </details>)}</div>}
    {tab === 'changes' && <Changes addRule={addRule} />}
    {error && <p className="serr" role="alert">{error}</p>}
  </>
}

function Changes({ addRule }: { addRule: (instruction: string) => void }) {
  const [offset, setOffset] = useState(0)
  const q = useQuery({ queryKey: ['note-preference-changes', offset], queryFn: () => getNoteChanges(offset), refetchOnMount: 'always' })
  return <div className="np-history">
    <p className="np-meta">記錄此功能啟用後成功儲存的筆記改動。單篇修改不會自動升格為通用偏好。</p>
    {q.isLoading && <Spinner label="讀取改動紀錄…" />}
    {q.error && <ErrorState error={q.error} onRetry={() => q.refetch()} />}
    {q.data && <>
      {!q.data.total && <p>目前尚無改動紀錄。下次透過問答或編輯器儲存後，會在這裡看到差異與備份版本。</p>}
      {q.data.items.map(entry => <ChangeEntry key={entry.id} entry={entry} addRule={addRule} />)}
      {!!q.data.total && <div className="np-pagination"><button className="btn btn-sm" disabled={!offset} onClick={() => setOffset(offset - 20)}>上一頁</button>
        <span>{offset + 1}–{Math.min(offset + 20, q.data.total)} / {q.data.total}</span>
        <button className="btn btn-sm" disabled={offset + 20 >= q.data.total} onClick={() => setOffset(offset + 20)}>下一頁</button></div>}
    </>}
  </div>
}

function ChangeEntry({ entry, addRule }: { entry: NoteChange; addRule: (instruction: string) => void }) {
  const [open, setOpen] = useState(false)
  const q = useQuery({ queryKey: ['note-preference-change', entry.id], queryFn: () => getNoteChange(entry.id), enabled: open })
  return <details onToggle={e => setOpen(e.currentTarget.open)}>
    <summary>{entry.source === 'chat' ? '問答修改' : entry.source === 'agent' ? 'Agent 編輯' : '手動編輯'} · {when(entry.at)}<span>{entry.note_name}</span></summary>
    <div className="np-change-body">
      {entry.paper && <Link to={`/paper/${encodeURIComponent(entry.paper.conf)}/${encodeURIComponent(entry.paper.id)}`}>查看筆記</Link>}
      <p>{entry.instruction || '手動儲存；沒有額外修改指令。'}</p>
      <p className="np-meta">備份版本：{entry.backup_version}</p>
      {q.isLoading && <Spinner label="讀取修改差異…" />}
      {q.error && <ErrorState error={q.error} onRetry={() => q.refetch()} />}
      {q.data && <pre className="np-diff">{q.data.diff}</pre>}
      {entry.instruction && <button className="btn btn-sm" onClick={() => addRule(entry.instruction)}>整理成偏好草稿</button>}
    </div>
  </details>
}
