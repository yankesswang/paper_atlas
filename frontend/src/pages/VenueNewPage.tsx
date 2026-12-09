import { useEffect, useMemo, useState, type FormEvent } from 'react'
import { useNavigate, useSearchParams } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  ArrowLeft, CheckCircle, Info, MagnifyingGlass, Play, WarningCircle,
} from '@phosphor-icons/react'
import { createVenue, getVenues, probeVenue } from '../api/client'
import { PageHead, fmt } from '../components/ui'
import type { ProbeInput, ProbeResult, VenueKind } from '../types'

const KINDS: { v: VenueKind; label: string; hint: string }[] = [
  { v: 'virtual', label: '虛擬會議網站', hint: 'NeurIPS、ICLR、ICML、CVPR 等 icml.cc 系網站' },
  { v: 'anthology', label: 'ACL Anthology', hint: 'ACL、EMNLP、NAACL、EACL 等' },
  { v: 'aaai', label: 'AAAI', hint: 'AAAI 主會論文集(OJS)' },
]
const SITES = [
  { name: 'NeurIPS', site: 'https://neurips.cc', slug: 'neurips' },
  { name: 'ICLR', site: 'https://iclr.cc', slug: 'iclr' },
  { name: 'ICML', site: 'https://icml.cc', slug: 'icml' },
  { name: 'CVPR', site: 'https://cvpr.thecvf.com', slug: 'cvpr' },
]
const TAX_OPTS = [
  { v: 'cv', label: '電腦視覺' },
  { v: 'nlp', label: '自然語言處理' },
  { v: 'aaai', label: '通用 AI' },
  { v: 'custom', label: '自訂' },
]
const KEY_RE = /^[a-z][a-z0-9_]{1,31}$/

const displayName = (code: string) => {
  const c = code.toLowerCase()
  return c === 'neurips' ? 'NeurIPS' : c.toUpperCase()
}
const detail = (e: unknown) => {
  const d = (e as { response?: { data?: { detail?: unknown } } })?.response?.data?.detail
  return typeof d === 'string' ? d : d ? '輸入格式有誤，請檢查各欄位。' : undefined
}

export default function VenueNewPage() {
  const nav = useNavigate()
  const qc = useQueryClient()
  const [sp] = useSearchParams()
  const venuesQ = useQuery({ queryKey: ['venues'], queryFn: getVenues })

  const [kind, setKind] = useState<VenueKind>('virtual')
  const [site, setSite] = useState('')
  const [slug, setSlug] = useState('')
  const [venue, setVenue] = useState('')
  const [volume, setVolume] = useState('')
  const [year, setYear] = useState(String(new Date().getFullYear()))
  const [label, setLabel] = useState('')
  const [key, setKey] = useState('')
  const [root, setRoot] = useState('')
  const [touched, setTouched] = useState({ label: false, key: false })
  const [keyBlur, setKeyBlur] = useState(false)
  const [tax, setTax] = useState('cv')
  const [customTax, setCustomTax] = useState('')
  const [probe, setProbe] = useState<{ sig: string; res: ProbeResult } | null>(null)

  // 從「管線已支援」的預設帶入
  const presetKey = sp.get('preset')
  useEffect(() => {
    const p = venuesQ.data?.presets.find((x) => x.key === presetKey)
    if (!p) return
    setKind(p.kind); setYear(String(p.year)); setVenue(p.venue); setVolume(p.volume ? String(p.volume) : '')
    setLabel(p.label); setKey(p.key); setTouched({ label: true, key: true }); setTax(p.taxonomy)
  }, [presetKey, venuesQ.data])

  // 名稱與代號自動推導（使用者改過就不再覆蓋）
  const code = kind === 'virtual' ? slug : kind === 'anthology' ? venue : 'aaai'
  const autoLabel = code && year ? `${displayName(code)} ${year}` : ''
  const autoKey = code && year ? `${code.toLowerCase().replace(/[^a-z0-9]/g, '')}${year}` : ''
  const finalLabel = touched.label ? label : autoLabel
  const finalKey = touched.key ? key : autoKey
  const autoRoot = `${venuesQ.data?.data_dir ?? '~/Documents'}/${finalLabel.replace(/[^A-Za-z0-9]/g, '')}`

  const input: ProbeInput = useMemo(() => ({
    kind, year: Number(year),
    ...(kind === 'virtual' ? { site: site.trim().replace(/\/+$/, ''), slug: slug.trim().toLowerCase() } : {}),
    ...(kind === 'anthology' ? { venue: venue.trim().toLowerCase() } : {}),
    ...(kind === 'aaai' ? { volume: Number(volume) || null } : {}),
  }), [kind, year, site, slug, venue, volume])
  const sig = JSON.stringify(input)
  const sourceReady = /^\d{4}$/.test(year) && (
    kind === 'virtual' ? !!(input.site && input.slug) : kind === 'anthology' ? !!input.venue : !!input.volume)
  const res = probe?.sig === sig ? probe.res : null

  const probeM = useMutation({
    mutationFn: () => probeVenue(input),
    onSuccess: (r) => setProbe({ sig, res: r }),
  })

  const existingKeys = new Set(venuesQ.data?.venues.map((v) => v.key))
  const keyErr = !finalKey ? '請填寫代號'
    : !KEY_RE.test(finalKey) ? '只能用小寫英文、數字與底線，且以英文開頭'
    : existingKeys.has(finalKey) ? `「${finalKey}」已經存在，請換一個` : ''

  const needTax = !!res?.ok && (res.with_topic ?? 0) === 0
  const taxList = tax === 'custom'
    ? customTax.split('\n').map((s) => s.trim()).filter(Boolean)
    : venuesQ.data?.taxonomies[tax] ?? []
  const canSubmit = !!res?.ok && !keyErr && !!finalLabel.trim() && (!needTax || taxList.length >= 2)

  const createM = useMutation({
    mutationFn: () => createVenue({
      ...input, key: finalKey, label: finalLabel.trim(), root: root.trim() || undefined,
      taxonomy: needTax ? taxList : [], start: true,
    }),
    onSuccess: (d) => {
      qc.invalidateQueries({ queryKey: ['venues'] })
      nav(d.job ? `/venues?job=${d.job.id}` : '/venues')
    },
  })

  const submit = (e: FormEvent) => { e.preventDefault(); if (canSubmit) createM.mutate() }

  return (
    <div className="page-narrow">
      <button className="back" onClick={() => nav('/venues')}><ArrowLeft size={16} />會議管理</button>
      <PageHead title="新增會議">
        指定論文來源，確認抓得到之後開始匯入。匯入在背景進行，可以離開這個頁面。
      </PageHead>

      <form className="vform" onSubmit={submit} noValidate>
        <fieldset className="panel vsec">
          <legend>來源</legend>
          <div className="kind-grid" role="radiogroup" aria-label="來源類型">
            {KINDS.map((k) => (
              <label key={k.v} className={`kind ${kind === k.v ? 'on' : ''}`}>
                <input type="radio" name="kind" value={k.v} checked={kind === k.v}
                  onChange={() => { setKind(k.v); setTax(k.v === 'virtual' ? 'cv' : k.v === 'aaai' ? 'aaai' : 'nlp') }} />
                <b>{k.label}</b>
                <span>{k.hint}</span>
              </label>
            ))}
          </div>

          {kind === 'virtual' && (
            <>
              <div className="quick">
                <span>快速填入</span>
                {SITES.map((s) => (
                  <button type="button" key={s.slug} className="btn btn-ghost btn-sm"
                    onClick={() => { setSite(s.site); setSlug(s.slug) }}>{s.name}</button>
                ))}
              </div>
              <div className="field-grid">
                <div className="field span-2">
                  <label htmlFor="site">網站</label>
                  <input id="site" className="input" type="url" inputMode="url" placeholder="https://neurips.cc"
                    value={site} onChange={(e) => setSite(e.target.value)}
                    onBlur={() => {
                      if (!slug && site) {
                        try { setSlug(new URL(site).hostname.replace(/^www\./, '').split('.')[0]) } catch { /* 等使用者修正 */ }
                      }
                    }} />
                </div>
                <div className="field">
                  <label htmlFor="slug">代號</label>
                  <input id="slug" className="input" placeholder="neurips" value={slug}
                    onChange={(e) => setSlug(e.target.value)} autoCapitalize="none" spellCheck={false} />
                </div>
                <div className="field">
                  <label htmlFor="year">年份</label>
                  <input id="year" className="input" inputMode="numeric" value={year}
                    onChange={(e) => setYear(e.target.value.replace(/\D/g, '').slice(0, 4))} />
                </div>
              </div>
              {input.site && input.slug && year && (
                <p className="helper">會讀取 <code>{input.site}/static/virtual/data/{input.slug}-{year}-orals-posters.json</code></p>
              )}
            </>
          )}
          {kind === 'anthology' && (
            <div className="field-grid">
              <div className="field">
                <label htmlFor="venue">Anthology 代號</label>
                <input id="venue" className="input" placeholder="acl、emnlp、naacl" value={venue}
                  onChange={(e) => setVenue(e.target.value)} autoCapitalize="none" spellCheck={false} />
              </div>
              <div className="field">
                <label htmlFor="year">年份</label>
                <input id="year" className="input" inputMode="numeric" value={year}
                  onChange={(e) => setYear(e.target.value.replace(/\D/g, '').slice(0, 4))} />
              </div>
            </div>
          )}
          {kind === 'aaai' && (
            <div className="field-grid">
              <div className="field">
                <label htmlFor="volume">卷號</label>
                <input id="volume" className="input" inputMode="numeric" placeholder="例如 2025 年為 39" value={volume}
                  onChange={(e) => setVolume(e.target.value.replace(/\D/g, ''))} />
              </div>
              <div className="field">
                <label htmlFor="year">年份</label>
                <input id="year" className="input" inputMode="numeric" value={year}
                  onChange={(e) => setYear(e.target.value.replace(/\D/g, '').slice(0, 4))} />
              </div>
            </div>
          )}

          <div className="probe-bar">
            <button type="button" className="btn btn-ghost" disabled={!sourceReady || probeM.isPending}
              onClick={() => probeM.mutate()}>
              {probeM.isPending ? <><span className="spinner" aria-hidden />檢查中…</> : <><MagnifyingGlass size={16} />檢查來源</>}
            </button>
            {probe && probe.sig !== sig && <span className="helper">來源已變更，請重新檢查</span>}
          </div>

          {probeM.error && <div className="form-err" role="alert"><WarningCircle size={16} />檢查失敗：{String(detail(probeM.error) ?? '無法連線到後端')}</div>}
          {res && !res.ok && (
            <div className="form-err" role="alert"><WarningCircle size={16} style={{ flexShrink: 0 }} />{res.error}</div>
          )}
          {res?.ok && (
            <div className="probe-ok" aria-live="polite">
              <div className="probe-title">
                <CheckCircle size={18} weight="fill" />
                {res.count != null
                  ? <>找到 <b className="num">{fmt(res.count)}</b> 篇論文</>
                  : <>找到 <b className="num">{res.issues}</b> 期論文集，篇數於匯入時取得</>}
              </div>
              <ul className="probe-facts">
                {res.types && Object.keys(res.types).length > 0 && (
                  <li>{Object.entries(res.types).map(([t, n]) => `${t} ${fmt(n)}`).join('、')}</li>
                )}
                {res.count != null && (
                  <li>{res.with_topic ? `${fmt(res.with_topic)} 篇附官方主題` : '來源沒有主題，將以 LLM 分類'}</li>
                )}
                {res.with_abstract != null && res.count != null && res.with_abstract < res.count && (
                  <li>{fmt(res.count - res.with_abstract)} 篇缺摘要，會從單篇頁面補抓</li>
                )}
                {res.volumes != null && <li>{res.volumes} 個 volume(主會、Findings、Workshop 等）</li>}
              </ul>
              {res.samples && res.samples.length > 0 && (
                <div className="samples">
                  {res.samples.map((s) => <div key={s}>{s}</div>)}
                </div>
              )}
            </div>
          )}
        </fieldset>

        {res?.ok && (
          <>
            <fieldset className="panel vsec fade-in">
              <legend>名稱與位置</legend>
              <div className="field-grid">
                <div className="field">
                  <label htmlFor="label">顯示名稱</label>
                  <input id="label" className="input" value={finalLabel} maxLength={40}
                    onChange={(e) => { setLabel(e.target.value); setTouched((t) => ({ ...t, label: true })) }} />
                  <span className="helper">出現在篩選、統計與論文卡片上</span>
                </div>
                <div className="field">
                  <label htmlFor="key">代號</label>
                  <input id="key" className="input num" value={finalKey} autoCapitalize="none" spellCheck={false}
                    aria-invalid={keyBlur && !!keyErr} aria-describedby="key-help"
                    onBlur={() => setKeyBlur(true)}
                    onChange={(e) => { setKey(e.target.value); setTouched((t) => ({ ...t, key: true })) }} />
                  {keyBlur && keyErr
                    ? <span id="key-help" className="field-err">{keyErr}</span>
                    : <span id="key-help" className="helper">管線與網址使用，建立後無法更改</span>}
                </div>
              </div>
              <details className="adv">
                <summary>資料夾位置</summary>
                <div className="field" style={{ marginTop: 10 }}>
                  <label htmlFor="root">存放 Markdown 與總表的資料夾</label>
                  <input id="root" className="input num" placeholder={autoRoot} value={root}
                    onChange={(e) => setRoot(e.target.value)} spellCheck={false} />
                  <span className="helper">留空使用 {autoRoot}。資料夾已存在時會沿用其中的快取。</span>
                </div>
              </details>
            </fieldset>

            <fieldset className="panel vsec fade-in">
              <legend>主題分類</legend>
              {!needTax ? (
                <p className="note-line">
                  <Info size={16} />
                  {res.with_topic === res.count
                    ? '每篇論文都有官方主題，直接沿用。'
                    : `沿用官方主題；缺主題的 ${fmt((res.count ?? 0) - (res.with_topic ?? 0))} 篇會由 LLM 歸入同一套主題。`}
                </p>
              ) : (
                <>
                  <p className="helper" style={{ marginBottom: 12 }}>來源沒有提供主題，請選一套頂層主題讓 LLM 分類。</p>
                  <div className="seg" role="radiogroup" aria-label="主題分類">
                    {TAX_OPTS.map((o) => (
                      <button type="button" key={o.v} role="radio" aria-checked={tax === o.v} aria-pressed={tax === o.v}
                        onClick={() => setTax(o.v)}>{o.label}</button>
                    ))}
                  </div>
                  {tax === 'custom' ? (
                    <div className="field" style={{ marginTop: 12 }}>
                      <label htmlFor="tax">主題（每行一個，至少兩個）</label>
                      <textarea id="tax" className="input textarea" rows={6} value={customTax}
                        onChange={(e) => setCustomTax(e.target.value)} placeholder={'Machine Translation\nQuestion Answering\n…'} />
                    </div>
                  ) : (
                    <div className="tax-chips">{taxList.map((t) => <span key={t} className="tag">{t}</span>)}</div>
                  )}
                </>
              )}
            </fieldset>

            <div className="panel vsec submit-sec">
              <p className="helper">
                匯入會依序抓清單、補摘要、分類、建總表、標記 LLM 相關、建立向量索引與技術標籤，最後上線。依篇數可能需要數十分鐘到數小時，過程中失敗可以從中斷處續跑。
              </p>
              {createM.error && (
                <div className="form-err" role="alert"><WarningCircle size={16} />{String(detail(createM.error) ?? '建立失敗')}</div>
              )}
              <button type="submit" className="btn btn-primary" disabled={!canSubmit || createM.isPending}>
                {createM.isPending ? <><span className="spinner" aria-hidden />建立中…</> : <><Play size={16} weight="fill" />開始匯入</>}
              </button>
            </div>
          </>
        )}
      </form>
    </div>
  )
}
