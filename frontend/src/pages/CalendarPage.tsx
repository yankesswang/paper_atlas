import { useEffect, useMemo, useRef, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import { ArrowSquareOut, CalendarBlank, CalendarX, CaretLeft, CaretRight, MapPin } from '@phosphor-icons/react'
import { getCalendar } from '../api/client'
import { Empty, ErrorState, TextSkeleton } from '../components/ui'
import type { CalConf, Milestone, MilestoneKind } from '../types'
import { AutoCrumbs } from '../components/Crumbs'

type EvKind = MilestoneKind | 'conf'
interface Ev { conf: CalConf; kind: EvKind; at: Date; end?: Date; comment: string }

const KIND_TEXT: Record<EvKind, string> = {
  abstract: '摘要截止', paper: '論文截止', rebuttal: 'Rebuttal 截止', decision: '結果公布', conf: '會議舉行',
}
const KIND_CLS: Record<EvKind, string> = {
  abstract: 'tag-acc', paper: 'tag-acc', rebuttal: '', decision: '', conf: 'tag-ok',
}
const WEEK = ['日', '一', '二', '三', '四', '五', '六']
const DAY = 86_400_000
const isSubmit = (m: Milestone) => m.kind === 'abstract' || m.kind === 'paper'
const TZ = Intl.DateTimeFormat().resolvedOptions().timeZone

// 'YYYY-MM-DD' 視為當地日期（會期沒有時區）
const localDate = (s: string) => { const [y, m, d] = s.split('-').map(Number); return new Date(y, m - 1, d) }
const pad = (n: number) => String(n).padStart(2, '0')

function fmtDay(d: Date, now: Date) {
  const md = `${d.getMonth() + 1}/${d.getDate()}`
  return `${d.getFullYear() !== now.getFullYear() ? `${d.getFullYear()}/` : ''}${md}（${WEEK[d.getDay()]}）`
}
const fmtTime = (d: Date) => `${pad(d.getHours())}:${pad(d.getMinutes())}`
const fmtWhen = (d: Date, now: Date) => `${fmtDay(d, now)}${fmtTime(d)}`

function fmtRange(c: CalConf, now: Date) {
  if (!c.start) return c.date_text || '日期待公布'
  const s = localDate(c.start)
  const e = c.end ? localDate(c.end) : s
  const y = s.getFullYear() !== now.getFullYear() ? `${s.getFullYear()}/` : ''
  if (+s === +e) return `${y}${s.getMonth() + 1}/${s.getDate()}`
  const tail = s.getMonth() === e.getMonth() ? `${e.getDate()}` : `${e.getMonth() + 1}/${e.getDate()}`
  return `${y}${s.getMonth() + 1}/${s.getDate()}–${tail}`
}

function useNow(ms = 60_000) {
  const [now, setNow] = useState(() => new Date())
  useEffect(() => {
    const t = window.setInterval(() => setNow(new Date()), ms)
    return () => window.clearInterval(t)
  }, [ms])
  return now
}

function Countdown({ at, now }: { at: Date; now: Date }) {
  const left = +at - +now
  const days = Math.floor(left / DAY)
  const hours = Math.floor((left % DAY) / 3_600_000)
  const mins = Math.floor((left % 3_600_000) / 60_000)
  const cls = days < 3 ? 'cd cd-hot' : days < 14 ? 'cd cd-near' : 'cd'
  return (
    <div className={cls} aria-label={days ? `剩 ${days} 天 ${hours} 小時` : `剩 ${hours} 小時 ${mins} 分`}>
      {days > 0
        ? <><b className="num">{days}</b><span>天</span><small className="num">{hours} 小時</small></>
        : <><b className="num">{hours}</b><span>小時</span><small className="num">{mins} 分</small></>}
    </div>
  )
}

function Ranks({ c }: { c: CalConf }) {
  return (
    <>
      {c.rank.ccf && c.rank.ccf !== 'N' && <span className="tag tag-plain">CCF {c.rank.ccf}</span>}
      {c.rank.core && c.rank.core !== 'N' && <span className="tag tag-plain">CORE {c.rank.core}</span>}
    </>
  )
}

function LibTag({ c }: { c: CalConf }) {
  if (!c.library) return null
  return (
    <Link className="tag tag-ok" to={`/browse?confs=${encodeURIComponent(c.library)}`} title="論文庫已收錄這一屆，點擊瀏覽">
      已收錄
    </Link>
  )
}

function ConfMeta({ c, now }: { c: CalConf; now: Date }) {
  return (
    <span className="cal-meta">
      <span><CalendarBlank size={14} />{fmtRange(c, now)}</span>
      {c.place && <span><MapPin size={14} />{c.place}</span>}
    </span>
  )
}

function SiteLink({ c }: { c: CalConf }) {
  if (!c.link) return null
  return (
    <a className="btn btn-quiet btn-sm" href={c.link} target="_blank" rel="noreferrer" aria-label={`${c.name} ${c.year} 官網`}>
      官網<ArrowSquareOut size={14} />
    </a>
  )
}

function DeadlineRow({ c, next, rest, now }: { c: CalConf; next: Milestone; rest: Milestone[]; now: Date }) {
  const at = new Date(next.at!)
  return (
    <li className="dl-row">
      <Countdown at={at} now={now} />
      <div className="dl-main">
        <div className="dl-title">
          <b>{c.name} {c.year}</b>
          <Ranks c={c} />
          <LibTag c={c} />
        </div>
        <p className="dl-full">{c.full}</p>
        <ConfMeta c={c} now={now} />
      </div>
      <div className="dl-when">
        <div className="dl-next">
          <span className={`tag ${KIND_CLS[next.kind]}`}>{KIND_TEXT[next.kind]}</span>
          <b className="num">{fmtWhen(at, now)}</b>
        </div>
        {next.comment && <p className="dl-note">{next.comment}</p>}
        {rest.slice(0, 2).map((m, i) => (
          <p key={i} className="dl-sub">
            {KIND_TEXT[m.kind]}<span className="num">{fmtWhen(new Date(m.at!), now)}</span>
          </p>
        ))}
        <SiteLink c={c} />
      </div>
    </li>
  )
}

function DeadlinesView({ confs, now }: { confs: CalConf[]; now: Date }) {
  const { upcoming, tbd, waiting } = useMemo(() => {
    const today = new Date(now.getFullYear(), now.getMonth(), now.getDate())
    const upcoming: { c: CalConf; next: Milestone; rest: Milestone[] }[] = []
    const tbd: CalConf[] = []
    const waiting: { c: CalConf; next?: Milestone }[] = []
    for (const c of confs) {
      const sub = c.milestones.filter(isSubmit)
      const future = sub.filter((m) => m.at && +new Date(m.at) > +now).sort((a, b) => +new Date(a.at!) - +new Date(b.at!))
      const ended = c.end ? localDate(c.end) < today : false
      if (future.length) upcoming.push({ c, next: future[0], rest: future.slice(1) })
      else if (ended) continue
      else if (!sub.some((m) => m.at)) tbd.push(c)
      else {
        const next = c.milestones
          .filter((m) => !isSubmit(m) && m.at && +new Date(m.at) > +now)
          .sort((a, b) => +new Date(a.at!) - +new Date(b.at!))[0]
        waiting.push({ c, next })
      }
    }
    const byStart = (a: CalConf, b: CalConf) => (a.start ?? '9999').localeCompare(b.start ?? '9999')
    upcoming.sort((a, b) => +new Date(a.next.at!) - +new Date(b.next.at!))
    tbd.sort(byStart)
    waiting.sort((a, b) => byStart(a.c, b.c))
    return { upcoming, tbd, waiting }
  }, [confs, now])

  const soon = upcoming.filter((u) => +new Date(u.next.at!) - +now < 30 * DAY).length

  return (
    <>
      <section className="cal-sec">
        <h2 className="section-title">即將截稿<span className="num">{upcoming.length}</span>
          {soon > 0 && <span className="cal-hint">未來 30 天內 {soon} 個</span>}
        </h2>
        {upcoming.length
          ? <ul className="panel dl-list">{upcoming.map((u) => <DeadlineRow key={u.c.id} {...u} now={now} />)}</ul>
          : <Empty icon={<CalendarX size={22} />} title="這個領域目前沒有開放投稿的會議">換個領域看看，或查看下方即將公布截止日的會議。</Empty>}
      </section>

      {waiting.length > 0 && (
        <section className="cal-sec">
          <h2 className="section-title">已截稿，等待會期<span className="num">{waiting.length}</span></h2>
          <ul className="panel mini-list">
            {waiting.map(({ c, next }) => (
              <li key={c.id} className="mini-row">
                <div className="mini-name"><b>{c.name} {c.year}</b><LibTag c={c} /></div>
                <ConfMeta c={c} now={now} />
                <span className="mini-next">
                  {next ? <>{KIND_TEXT[next.kind]}<span className="num">{fmtWhen(new Date(next.at!), now)}</span></> : ''}
                </span>
                <SiteLink c={c} />
              </li>
            ))}
          </ul>
        </section>
      )}

      {tbd.length > 0 && (
        <section className="cal-sec">
          <h2 className="section-title">截止日待公布<span className="num">{tbd.length}</span></h2>
          <ul className="panel mini-list">
            {tbd.map((c) => (
              <li key={c.id} className="mini-row">
                <div className="mini-name"><b>{c.name} {c.year}</b><Ranks c={c} /></div>
                <ConfMeta c={c} now={now} />
                <span className="mini-next" />
                <SiteLink c={c} />
              </li>
            ))}
          </ul>
        </section>
      )}
    </>
  )
}

function TimelineView({ confs, now }: { confs: CalConf[]; now: Date }) {
  const months = useMemo(() => {
    const from = new Date(now.getFullYear(), now.getMonth(), 1)
    const to = new Date(now.getFullYear(), now.getMonth() + 12, 1)
    const evs: Ev[] = []
    for (const c of confs) {
      for (const m of c.milestones) if (m.at) evs.push({ conf: c, kind: m.kind, at: new Date(m.at), comment: m.comment })
      if (c.start) evs.push({ conf: c, kind: 'conf', at: localDate(c.start), end: c.end ? localDate(c.end) : undefined, comment: '' })
    }
    const inRange = evs.filter((e) => e.at >= from && e.at < to).sort((a, b) => +a.at - +b.at)
    const map = new Map<string, Ev[]>()
    for (const e of inRange) {
      const k = `${e.at.getFullYear()}-${e.at.getMonth()}`
      map.set(k, [...(map.get(k) ?? []), e])
    }
    return [...map.entries()].map(([k, list]) => {
      const [y, m] = k.split('-').map(Number)
      return { y, m, list }
    })
  }, [confs, now])

  if (!months.length) {
    return <Empty icon={<CalendarX size={22} />} title="未來一年沒有排定的時程">換個領域看看。</Empty>
  }

  return (
    <div className="tl">
      {months.map(({ y, m, list }) => {
        const isThis = y === now.getFullYear() && m === now.getMonth()
        const todayAt = isThis ? list.findIndex((e) => +e.at > +now) : -1
        return (
          <section key={`${y}-${m}`} className="tl-month">
            <h2 className="tl-head"><span className="num">{y}</span> 年 <span className="num">{m + 1}</span> 月</h2>
            <ul className="panel tl-list">
              {list.map((e, i) => (
                <TimelineItem key={i} e={e} now={now} showToday={i === todayAt} />
              ))}
              {isThis && todayAt === -1 && <li className="tl-today" aria-label="今天"><span>今天</span></li>}
            </ul>
          </section>
        )
      })}
    </div>
  )
}

function TimelineItem({ e, now, showToday }: { e: Ev; now: Date; showToday: boolean }) {
  const past = +(e.end ?? e.at) + (e.kind === 'conf' ? DAY : 0) < +now
  const c = e.conf
  return (
    <>
      {showToday && <li className="tl-today" aria-label="今天"><span>今天</span></li>}
      <li className={`tl-row${past ? ' tl-past' : ''}`}>
        <span className="tl-date num">
          {e.kind === 'conf' ? fmtRange(c, now) : fmtDay(e.at, now)}
          {e.kind !== 'conf' && <small>{fmtTime(e.at)}</small>}
        </span>
        <span className={`tag ${KIND_CLS[e.kind]}`}>{KIND_TEXT[e.kind]}</span>
        <span className="tl-name">
          <b>{c.name} {c.year}</b>
          <span>{e.kind === 'conf' ? c.place : e.comment}</span>
        </span>
        <LibTag c={c} />
      </li>
    </>
  )
}

const dayKey = (d: Date) => `${d.getFullYear()}-${d.getMonth()}-${d.getDate()}`
const SHORT: Record<EvKind, string> = { abstract: '摘要', paper: '論文', rebuttal: 'Rebuttal', decision: '結果', conf: '' }
const evCls = (k: EvKind) => (k === 'conf' ? 'mc-conf' : k === 'abstract' || k === 'paper' ? 'mc-dl' : 'mc-misc')
const sameDay = (a: Date, b: Date) => dayKey(a) === dayKey(b)

const ymKey = (d: Date) => `${d.getFullYear()}-${pad(d.getMonth() + 1)}`
const ymdKey = (d: Date) => `${ymKey(d)}-${pad(d.getDate())}`

function MonthView({ confs, now, month, day, onNav }: {
  confs: CalConf[]; now: Date; month: string; day: string
  onNav: (month: string, day: string) => void
}) {
  const ok = /^\d{4}-\d{2}$/.test(month)
  const y = ok ? Number(month.slice(0, 4)) : now.getFullYear()
  const m = ok ? Number(month.slice(5)) - 1 : now.getMonth()
  const isThisMonth = y === now.getFullYear() && m === now.getMonth()
  const [sel, setSel] = useState<Date | null>(() => {
    if (/^\d{4}-\d{2}-\d{2}$/.test(day)) {
      const d = localDate(day)
      if (d.getFullYear() === y && d.getMonth() === m) return d
    }
    return isThisMonth ? now : null
  })
  const detailRef = useRef<HTMLElement>(null)

  const first = new Date(y, m, 1)
  const weeks = Math.ceil((first.getDay() + new Date(y, m + 1, 0).getDate()) / 7)
  const days = Array.from({ length: weeks * 7 }, (_, i) => new Date(y, m, 1 - first.getDay() + i))

  const byDay = useMemo(() => {
    const from = days[0]
    const to = new Date(y, m, days.length - first.getDay() + 1)
    const map = new Map<string, Ev[]>()
    const add = (d: Date, e: Ev) => {
      if (d < from || d >= to) return
      const k = dayKey(d)
      map.set(k, [...(map.get(k) ?? []), e])
    }
    for (const c of confs) {
      for (const ms of c.milestones) {
        if (ms.at) { const at = new Date(ms.at); add(at, { conf: c, kind: ms.kind, at, comment: ms.comment }) }
      }
      if (c.start) {
        const s = localDate(c.start)
        const e = c.end ? localDate(c.end) : s
        const ev: Ev = { conf: c, kind: 'conf', at: s, end: e, comment: '' }
        for (let d = new Date(s); d <= e; d.setDate(d.getDate() + 1)) add(new Date(d), ev)
      }
    }
    // 投稿截止最重要，其次會議，Rebuttal 與結果公布最後
    const rank = (k: EvKind) => (k === 'abstract' || k === 'paper' ? 0 : k === 'conf' ? 1 : 2)
    for (const list of map.values()) list.sort((a, b) => rank(a.kind) - rank(b.kind) || +a.at - +b.at)
    return map
    // days 由 y、m 決定
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [confs, y, m])

  const go = (delta: number) => onNav(ymKey(new Date(y, m + delta, 1)), '')
  const pick = (d: Date) => {
    // 點到灰色的上／下個月日期：直接切到那個月並選取該日
    if (d.getMonth() !== m) { onNav(ymKey(d), ymdKey(d)); return }
    setSel(d)
    // 窄螢幕詳情在月曆下方，點完捲過去；寬螢幕詳情在右側，不用捲
    if (window.matchMedia('(max-width: 1100px)').matches) {
      requestAnimationFrame(() => detailRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' }))
    }
  }
  const selList = sel ? byDay.get(dayKey(sel)) ?? [] : []

  return (
    <div className="mc">
      <div className="mc-bar">
        <h2 className="tl-head"><span className="num">{y}</span> 年 <span className="num">{m + 1}</span> 月
          {isThisMonth && <span className="tag tag-acc mc-this">本月</span>}</h2>
        <div className="mc-nav">
          <span className="mc-legend">
            <i className="mc-dl" />截止<i className="mc-conf" />會議<i className="mc-misc" />其他
          </span>
          <button className="icon-btn" onClick={() => go(-1)} aria-label="上個月"><CaretLeft size={16} /></button>
          {!isThisMonth && <button className="btn btn-ghost btn-sm" onClick={() => onNav('', '')}>回到本月</button>}
          <button className="icon-btn" onClick={() => go(1)} aria-label="下個月"><CaretRight size={16} /></button>
        </div>
      </div>

      <div className="mc-body">
      <div className="panel mc-grid">
        {WEEK.map((w) => <div key={w} className="mc-wd" aria-hidden>{w}</div>)}
        {days.map((d) => {
          const list = byDay.get(dayKey(d)) ?? []
          const out = d.getMonth() !== m
          const today = sameDay(d, now)
          return (
            <button key={dayKey(d)} type="button"
              className={`mc-day${out ? ' mc-out' : ''}${today ? ' mc-today' : ''}`}
              aria-pressed={!!sel && sameDay(sel, d)}
              aria-label={`${d.getMonth() + 1} 月 ${d.getDate()} 日${today ? '（今天）' : ''}，${list.length ? `${list.length} 個事件` : '沒有事件'}`}
              onClick={() => pick(d)}>
              <span className="mc-num num">{d.getDate()}</span>
              <span className="mc-evs">
                {list.slice(0, 3).map((e, i) => (
                  <span key={i} className={`mc-ev ${evCls(e.kind)}`} title={`${e.conf.name} ${e.conf.year} ${KIND_TEXT[e.kind]}`}>
                    {e.conf.name}{SHORT[e.kind] && ` ${SHORT[e.kind]}`}
                  </span>
                ))}
                {list.length > 3 && <span className="mc-more">還有 {list.length - 3} 個</span>}
              </span>
              <span className="mc-dots" aria-hidden>
                {list.slice(0, 4).map((e, i) => <i key={i} className={evCls(e.kind)} />)}
              </span>
            </button>
          )
        })}
      </div>

      <section className="mc-detail" aria-live="polite" ref={detailRef}>
        {sel ? (
          <>
            <h3 className="section-title">{sel.getMonth() + 1} 月 {sel.getDate()} 日（{WEEK[sel.getDay()]}）
              <span className="num">{selList.length}</span></h3>
            {selList.length
              ? <ul className="panel tl-list">{selList.map((e, i) => <TimelineItem key={i} e={e} now={now} showToday={false} />)}</ul>
              : <p className="mc-empty">這天沒有截止或會議。</p>}
          </>
        ) : <p className="mc-empty">點選日期，查看當天的截止與會議。</p>}
      </section>
      </div>
    </div>
  )
}

export default function CalendarPage() {
  const [sp, setSp] = useSearchParams()
  const v = sp.get('view')
  const view = v === 'timeline' || v === 'month' ? v : 'deadlines'
  const group = sp.get('group') ?? ''
  const now = useNow()
  const q = useQuery({ queryKey: ['calendar'], queryFn: getCalendar, staleTime: 30 * 60_000 })

  const setMany = (kv: Record<string, string>) => {
    const next = new URLSearchParams(sp)
    for (const [k, v] of Object.entries(kv)) {
      if (v) next.set(k, v)
      else next.delete(k)
    }
    setSp(next, { replace: true })
  }
  const set = (k: string, v: string) => setMany({ [k]: v })

  const confs = useMemo(
    () => (q.data?.conferences ?? []).filter((c) => !group || c.group === group),
    [q.data, group],
  )
  const fetched = q.data ? new Date(q.data.fetched) : null

  return (
    <div className="page">
      <AutoCrumbs />
      <header className="page-head">
        <h1>會議時程</h1>
        <p>主要 AI 會議的投稿截止與會期。時間已換算為你的時區（{TZ}），倒數每分鐘更新。</p>
      </header>

      <div className="toolbar cal-toolbar">
        <div className="fchips" role="group" aria-label="領域">
          <button aria-pressed={!group} onClick={() => set('group', '')}>全部</button>
          {Object.entries(q.data?.groups ?? {}).map(([k, label]) => (
            <button key={k} aria-pressed={group === k} onClick={() => set('group', group === k ? '' : k)}>{label}</button>
          ))}
        </div>
        <div className="seg" role="group" aria-label="檢視方式">
          <button aria-pressed={view === 'deadlines'} onClick={() => set('view', '')}>截稿倒數</button>
          <button aria-pressed={view === 'month'} onClick={() => set('view', 'month')}>月曆</button>
          <button aria-pressed={view === 'timeline'} onClick={() => set('view', 'timeline')}>時間軸</button>
        </div>
      </div>

      {q.isLoading && <div className="panel" style={{ padding: 20 }}><TextSkeleton lines={8} /></div>}
      {q.error && <ErrorState error={q.error} onRetry={() => q.refetch()} />}

      {q.data && view === 'deadlines' && <DeadlinesView confs={confs} now={now} />}
      {q.data && view === 'timeline' && <TimelineView confs={confs} now={now} />}
      {q.data && view === 'month' && (
        <MonthView key={sp.get('m') ?? ''} confs={confs} now={now} month={sp.get('m') ?? ''} day={sp.get('d') ?? ''}
          onNav={(m, d) => setMany({ m, d })} />
      )}

      {q.data && (
        <p className="footnote">
          資料來源：<a href={q.data.source} target="_blank" rel="noreferrer">ccfddl</a>（社群維護的會議截止日清單），
          {fetched && `${fetched.getMonth() + 1}/${fetched.getDate()} ${fmtTime(fetched)} 取得`}
          {q.data.stale && '；目前連不到來源，顯示的是上次取得的資料'}。
          實際截止時間請以各會議官網公告為準。
        </p>
      )}
    </div>
  )
}
