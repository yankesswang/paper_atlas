import { lazy, Suspense } from 'react'
import { Navigate, Routes, Route } from 'react-router-dom'
import Layout from './components/Layout'
import { Spinner } from './components/ui'
import SearchPage from './pages/SearchPage'
import BrowsePage from './pages/BrowsePage'
import TreePage from './pages/TreePage'
import ConceptsPage from './pages/ConceptsPage'

// ECharts 與 KaTeX 筆記頁較重,按路由拆分
const MapPage = lazy(() => import('./pages/MapPage'))
const StatsPage = lazy(() => import('./pages/StatsPage'))
const PaperPage = lazy(() => import('./pages/PaperPage'))
const LibraryPage = lazy(() => import('./pages/LibraryPage'))
const CalendarPage = lazy(() => import('./pages/CalendarPage'))
const VenuesPage = lazy(() => import('./pages/VenuesPage'))
const VenueNewPage = lazy(() => import('./pages/VenueNewPage'))
const RecommendPage = lazy(() => import('./pages/RecommendPage'))
const KnowledgePage = lazy(() => import('./pages/KnowledgePage'))
const TopicPage = lazy(() => import('./pages/TopicPage'))
const TopicsPage = lazy(() => import('./pages/TopicsPage'))
const JobsPage = lazy(() => import('./pages/JobsPage'))
const XArticlesPage = lazy(() => import('./pages/XArticlesPage'))
const WritingPage = lazy(() => import('./pages/WritingPage'))
const ReposPage = lazy(() => import('./pages/ReposPage'))
const NewsPage = lazy(() => import('./pages/NewsPage'))
const SettingsPage = lazy(() => import('./pages/SettingsPage'))

const lazyEl = (el: JSX.Element) => (
  <Suspense fallback={<div className="page"><Spinner /></div>}>{el}</Suspense>
)

export default function App() {
  return (
    <Routes>
      <Route path="/login" element={<Navigate to="/" replace />} />
      <Route element={<Layout />}>
        <Route index element={<SearchPage />} />
        <Route path="browse" element={<BrowsePage />} />
        <Route path="map" element={lazyEl(<MapPage />)} />
        <Route path="tree" element={<TreePage />} />
        <Route path="concepts" element={<ConceptsPage />} />
        <Route path="concepts/:slug" element={<ConceptsPage />} />
        <Route path="stats" element={lazyEl(<StatsPage />)} />
        <Route path="paper/:conf/:id" element={lazyEl(<PaperPage />)} />
        <Route path="notes" element={lazyEl(<LibraryPage key="notes" notes />)} />
        <Route path="library" element={lazyEl(<LibraryPage />)} />
        <Route path="recommend" element={lazyEl(<RecommendPage />)} />
        <Route path="knowledge" element={lazyEl(<KnowledgePage />)} />
        <Route path="knowledge/topic/:tid" element={lazyEl(<TopicPage />)} />
        <Route path="topics" element={lazyEl(<TopicsPage />)} />
        <Route path="topics/:tid" element={lazyEl(<TopicsPage />)} />
        <Route path="fusions" element={lazyEl(<TopicsPage />)} />
        <Route path="fusions/:tid" element={lazyEl(<TopicsPage />)} />
        <Route path="calendar" element={lazyEl(<CalendarPage />)} />
        <Route path="venues" element={lazyEl(<VenuesPage />)} />
        <Route path="venues/new" element={lazyEl(<VenueNewPage />)} />
        <Route path="digest" element={lazyEl(<NewsPage digest />)} />
        <Route path="news" element={lazyEl(<NewsPage />)} />
        <Route path="news/:id" element={lazyEl(<NewsPage />)} />
        <Route path="repos" element={lazyEl(<ReposPage />)} />
        <Route path="repos/:owner/:name" element={lazyEl(<ReposPage />)} />
        <Route path="jobs" element={lazyEl(<JobsPage />)} />
        <Route path="x-articles" element={lazyEl(<XArticlesPage />)} />
        <Route path="writing" element={lazyEl(<WritingPage />)} />
        <Route path="settings" element={lazyEl(<SettingsPage />)} />
      </Route>
    </Routes>
  )
}
