import { Navigate, useParams } from 'react-router-dom'
import { topicHref } from '../api/client'

// 舊網址 /knowledge/topic/:tid → 新的主題整合頁
export default function TopicPage() {
  const { tid = '' } = useParams()
  return <Navigate to={topicHref(tid)} replace />
}
