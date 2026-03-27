'use client'
import { useState } from 'react'
import { Bookmark } from 'lucide-react'
import toast from 'react-hot-toast'

export default function BookmarkButton({ docId, initial, bookmarked }: { docId: string; initial: number; bookmarked: boolean }) {
  const [count, setCount] = useState(initial)
  const [isBookmarked, setIsBookmarked] = useState(bookmarked)
  const [loading, setLoading] = useState(false)

  async function toggle() {
    setLoading(true)
    try {
      const res = await fetch(`/api/docs/${docId}/bookmark`, { method: 'POST' })
      if (res.status === 401) { toast.error('请先登录'); return }
      const data = await res.json()
      setIsBookmarked(data.bookmarked)
      setCount(c => data.bookmarked ? c + 1 : c - 1)
      if (data.bookmarked) toast.success('已收藏')
    } finally {
      setLoading(false)
    }
  }

  return (
    <button
      onClick={toggle}
      disabled={loading}
      className="flex items-center gap-1.5 px-3 py-1.5 rounded-md border text-sm transition-all disabled:opacity-50"
      style={{
        borderColor: isBookmarked ? 'rgba(245,158,11,0.5)' : 'var(--color-border)',
        color: isBookmarked ? '#f59e0b' : 'var(--color-muted)',
        background: isBookmarked ? 'rgba(245,158,11,0.1)' : 'transparent',
      }}
    >
      <Bookmark className={`w-4 h-4 ${isBookmarked ? 'fill-current' : ''}`} />
      {count > 0 && count}
    </button>
  )
}
