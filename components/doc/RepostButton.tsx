'use client'
import { useState } from 'react'
import { Repeat2 } from 'lucide-react'
import toast from 'react-hot-toast'
import { cn } from '@/lib/utils'

export default function RepostButton({ docId, initial, reposted }: { docId: string; initial: number; reposted: boolean }) {
  const [count, setCount] = useState(initial)
  const [isReposted, setIsReposted] = useState(reposted)
  const [loading, setLoading] = useState(false)

  async function toggle() {
    setLoading(true)
    try {
      const res = await fetch(`/api/docs/${docId}/repost`, { method: 'POST' })
      if (res.status === 401) { toast.error('请先登录'); return }
      const data = await res.json()
      setIsReposted(data.reposted)
      setCount(c => data.reposted ? c + 1 : c - 1)
      if (data.reposted) toast.success('已转发')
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
        borderColor: isReposted ? 'rgba(16,185,129,0.5)' : 'var(--color-border)',
        color: isReposted ? '#10b981' : 'var(--color-muted)',
        background: isReposted ? 'rgba(16,185,129,0.1)' : 'transparent',
      }}
    >
      <Repeat2 className="w-4 h-4" />
      {count > 0 && count}
    </button>
  )
}
