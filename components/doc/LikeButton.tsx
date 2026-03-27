'use client'
import { useState } from 'react'
import { Heart } from 'lucide-react'
import toast from 'react-hot-toast'
import { cn } from '@/lib/utils'

export default function LikeButton({ docId, initial, liked }: { docId: string; initial: number; liked: boolean }) {
  const [count, setCount] = useState(initial)
  const [isLiked, setIsLiked] = useState(liked)
  const [loading, setLoading] = useState(false)

  async function toggle() {
    setLoading(true)
    try {
      const res = await fetch(`/api/docs/${docId}/like`, { method: 'POST' })
      if (res.status === 401) { toast.error('请先登录'); return }
      const data = await res.json()
      setIsLiked(data.liked)
      setCount(data.count)
    } catch {
      toast.error('操作失败')
    } finally {
      setLoading(false)
    }
  }

  return (
    <button
      onClick={toggle}
      disabled={loading}
      className={cn(
        'flex items-center gap-1.5 px-3 py-1.5 rounded-md border text-sm transition-all',
        isLiked
          ? 'border-red-500/50 text-red-400 bg-red-500/10'
          : 'border-cyber-border text-cyber-muted hover:border-red-500/50 hover:text-red-400'
      )}
    >
      <Heart className={cn('w-4 h-4', isLiked && 'fill-current')} />
      {count}
    </button>
  )
}
