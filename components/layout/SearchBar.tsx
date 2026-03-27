'use client'
import { useState, useCallback } from 'react'
import { useRouter } from 'next/navigation'
import { Search } from 'lucide-react'

export default function SearchBar({ initialValue = '' }: { initialValue?: string }) {
  const router = useRouter()
  const [q, setQ] = useState(initialValue)

  const handleSubmit = useCallback((e: React.FormEvent) => {
    e.preventDefault()
    if (q.trim()) router.push(`/search?q=${encodeURIComponent(q.trim())}`)
  }, [q, router])

  return (
    <form onSubmit={handleSubmit} className="relative">
      <Search className="absolute left-3 top-1/2 -translate-y-1/2 text-cyber-muted w-4 h-4" />
      <input
        type="text"
        value={q}
        onChange={e => setQ(e.target.value)}
        placeholder="搜索文档、知识..."
        className="cyber-input pl-10 pr-4"
      />
    </form>
  )
}
