'use client'
import { useEffect, useState, useCallback } from 'react'
import { useSearchParams } from 'next/navigation'
import Link from 'next/link'
import SearchBar from '@/components/layout/SearchBar'

export default function SearchPage() {
  const searchParams = useSearchParams()
  const q = searchParams.get('q') || ''
  const [results, setResults] = useState<any[]>([])
  const [total, setTotal] = useState(0)
  const [loading, setLoading] = useState(false)

  const doSearch = useCallback(async (query: string) => {
    if (!query.trim()) { setResults([]); setTotal(0); return }
    setLoading(true)
    try {
      const res = await fetch(`/api/search?q=${encodeURIComponent(query)}`)
      const data = await res.json()
      setResults(data.hits || [])
      setTotal(data.totalHits || 0)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { doSearch(q) }, [q, doSearch])

  return (
    <div className="max-w-3xl mx-auto">
      <div className="mb-8">
        <SearchBar initialValue={q} />
        {q && (
          <p className="text-cyber-muted text-sm mt-3 font-mono">
            {loading ? '搜索中...' : `找到 ${total} 条结果 — "${q}"`}
          </p>
        )}
      </div>

      {!loading && results.length === 0 && q && (
        <div className="text-center py-16 text-cyber-muted">
          <p className="font-mono text-lg">// 未找到相关内容</p>
          <p className="text-sm mt-2">尝试换一个关键词</p>
        </div>
      )}

      <div className="space-y-4">
        {results.map((hit: any) => (
          <Link key={hit.id} href={`/docs/${hit.slug}`} className="block cyber-card p-5 hover:border-cyber-accent/50 transition-colors group">
            <h3
              className="text-lg font-semibold text-cyber-text group-hover:text-cyber-accent transition-colors mb-2"
              dangerouslySetInnerHTML={{ __html: hit._formatted?.title || hit.title }}
            />
            {hit._formatted?.content && (
              <p
                className="text-cyber-muted text-sm leading-relaxed line-clamp-3"
                dangerouslySetInnerHTML={{ __html: hit._formatted.content }}
              />
            )}
            <div className="flex gap-2 mt-3">
              {(hit.tags || []).map((t: string) => (
                <span key={t} className="cyber-tag">{t}</span>
              ))}
            </div>
          </Link>
        ))}
      </div>
    </div>
  )
}
