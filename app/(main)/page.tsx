import { Suspense } from 'react'
import DocCard from '@/components/doc/DocCard'
import SearchBar from '@/components/layout/SearchBar'

async function getDocs(page = 1) {
  const base = process.env.NEXTAUTH_URL || 'http://localhost:3000'
  const res = await fetch(`${base}/api/docs?page=${page}&limit=12`, { cache: 'no-store' })
  if (!res.ok) return { docs: [], total: 0, pages: 0 }
  return res.json()
}

export default async function HomePage({ searchParams }: { searchParams: { page?: string } }) {
  const page = parseInt(searchParams.page || '1')
  const { docs, total, pages } = await getDocs(page)

  return (
    <div>
      <div className="mb-10 text-center">
        <h1 className="text-4xl font-bold font-mono mb-2">
          <span className="text-cyber-accent">WIKI</span>
          <span className="text-cyber-text">BLOG</span>
        </h1>
        <p className="text-cyber-muted mb-6">知识共享 · 协作创作 · 智能搜索</p>
        <div className="max-w-xl mx-auto">
          <SearchBar />
        </div>
      </div>

      {docs.length === 0 ? (
        <div className="text-center py-24 text-cyber-muted">
          <p className="text-lg font-mono">// 暂无文档</p>
          <p className="text-sm mt-2">成为第一个发布内容的人</p>
        </div>
      ) : (
        <>
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
            {docs.map((doc: any) => (
              <DocCard key={doc.id} doc={doc} />
            ))}
          </div>
          {pages > 1 && (
            <div className="flex justify-center gap-2 mt-10">
              {Array.from({ length: pages }, (_, i) => i + 1).map(p => (
                <a
                  key={p}
                  href={`?page=${p}`}
                  className={`px-3 py-1 rounded font-mono text-sm border transition-colors ${
                    p === page
                      ? 'border-cyber-accent text-cyber-accent bg-cyber-accent/10'
                      : 'border-cyber-border text-cyber-muted hover:border-cyber-accent hover:text-cyber-accent'
                  }`}
                >
                  {p}
                </a>
              ))}
            </div>
          )}
        </>
      )}
    </div>
  )
}
