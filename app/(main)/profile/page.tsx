'use client'
import { useEffect, useState } from 'react'
import { useRouter } from 'next/navigation'
import Link from 'next/link'
import toast from 'react-hot-toast'

export default function ProfilePage() {
  const router = useRouter()
  const [user, setUser] = useState<any>(null)
  const [docs, setDocs] = useState<any[]>([])
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    fetch('/api/me').then(r => r.json()).then(u => {
      if (!u) { router.push('/login'); return }
      setUser(u)
      return fetch('/api/docs/mine').then(r => r.json()).then(d => setDocs(Array.isArray(d) ? d : []))
    }).finally(() => setLoading(false))
  }, [router])

  async function logout() {
    await fetch('/api/auth/logout', { method: 'POST' })
    router.push('/')
    router.refresh()
  }

  if (loading) return <div className="text-center py-16 text-cyber-muted font-mono">// 加载中...</div>
  if (!user) return null

  return (
    <div className="max-w-4xl mx-auto">
      <div className="cyber-card p-6 mb-8 flex items-center justify-between">
        <div className="flex items-center gap-4">
          <div className="w-16 h-16 rounded-full bg-cyber-accent/20 border-2 border-cyber-accent flex items-center justify-center text-2xl font-bold text-cyber-accent">
            {user.name[0].toUpperCase()}
          </div>
          <div>
            <h1 className="text-xl font-bold text-cyber-text">{user.name}</h1>
            <p className="text-cyber-muted text-sm">{user.email}</p>
            <span className="cyber-tag mt-1 inline-block">{user.role}</span>
          </div>
        </div>
        <div className="flex gap-3">
          {(user.role === 'EDITOR' || user.role === 'ADMIN') && (
            <Link href="/editor" className="cyber-btn-primary text-sm">+ 新建文档</Link>
          )}
          {user.role === 'ADMIN' && (
            <Link href="/admin/users" className="cyber-btn-ghost text-sm">用户管理</Link>
          )}
          <button onClick={logout} className="cyber-btn-ghost text-sm text-cyber-danger border-cyber-danger/30 hover:border-cyber-danger">退出</button>
        </div>
      </div>

      <h2 className="text-lg font-semibold font-mono mb-4">我的文档</h2>
      {docs.length === 0 ? (
        <p className="text-cyber-muted text-center py-8">暂无文档</p>
      ) : (
        <div className="space-y-3">
          {docs.map((doc: any) => (
            <div key={doc.id} className="cyber-card p-4 flex items-center justify-between">
              <div>
                <Link href={`/docs/${doc.slug}`} className="font-medium text-cyber-text hover:text-cyber-accent transition-colors">{doc.title}</Link>
                <p className="text-xs text-cyber-muted mt-1">{doc.status === 'PUBLISHED' ? '已发布' : '草稿'} · {new Date(doc.createdAt).toLocaleDateString('zh-CN')}</p>
              </div>
              <Link href={`/editor/${doc.id}`} className="cyber-btn-ghost text-xs">编辑</Link>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
