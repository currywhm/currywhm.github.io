'use client'
import { useEffect, useState } from 'react'
import { useRouter } from 'next/navigation'
import toast from 'react-hot-toast'

const ROLES = ['VIEWER', 'EDITOR', 'ADMIN'] as const

export default function AdminUsersPage() {
  const router = useRouter()
  const [users, setUsers] = useState<any[]>([])
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    fetch('/api/me').then(r => r.json()).then(u => {
      if (!u || u.role !== 'ADMIN') { toast.error('无权限'); router.push('/'); return }
    })
    fetch('/api/admin/users').then(r => r.json()).then(data => {
      setUsers(Array.isArray(data) ? data : [])
      setLoading(false)
    })
  }, [router])

  async function changeRole(userId: string, role: string) {
    const res = await fetch('/api/admin/users', {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ userId, role }),
    })
    if (res.ok) {
      setUsers(prev => prev.map(u => u.id === userId ? { ...u, role } : u))
      toast.success('权限已更新')
    } else {
      toast.error('更新失败')
    }
  }

  if (loading) return <div className="text-center py-16 text-cyber-muted font-mono">// 加载中...</div>

  return (
    <div className="max-w-4xl mx-auto">
      <h1 className="text-2xl font-bold font-mono mb-6">用户管理</h1>
      <div className="cyber-card overflow-hidden">
        <table className="w-full">
          <thead>
            <tr className="border-b border-cyber-border">
              <th className="px-4 py-3 text-left text-cyber-muted text-sm font-mono">用户</th>
              <th className="px-4 py-3 text-left text-cyber-muted text-sm font-mono">邮箱</th>
              <th className="px-4 py-3 text-left text-cyber-muted text-sm font-mono">文档</th>
              <th className="px-4 py-3 text-left text-cyber-muted text-sm font-mono">注册时间</th>
              <th className="px-4 py-3 text-left text-cyber-muted text-sm font-mono">权限</th>
            </tr>
          </thead>
          <tbody>
            {users.map(u => (
              <tr key={u.id} className="border-b border-cyber-border/50 hover:bg-cyber-surface/50">
                <td className="px-4 py-3 text-cyber-text font-medium">{u.name}</td>
                <td className="px-4 py-3 text-cyber-muted text-sm">{u.email}</td>
                <td className="px-4 py-3 text-cyber-muted text-sm">{u._count?.docs ?? 0}</td>
                <td className="px-4 py-3 text-cyber-muted text-sm">{new Date(u.createdAt).toLocaleDateString('zh-CN')}</td>
                <td className="px-4 py-3">
                  <select
                    value={u.role}
                    onChange={e => changeRole(u.id, e.target.value)}
                    className="bg-cyber-surface border border-cyber-border text-cyber-text text-sm rounded px-2 py-1 focus:outline-none focus:border-cyber-accent"
                  >
                    {ROLES.map(r => <option key={r} value={r}>{r}</option>)}
                  </select>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}
