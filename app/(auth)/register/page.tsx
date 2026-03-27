'use client'
import { useState } from 'react'
import { useRouter } from 'next/navigation'
import Link from 'next/link'
import toast from 'react-hot-toast'

export default function RegisterPage() {
  const router = useRouter()
  const [form, setForm] = useState({ name: '', email: '', password: '' })
  const [loading, setLoading] = useState(false)

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault()
    setLoading(true)
    try {
      const res = await fetch('/api/auth/register', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(form),
      })
      const data = await res.json()
      if (!res.ok) { toast.error(data.error); return }
      toast.success('注册成功')
      router.push('/')
      router.refresh()
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="min-h-screen flex items-center justify-center px-4">
      <div className="w-full max-w-md">
        <div className="text-center mb-8">
          <h1 className="text-3xl font-bold font-mono" style={{ color: 'var(--color-accent)' }}>CIB<span style={{ color: 'var(--color-text)' }}>WIKI</span></h1>
          <p className="mt-2 text-sm" style={{ color: 'var(--color-muted)' }}>知识共享平台</p>
        </div>
        <div className="p-8 rounded-xl" style={{ background: 'var(--color-card)', border: '1px solid var(--color-border)' }}>
          <h2 className="text-xl font-semibold mb-6" style={{ color: 'var(--color-text)' }}>创建账户</h2>
          <form onSubmit={handleSubmit} className="space-y-4">
            <div>
              <label className="block text-sm mb-1" style={{ color: 'var(--color-muted)' }}>用户名</label>
              <input
                type="text" required minLength={2}
                className="cyber-input"
                value={form.name}
                onChange={e => setForm(f => ({ ...f, name: e.target.value }))}
                placeholder="你的名字"
              />
            </div>
            <div>
              <label className="block text-sm text-cyber-muted mb-1">邮箱</label>
              <input
                type="email" required
                className="cyber-input"
                value={form.email}
                onChange={e => setForm(f => ({ ...f, email: e.target.value }))}
                placeholder="you@example.com"
              />
            </div>
            <div>
              <label className="block text-sm text-cyber-muted mb-1">密码</label>
              <input
                type="password" required minLength={6}
                className="cyber-input"
                value={form.password}
                onChange={e => setForm(f => ({ ...f, password: e.target.value }))}
                placeholder="至少6位"
              />
            </div>
            <button type="submit" disabled={loading} className="cyber-btn-primary w-full mt-2 disabled:opacity-50">
              {loading ? '注册中...' : '创建账户'}
            </button>
          </form>
          <p className="text-center text-sm text-cyber-muted mt-6">
            已有账户？{' '}
            <Link href="/login" className="text-cyber-accent hover:underline">立即登录</Link>
          </p>
        </div>
      </div>
    </div>
  )
}
