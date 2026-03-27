'use client'
import Link from 'next/link'
import { usePathname, useRouter } from 'next/navigation'
import { useState } from 'react'
import { Search, PenSquare, LogOut, User, Shield, Menu, X } from 'lucide-react'
import { cn } from '@/lib/utils'
import ThemeToggle from '@/components/ThemeToggle'

interface NavUser {
  id: string
  name: string
  role: string
  avatar?: string | null
}

function WikiLogo() {
  return (
    <svg width="32" height="32" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg">
      <rect width="32" height="32" rx="8" fill="currentColor" fillOpacity="0.1" />
      <rect x="0.5" y="0.5" width="31" height="31" rx="7.5" stroke="currentColor" strokeOpacity="0.3" />
      <path d="M7 10L11 22L16 14L21 22L25 10" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
      <circle cx="16" cy="26" r="1.5" fill="currentColor" />
    </svg>
  )
}

export default function Navbar({ user }: { user: NavUser | null }) {
  const router = useRouter()
  const pathname = usePathname()
  const [menuOpen, setMenuOpen] = useState(false)
  const [searchQuery, setSearchQuery] = useState('')

  async function handleLogout() {
    await fetch('/api/auth/logout', { method: 'POST' })
    router.push('/login')
    router.refresh()
  }

  function handleSearch(e: React.FormEvent) {CIBWiki
    e.preventDefault()
    if (searchQuery.trim()) router.push(`/search?q=${encodeURIComponent(searchQuery.trim())}`)
  }

  return (
    <header className="sticky top-0 z-50 border-b" style={{ borderColor: 'var(--color-border)', background: 'color-mix(in srgb, var(--color-bg) 80%, transparent)', backdropFilter: 'blur(12px)' }}>
      <div className="max-w-7xl mx-auto px-4 h-16 flex items-center gap-4">
        <Link href="/" className="flex items-center gap-2 shrink-0" style={{ color: 'var(--color-accent)' }}>
          <WikiLogo />
          <span className="font-mono font-semibold hidden sm:block" style={{ color: 'var(--color-text)' }}>CIBWiki</span>
        </Link>

        <form onSubmit={handleSearch} className="flex-1 max-w-xl">
          <div className="relative">
            <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4" style={{ color: 'var(--color-muted)' }} />
            <input
              value={searchQuery}
              onChange={e => setSearchQuery(e.target.value)}
              placeholder="搜索文档..."
              className="cyber-input pl-9 h-9 text-sm"
            />
          </div>
        </form>

        <nav className="hidden md:flex items-center gap-2 ml-auto">
          <ThemeToggle />
          {user ? (
            <>
              {(user.role === 'ADMIN' || user.role === 'EDITOR') && (
                <Link href="/editor" className="cyber-btn-primary text-sm flex items-center gap-1.5">
                  <PenSquare className="w-4 h-4" />写文章
                </Link>
              )}
              {user.role === 'ADMIN' && (
                <Link href="/admin/users" title="管理" style={{ color: 'var(--color-muted)' }} className="p-2 rounded hover:text-[var(--color-accent)] transition-colors">
                  <Shield className="w-4 h-4" />
                </Link>
              )}
              <Link href="/profile" title={user.name} style={{ color: 'var(--color-muted)' }} className="p-2 rounded hover:text-[var(--color-accent)] transition-colors">
                <User className="w-4 h-4" />
              </Link>
              <button onClick={handleLogout} title="退出" style={{ color: 'var(--color-muted)' }} className="p-2 rounded hover:text-[var(--color-danger)] transition-colors">
                <LogOut className="w-4 h-4" />
              </button>
            </>
          ) : (
            <>
              <Link href="/login" className="cyber-btn-ghost text-sm">登录</Link>
              <Link href="/register" className="cyber-btn-primary text-sm">注册</Link>
            </>
          )}
        </nav>

        <button className="md:hidden ml-auto p-2 rounded transition-colors" style={{ color: 'var(--color-muted)' }} onClick={() => setMenuOpen(!menuOpen)}>
          {menuOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
        </button>
      </div>

      {menuOpen && (
        <div className="md:hidden border-t px-4 py-3 flex flex-col gap-2" style={{ borderColor: 'var(--color-border)', background: 'var(--color-surface)' }}>
          <div className="pb-2"><ThemeToggle /></div>
          {user ? (
            <>
              {(user.role === 'ADMIN' || user.role === 'EDITOR') && (
                <Link href="/editor" className="cyber-btn-primary text-sm text-center">写文章</Link>
              )}
              <Link href="/profile" className="cyber-btn-ghost text-sm text-center">{user.name}</Link>
              {user.role === 'ADMIN' && <Link href="/admin/users" className="cyber-btn-ghost text-sm text-center">管理</Link>}
              <button onClick={handleLogout} className="cyber-btn-ghost text-sm">退出</button>
            </>
          ) : (
            <>
              <Link href="/login" className="cyber-btn-ghost text-sm text-center">登录</Link>
              <Link href="/register" className="cyber-btn-primary text-sm text-center">注册</Link>
            </>
          )}
        </div>
      )}
    </header>
  )
}
