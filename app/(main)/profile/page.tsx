'use client'
import { useEffect, useState } from 'react'
import { useRouter } from 'next/navigation'
import Link from 'next/link'
import { BookOpen, Repeat2, Bookmark, Bell, Eye, Heart } from 'lucide-react'
import { formatDistanceToNow } from 'date-fns'
import { zhCN } from 'date-fns/locale'
import toast from 'react-hot-toast'

type Tab = 'docs' | 'reposts' | 'bookmarks' | 'notifications'

export default function ProfilePage() {
  const router = useRouter()
  const [user, setUser] = useState<any>(null)
  const [tab, setTab] = useState<Tab>('docs')
  const [data, setData] = useState<any[]>([])
  const [notifications, setNotifications] = useState<any[]>([])
  const [unread, setUnread] = useState(0)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    fetch('/api/me').then(r => r.json()).then(u => {
      if (!u) { router.push('/login'); return }
      setUser(u)
    })
  }, [router])

  useEffect(() => {
    if (!user) return
    setLoading(true)
    if (tab === 'notifications') {
      fetch('/api/notifications').then(r => r.json()).then(d => {
        setNotifications(d.notifications || [])
        setUnread(0)
        fetch('/api/notifications', { method: 'PATCH' }).catch(() => {})
        setLoading(false)
      })
    } else {
      fetch(`/api/profile/${tab}`).then(r => r.json()).then(d => {
        setData(Array.isArray(d) ? d : [])
        setLoading(false)
      })
    }
  }, [user, tab])

  useEffect(() => {
    fetch('/api/notifications').then(r => r.json()).then(d => setUnread(d.unreadCount || 0)).catch(() => {})
  }, [])

  if (!user) return <div className="flex items-center justify-center h-64 font-mono" style={{ color: 'var(--color-muted)' }}>// 加载中...</div>

  const tabs = [
    { id: 'docs', label: '我的文章', icon: BookOpen },
    { id: 'reposts', label: '转发', icon: Repeat2 },
    { id: 'bookmarks', label: '收藏', icon: Bookmark },
    { id: 'notifications', label: '通知', icon: Bell, badge: unread },
  ] as const

  return (
    <div className="max-w-3xl mx-auto">
      <div className="rounded-xl p-6 mb-6" style={{ background: 'var(--color-card)', border: '1px solid var(--color-border)' }}>
        <div className="flex items-center gap-4">
          <div className="w-16 h-16 rounded-full flex items-center justify-center text-2xl font-bold" style={{ background: 'var(--color-accent)', color: 'var(--color-bg)' }}>
            {user.name[0].toUpperCase()}
          </div>
          <div>
            <h1 className="text-xl font-bold" style={{ color: 'var(--color-text)' }}>{user.name}</h1>
            <p className="text-sm" style={{ color: 'var(--color-muted)' }}>{user.email}</p>
            <span className="inline-block mt-1 px-2 py-0.5 rounded text-xs font-mono" style={{ background: 'var(--color-accent)', color: 'var(--color-bg)' }}>{user.role}</span>
          </div>
        </div>
      </div>

      <div className="flex gap-1 mb-6 p-1 rounded-lg" style={{ background: 'var(--color-surface)' }}>
        {tabs.map(({ id, label, icon: Icon, badge }) => (
          <button
            key={id}
            onClick={() => setTab(id as Tab)}
            className="flex-1 flex items-center justify-center gap-1.5 py-2 rounded-md text-sm font-medium transition-colors relative"
            style={{
              background: tab === id ? 'var(--color-card)' : 'transparent',
              color: tab === id ? 'var(--color-accent)' : 'var(--color-muted)',
              boxShadow: tab === id ? '0 1px 3px rgba(0,0,0,0.2)' : 'none',
            }}
          >
            <Icon className="w-4 h-4" />
            <span className="hidden sm:inline">{label}</span>
            {!!badge && (
              <span className="absolute top-1 right-1 w-4 h-4 rounded-full text-xs flex items-center justify-center" style={{ background: 'var(--color-danger)', color: '#fff' }}>{badge}</span>
            )}
          </button>
        ))}
      </div>

      {loading ? (
        <p className="text-center py-12 font-mono" style={{ color: 'var(--color-muted)' }}>// 加载中...</p>
      ) : tab === 'notifications' ? (
        <div className="space-y-3">
          {notifications.length === 0 ? (
            <p className="text-center py-12" style={{ color: 'var(--color-muted)' }}>暂无通知</p>
          ) : notifications.map((n: any) => (
            <Link key={n.id} href={`/docs/${n.docSlug}`}
              className="flex items-start gap-3 p-4 rounded-lg transition-colors"
              style={{ background: n.read ? 'var(--color-card)' : 'color-mix(in srgb, var(--color-accent) 8%, var(--color-card))', border: `1px solid ${n.read ? 'var(--color-border)' : 'color-mix(in srgb, var(--color-accent) 30%, transparent)'}` }}
            >
              <Bell className="w-4 h-4 mt-0.5 shrink-0" style={{ color: 'var(--color-accent)' }} />
              <div>
                <p className="text-sm" style={{ color: 'var(--color-text)' }}>
                  <span className="font-medium">{n.actorName}</span>
                  {n.type === 'comment' ? ' 评论了你的文章 ' : n.type === 'repost' ? ' 转发了你的文章 ' : ' 收藏了你的文章 '}
                  <span style={{ color: 'var(--color-accent)' }}>《{n.docTitle}》</span>
                </p>
                <p className="text-xs mt-1" style={{ color: 'var(--color-muted)' }}>
                  {formatDistanceToNow(new Date(n.createdAt), { addSuffix: true, locale: zhCN })}
                </p>
              </div>
            </Link>
          ))}
        </div>
      ) : (
        <div className="space-y-3">
          {data.length === 0 ? (
            <p className="text-center py-12" style={{ color: 'var(--color-muted)' }}>暂无内容</p>
          ) : data.map((item: any) => {
            const doc = item.doc || item
            return (
              <Link key={item.id} href={`/docs/${doc.slug}`}
                className="block p-4 rounded-lg transition-colors"
                style={{ background: 'var(--color-card)', border: '1px solid var(--color-border)' }}
              >
                <h3 className="font-medium mb-1" style={{ color: 'var(--color-text)' }}>{doc.title}</h3>
                {doc.excerpt && <p className="text-sm line-clamp-2" style={{ color: 'var(--color-muted)' }}>{doc.excerpt}</p>}
                <div className="flex items-center gap-4 mt-2 text-xs" style={{ color: 'var(--color-muted)' }}>
                  <span className="flex items-center gap-1"><Eye className="w-3 h-3" />{doc.viewCount}</span>
                  <span className="flex items-center gap-1"><Heart className="w-3 h-3" />{doc._count?.likes ?? 0}</span>
                  <span>{doc.status === 'PUBLISHED' ? '已发布' : '草稿'}</span>
                </div>
              </Link>
            )
          })}
        </div>
      )}
    </div>
  )
}
