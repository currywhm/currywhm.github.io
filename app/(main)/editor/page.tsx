'use client'
import { useState, useEffect } from 'react'
import { useRouter } from 'next/navigation'
import dynamic from 'next/dynamic'
import toast from 'react-hot-toast'

const TipTapEditor = dynamic(() => import('@/components/editor/TipTapEditor'), { ssr: false })

export default function EditorPage() {
  const router = useRouter()
  const [title, setTitle] = useState('')
  const [content, setContent] = useState('')
  const [tags, setTags] = useState('')
  const [status, setStatus] = useState<'DRAFT' | 'PUBLISHED'>('DRAFT')
  const [coverImage, setCoverImage] = useState('')
  const [saving, setSaving] = useState(false)
  const [user, setUser] = useState<any>(null)

  useEffect(() => {
    fetch('/api/me').then(r => r.json()).then(u => {
      if (!u || u.role === 'VIEWER') { toast.error('无发布权限'); router.push('/') }
      else setUser(u)
    })
  }, [router])

  async function handleSave(s: 'DRAFT' | 'PUBLISHED') {
    if (!title.trim()) { toast.error('请输入标题'); return }
    setSaving(true)
    try {
      const res = await fetch('/api/docs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          title,
          content,
          status: s,
          tags: tags.split(',').map(t => t.trim()).filter(Boolean),
          coverImage: coverImage || undefined,
        }),
      })
      const data = await res.json()
      if (!res.ok) { toast.error(data.error); return }
      toast.success(s === 'PUBLISHED' ? '发布成功' : '草稿已保存')
      router.push(s === 'PUBLISHED' ? `/docs/${data.slug}` : '/')
    } finally {
      setSaving(false)
    }
  }

  async function handleDocxImport(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0]
    if (!file) return
    const form = new FormData()
    form.append('file', file)
    const res = await fetch('/api/upload/docx', { method: 'POST', body: form })
    const data = await res.json()
    if (!res.ok) { toast.error(data.error); return }
    setContent(data.html)
    toast.success('文档导入成功')
  }

  if (!user) return <div className="flex items-center justify-center h-64 text-cyber-muted font-mono">// 加载中...</div>

  return (
    <div className="max-w-5xl mx-auto">
      <div className="flex items-center justify-between mb-6">
        <h1 className="text-2xl font-bold font-mono">新建文档</h1>
        <div className="flex gap-3">
          <label className="cyber-btn-ghost text-xs cursor-pointer">
            导入 .docx
            <input type="file" accept=".docx" className="hidden" onChange={handleDocxImport} />
          </label>
          <button onClick={() => handleSave('DRAFT')} disabled={saving} className="cyber-btn-ghost disabled:opacity-50">
            保存草稿
          </button>
          <button onClick={() => handleSave('PUBLISHED')} disabled={saving} className="cyber-btn-primary disabled:opacity-50">
            {saving ? '发布中...' : '发布'}
          </button>
        </div>
      </div>

      <div className="cyber-card p-6 mb-4 space-y-4">
        <input
          type="text"
          placeholder="文档标题..."
          className="w-full bg-transparent text-3xl font-bold text-cyber-text placeholder-cyber-muted/40 outline-none border-b border-cyber-border pb-3 focus:border-cyber-accent transition-colors"
          value={title}
          onChange={e => setTitle(e.target.value)}
        />
        <div className="flex gap-4">
          <input
            type="text"
            placeholder="标签 (逗号分隔)"
            className="cyber-input flex-1"
            value={tags}
            onChange={e => setTags(e.target.value)}
          />
          <input
            type="text"
            placeholder="封面图URL (可选)"
            className="cyber-input flex-1"
            value={coverImage}
            onChange={e => setCoverImage(e.target.value)}
          />
        </div>
      </div>

      <div className="cyber-card">
        <TipTapEditor content={content} onChange={setContent} />
      </div>
    </div>
  )
}
