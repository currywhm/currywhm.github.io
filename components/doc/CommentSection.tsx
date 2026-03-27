'use client'
import { useState, useEffect, useCallback } from 'react'
import { MessageSquare, Send, ChevronDown, ChevronUp } from 'lucide-react'
import { formatDistanceToNow } from 'date-fns'
import { zhCN } from 'date-fns/locale'
import toast from 'react-hot-toast'
import { cn } from '@/lib/utils'

interface Comment {
  id: string
  content: string
  createdAt: string
  user: { id: string; name: string; avatar?: string | null }
  replies: Comment[]
}

function Avatar({ name, avatar }: { name: string; avatar?: string | null }) {
  if (avatar) return <img src={avatar} className="w-8 h-8 rounded-full object-cover" alt={name} />
  return (
    <div className="w-8 h-8 rounded-full flex items-center justify-center text-sm font-bold" style={{ background: 'var(--color-accent)', color: 'var(--color-bg)' }}>
      {name[0].toUpperCase()}
    </div>
  )
}

function CommentForm({ docId, parentId, onSuccess, autoFocus }: { docId: string; parentId?: string; onSuccess: () => void; autoFocus?: boolean }) {
  const [content, setContent] = useState('')
  const [submitting, setSubmitting] = useState(false)

  async function submit(e: React.FormEvent) {
    e.preventDefault()
    if (!content.trim()) return
    setSubmitting(true)
    try {
      const res = await fetch(`/api/docs/${docId}/comment`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ content, parentId }),
      })
      if (res.status === 401) { toast.error('请先登录'); return }
      if (!res.ok) { toast.error('评论失败'); return }
      setContent('')
      onSuccess()
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <form onSubmit={submit} className="flex gap-2">
      <textarea
        autoFocus={autoFocus}
        value={content}
        onChange={e => setContent(e.target.value)}
        placeholder="写下你的评论..."
        rows={2}
        className="flex-1 rounded-md px-3 py-2 text-sm resize-none focus:outline-none focus:ring-1 transition-colors"
        style={{ background: 'var(--color-surface)', border: '1px solid var(--color-border)', color: 'var(--color-text)' }}
        onFocus={e => e.target.style.borderColor = 'var(--color-accent)'}
        onBlur={e => e.target.style.borderColor = 'var(--color-border)'}
      />
      <button type="submit" disabled={submitting || !content.trim()} className="self-end p-2 rounded-md transition-colors disabled:opacity-40" style={{ background: 'var(--color-accent)', color: 'var(--color-bg)' }}>
        <Send className="w-4 h-4" />
      </button>
    </form>
  )
}

function CommentItem({ comment, docId, onRefresh }: { comment: Comment; docId: string; onRefresh: () => void }) {
  const [showReply, setShowReply] = useState(false)
  const [showReplies, setShowReplies] = useState(false)

  return (
    <div className="flex gap-3">
      <Avatar name={comment.user.name} avatar={comment.user.avatar} />
      <div className="flex-1">
        <div className="rounded-lg p-3" style={{ background: 'var(--color-surface)' }}>
          <div className="flex items-center gap-2 mb-1">
            <span className="text-sm font-medium" style={{ color: 'var(--color-text)' }}>{comment.user.name}</span>
            <span className="text-xs" style={{ color: 'var(--color-muted)' }}>
              {formatDistanceToNow(new Date(comment.createdAt), { addSuffix: true, locale: zhCN })}
            </span>
          </div>
          <p className="text-sm leading-relaxed" style={{ color: 'var(--color-text)' }}>{comment.content}</p>
        </div>
        <div className="flex items-center gap-3 mt-1 px-1">
          <button onClick={() => setShowReply(!showReply)} className="text-xs transition-colors hover:opacity-80" style={{ color: 'var(--color-muted)' }}>回复</button>
          {comment.replies.length > 0 && (
            <button onClick={() => setShowReplies(!showReplies)} className="flex items-center gap-0.5 text-xs" style={{ color: 'var(--color-accent)' }}>
              {showReplies ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
              {comment.replies.length} 条回复
            </button>
          )}
        </div>
        {showReply && (
          <div className="mt-2">
            <CommentForm docId={docId} parentId={comment.id} autoFocus onSuccess={() => { setShowReply(false); setShowReplies(true); onRefresh() }} />
          </div>
        )}
        {showReplies && comment.replies.length > 0 && (
          <div className="mt-3 space-y-3 pl-4 border-l-2" style={{ borderColor: 'var(--color-border)' }}>
            {comment.replies.map(reply => (
              <div key={reply.id} className="flex gap-2">
                <Avatar name={reply.user.name} avatar={reply.user.avatar} />
                <div className="rounded-lg p-3 flex-1" style={{ background: 'var(--color-surface)' }}>
                  <div className="flex items-center gap-2 mb-1">
                    <span className="text-sm font-medium" style={{ color: 'var(--color-text)' }}>{reply.user.name}</span>
                    <span className="text-xs" style={{ color: 'var(--color-muted)' }}>{formatDistanceToNow(new Date(reply.createdAt), { addSuffix: true, locale: zhCN })}</span>
                  </div>
                  <p className="text-sm" style={{ color: 'var(--color-text)' }}>{reply.content}</p>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}

export default function CommentSection({ docId }: { docId: string }) {
  const [comments, setComments] = useState<Comment[]>([])
  const [loading, setLoading] = useState(true)

  const load = useCallback(async () => {
    setLoading(true)
    try {
      const res = await fetch(`/api/docs/${docId}/comment`)
      if (res.ok) setComments(await res.json())
    } finally {
      setLoading(false)
    }
  }, [docId])

  useEffect(() => { load() }, [load])

  return (
    <div className="mt-12 pt-8 border-t" style={{ borderColor: 'var(--color-border)' }}>
      <h3 className="flex items-center gap-2 text-lg font-semibold mb-6" style={{ color: 'var(--color-text)' }}>
        <MessageSquare className="w-5 h-5" style={{ color: 'var(--color-accent)' }} />
        评论 ({comments.length})
      </h3>
      <div className="mb-6">
        <CommentForm docId={docId} onSuccess={load} />
      </div>
      {loading ? (
        <p className="text-sm font-mono" style={{ color: 'var(--color-muted)' }}>// 加载中...</p>
      ) : comments.length === 0 ? (
        <p className="text-sm" style={{ color: 'var(--color-muted)' }}>暂无评论，成为第一个评论的人</p>
      ) : (
        <div className="space-y-6">
          {comments.map(c => <CommentItem key={c.id} comment={c} docId={docId} onRefresh={load} />)}
        </div>
      )}
    </div>
  )
}
