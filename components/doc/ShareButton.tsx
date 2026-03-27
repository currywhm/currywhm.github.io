'use client'
import { Share2, Check } from 'lucide-react'
import { useState } from 'react'
import toast from 'react-hot-toast'

export default function ShareButton({ docId, slug }: { docId: string; slug: string }) {
  const [copied, setCopied] = useState(false)

  async function share() {
    const url = `${window.location.origin}/docs/${slug}`
    await navigator.clipboard.writeText(url)
    setCopied(true)
    setTimeout(() => setCopied(false), 2000)
    await fetch(`/api/docs/${docId}/share`, { method: 'POST' })
    toast.success('链接已复制')
  }

  return (
    <button
      onClick={share}
      className="flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-cyber-border text-cyber-muted hover:border-cyber-accent/50 hover:text-cyber-accent text-sm transition-all"
    >
      {copied ? <Check className="w-4 h-4" /> : <Share2 className="w-4 h-4" />}
      {copied ? '已复制' : '分享'}
    </button>
  )
}
