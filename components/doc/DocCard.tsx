import Link from 'next/link'
import { Eye, Heart, Share2, Calendar } from 'lucide-react'
import { formatDistanceToNow } from 'date-fns'
import { zhCN } from 'date-fns/locale'

interface DocCardProps {
  doc: {
    id: string
    title: string
    slug: string
    excerpt: string | null
    coverImage: string | null
    viewCount: number
    shareCount: number
    publishedAt: Date | null
    tags: { id: string; name: string }[]
    author: { name: string; avatar: string | null }
    _count: { likes: number }
  }
}

export default function DocCard({ doc }: DocCardProps) {
  return (
    <article className="cyber-card p-5 hover:border-cyber-accent/40 transition-colors group">
      {doc.coverImage && (
        <img src={doc.coverImage} alt={doc.title} className="w-full h-40 object-cover rounded-md mb-4" />
      )}
      <div className="flex items-center gap-2 mb-3">
        <div className="w-7 h-7 rounded-full bg-cyber-accent/10 border border-cyber-accent/20 flex items-center justify-center text-xs font-mono text-cyber-accent">
          {doc.author.name[0].toUpperCase()}
        </div>
        <span className="text-xs text-cyber-muted">{doc.author.name}</span>
        {doc.publishedAt && (
          <span className="text-xs text-cyber-muted ml-auto flex items-center gap-1">
            <Calendar className="w-3 h-3" />
            {formatDistanceToNow(new Date(doc.publishedAt), { addSuffix: true, locale: zhCN })}
          </span>
        )}
      </div>

      <Link href={`/docs/${doc.slug}`}>
        <h2 className="text-lg font-semibold text-cyber-text group-hover:text-cyber-accent transition-colors mb-2 line-clamp-2">
          {doc.title}
        </h2>
      </Link>

      {doc.excerpt && (
        <p className="text-sm text-cyber-muted line-clamp-3 mb-4">{doc.excerpt}</p>
      )}

      {doc.tags.length > 0 && (
        <div className="flex flex-wrap gap-1.5 mb-4">
          {doc.tags.map(t => (
            <span key={t.id} className="cyber-tag">{t.name}</span>
          ))}
        </div>
      )}

      <div className="flex items-center gap-4 text-xs text-cyber-muted border-t border-cyber-border/50 pt-3">
        <span className="flex items-center gap-1"><Eye className="w-3.5 h-3.5" />{doc.viewCount}</span>
        <span className="flex items-center gap-1"><Heart className="w-3.5 h-3.5" />{doc._count.likes}</span>
        <span className="flex items-center gap-1"><Share2 className="w-3.5 h-3.5" />{doc.shareCount}</span>
      </div>
    </article>
  )
}
