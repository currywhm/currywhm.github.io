import { notFound } from 'next/navigation'
import { db } from '@/lib/db'
import { getSession } from '@/lib/auth'
import LikeButton from '@/components/doc/LikeButton'
import ShareButton from '@/components/doc/ShareButton'
import { formatDistanceToNow } from 'date-fns'
import { zhCN } from 'date-fns/locale'

export async function generateMetadata({ params }: { params: { slug: string } }) {
  const doc = await db.doc.findUnique({ where: { slug: params.slug } })
  if (!doc) return {}
  return { title: doc.title, description: doc.excerpt }
}

export default async function DocPage({ params }: { params: { slug: string } }) {
  const doc = await db.doc.findUnique({
    where: { slug: params.slug, status: 'PUBLISHED' },
    include: {
      author: { select: { name: true, avatar: true } },
      tags: true,
      _count: { select: { likes: true } },
    },
  })
  if (!doc) notFound()

  await db.doc.update({ where: { id: doc.id }, data: { viewCount: { increment: 1 } } })

  const session = await getSession()
  let userLiked = false
  if (session) {
    const like = await db.like.findUnique({ where: { userId_docId: { userId: session.id, docId: doc.id } } })
    userLiked = !!like
  }

  return (
    <article className="max-w-4xl mx-auto">
      <div className="mb-8">
        {doc.coverImage && (
          <img src={doc.coverImage} alt={doc.title} className="w-full h-64 object-cover rounded-xl mb-6 border border-cyber-border" />
        )}
        <div className="flex flex-wrap gap-2 mb-4">
          {doc.tags.map(tag => (
            <span key={tag.id} className="cyber-tag">{tag.name}</span>
          ))}
        </div>
        <h1 className="text-4xl font-bold text-cyber-text mb-4">{doc.title}</h1>
        <div className="flex items-center justify-between text-cyber-muted text-sm">
          <div className="flex items-center gap-4">
            <span>by <span className="text-cyber-accent">{doc.author.name}</span></span>
            <span>{doc.publishedAt ? formatDistanceToNow(doc.publishedAt, { addSuffix: true, locale: zhCN }) : ''}</span>
            <span>{doc.viewCount} 次阅读</span>
          </div>
          <div className="flex items-center gap-3">
            <LikeButton docId={doc.id} initial={doc._count.likes} liked={userLiked} />
            <ShareButton docId={doc.id} slug={doc.slug} />
          </div>
        </div>
      </div>
      <div
        className="ProseMirror prose-custom"
        dangerouslySetInnerHTML={{ __html: doc.content }}
      />
    </article>
  )
}
