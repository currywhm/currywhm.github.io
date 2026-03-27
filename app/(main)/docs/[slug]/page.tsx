import { notFound } from 'next/navigation'
import { db } from '@/lib/db'
import { getSession } from '@/lib/auth'
import LikeButton from '@/components/doc/LikeButton'
import ShareButton from '@/components/doc/ShareButton'
import RepostButton from '@/components/doc/RepostButton'
import BookmarkButton from '@/components/doc/BookmarkButton'
import CommentSection from '@/components/doc/CommentSection'
import Link from 'next/link'
import { formatDistanceToNow } from 'date-fns'
import { zhCN } from 'date-fns/locale'
import { Edit } from 'lucide-react'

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
      _count: { select: { likes: true, reposts: true, bookmarks: true } },
    },
  })
  if (!doc) notFound()

  await db.doc.update({ where: { id: doc.id }, data: { viewCount: { increment: 1 } } })

  const session = await getSession()
  let userLiked = false
  let userReposted = false
  let userBookmarked = false
  if (session) {
    const [like, repost, bookmark] = await Promise.all([
      db.like.findUnique({ where: { userId_docId: { userId: session.id, docId: doc.id } } }),
      db.repost.findUnique({ where: { userId_docId: { userId: session.id, docId: doc.id } } }),
      db.bookmark.findUnique({ where: { userId_docId: { userId: session.id, docId: doc.id } } }),
    ])
    userLiked = !!like
    userReposted = !!repost
    userBookmarked = !!bookmark
  }

  const canEdit = session && (session.id === doc.authorId || session.role === 'ADMIN')

  return (
    <article className="max-w-4xl mx-auto">
      <div className="mb-8">
        {doc.coverImage && (
          <img src={doc.coverImage} alt={doc.title} className="w-full h-64 object-cover rounded-xl mb-6" style={{ border: '1px solid var(--color-border)' }} />
        )}
        <div className="flex flex-wrap gap-2 mb-4">
          {doc.tags.map(tag => (
            <span key={tag.id} className="cyber-tag">{tag.name}</span>
          ))}
        </div>
        <div className="flex items-start justify-between gap-4">
          <h1 className="text-3xl font-bold" style={{ color: 'var(--color-text)' }}>{doc.title}</h1>
          {canEdit && (
            <Link href={`/editor/${doc.id}`} className="shrink-0 flex items-center gap-1.5 px-3 py-1.5 rounded-md border text-sm transition-colors" style={{ borderColor: 'var(--color-border)', color: 'var(--color-muted)' }}>
              <Edit className="w-4 h-4" /> 编辑
            </Link>
          )}
        </div>
        <div className="flex items-center justify-between mt-4 flex-wrap gap-3">
          <div className="flex items-center gap-4 text-sm" style={{ color: 'var(--color-muted)' }}>
            <span>by <span style={{ color: 'var(--color-accent)' }}>{doc.author.name}</span></span>
            <span>{doc.publishedAt ? formatDistanceToNow(doc.publishedAt, { addSuffix: true, locale: zhCN }) : ''}</span>
            <span>{doc.viewCount} 次阅读</span>
          </div>
          <div className="flex items-center gap-2">
            <LikeButton docId={doc.id} initial={doc._count.likes} liked={userLiked} />
            <RepostButton docId={doc.id} initial={doc._count.reposts} reposted={userReposted} />
            <BookmarkButton docId={doc.id} initial={doc._count.bookmarks} bookmarked={userBookmarked} />
            <ShareButton docId={doc.id} slug={doc.slug} />
          </div>
        </div>
      </div>

      <div className="ProseMirror" dangerouslySetInnerHTML={{ __html: doc.content }} />

      <CommentSection docId={doc.id} />
    </article>
  )
}
