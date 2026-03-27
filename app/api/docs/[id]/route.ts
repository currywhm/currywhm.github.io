import { NextRequest, NextResponse } from 'next/server'
import { db } from '@/lib/db'
import { getSession } from '@/lib/auth'
import { indexDoc, removeDocFromIndex } from '@/lib/meilisearch'
import { excerpt } from '@/lib/utils'
import { z } from 'zod'

const schema = z.object({
  title: z.string().min(1).max(200).optional(),
  content: z.string().optional(),
  status: z.enum(['DRAFT', 'PUBLISHED', 'ARCHIVED']).optional(),
  tags: z.array(z.string()).optional(),
  coverImage: z.string().nullable().optional(),
})

export async function GET(_req: NextRequest, { params }: { params: { id: string } }) {
  const doc = await db.doc.findUnique({
    where: { id: params.id },
    include: {
      author: { select: { id: true, name: true, avatar: true, bio: true } },
      tags: true,
      _count: { select: { likes: true } },
    },
  })
  if (!doc) return NextResponse.json({ error: '文档不存在' }, { status: 404 })
  return NextResponse.json(doc)
}

export async function PATCH(req: NextRequest, { params }: { params: { id: string } }) {
  const user = await getSession()
  if (!user) return NextResponse.json({ error: '未登录' }, { status: 401 })

  const doc = await db.doc.findUnique({ where: { id: params.id }, include: { tags: true } })
  if (!doc) return NextResponse.json({ error: '文档不存在' }, { status: 404 })
  if (doc.authorId !== user.id && user.role !== 'ADMIN') return NextResponse.json({ error: '无权限' }, { status: 403 })

  try {
    const body = await req.json()
    const data = schema.parse(body)
    const wasPublished = doc.status !== 'PUBLISHED' && data.status === 'PUBLISHED'

    const updated = await db.doc.update({
      where: { id: params.id },
      data: {
        ...data,
        excerpt: data.content ? excerpt(data.content) : undefined,
        publishedAt: wasPublished ? new Date() : undefined,
        tags: data.tags ? {
          set: [],
          connectOrCreate: data.tags.map(name => ({ where: { name }, create: { name } })),
        } : undefined,
      },
      include: { tags: true, author: { select: { name: true } }, _count: { select: { likes: true } } },
    })

    if (updated.status === 'PUBLISHED') {
      await indexDoc({
        id: updated.id, title: updated.title, slug: updated.slug,
        content: updated.content, excerpt: updated.excerpt,
        status: updated.status, authorId: updated.authorId,
        authorName: updated.author.name,
        tags: updated.tags.map(t => t.name),
        publishedAt: updated.publishedAt,
        viewCount: updated.viewCount,
        likeCount: updated._count.likes,
      }).catch(() => {})
    } else if (updated.status === 'ARCHIVED') {
      await removeDocFromIndex(updated.id).catch(() => {})
    }

    return NextResponse.json(updated)
  } catch (e: any) {
    if (e.name === 'ZodError') return NextResponse.json({ error: '参数错误' }, { status: 400 })
    return NextResponse.json({ error: '服务器错误' }, { status: 500 })
  }
}

export async function DELETE(_req: NextRequest, { params }: { params: { id: string } }) {
  const user = await getSession()
  if (!user) return NextResponse.json({ error: '未登录' }, { status: 401 })

  const doc = await db.doc.findUnique({ where: { id: params.id } })
  if (!doc) return NextResponse.json({ error: '文档不存在' }, { status: 404 })
  if (doc.authorId !== user.id && user.role !== 'ADMIN') return NextResponse.json({ error: '无权限' }, { status: 403 })

  await db.doc.delete({ where: { id: params.id } })
  await removeDocFromIndex(params.id).catch(() => {})
  return NextResponse.json({ ok: true })
}
