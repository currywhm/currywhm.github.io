import { NextRequest, NextResponse } from 'next/server'
import { db } from '@/lib/db'
import { getSession } from '@/lib/auth'
import { indexDoc } from '@/lib/meilisearch'
import { makeSlug, excerpt } from '@/lib/utils'
import { z } from 'zod'

const schema = z.object({
  title: z.string().min(1).max(200),
  content: z.string(),
  status: z.enum(['DRAFT', 'PUBLISHED']).default('DRAFT'),
  tags: z.array(z.string()).default([]),
  coverImage: z.string().optional(),
})

export async function GET(req: NextRequest) {
  const { searchParams } = new URL(req.url)
  const page = parseInt(searchParams.get('page') || '1')
  const limit = parseInt(searchParams.get('limit') || '12')
  const tag = searchParams.get('tag')
  const skip = (page - 1) * limit

  const where: any = { status: 'PUBLISHED' }
  if (tag) where.tags = { some: { name: tag } }

  const [docs, total] = await Promise.all([
    db.doc.findMany({
      where,
      orderBy: { publishedAt: 'desc' },
      skip,
      take: limit,
      include: {
        author: { select: { name: true, avatar: true } },
        tags: true,
        _count: { select: { likes: true } },
      },
    }),
    db.doc.count({ where }),
  ])

  return NextResponse.json({ docs, total, page, pages: Math.ceil(total / limit) })
}

export async function POST(req: NextRequest) {
  const user = await getSession()
  if (!user) return NextResponse.json({ error: '未登录' }, { status: 401 })
  if (user.role === 'VIEWER') return NextResponse.json({ error: '无权限' }, { status: 403 })

  try {
    const body = await req.json()
    const { title, content, status, tags, coverImage } = schema.parse(body)
    const slug = makeSlug(title)
    const ex = excerpt(content)

    const doc = await db.doc.create({
      data: {
        title,
        slug,
        content,
        excerpt: ex,
        coverImage,
        status,
        authorId: user.id,
        publishedAt: status === 'PUBLISHED' ? new Date() : null,
        tags: {
          connectOrCreate: tags.map(name => ({
            where: { name },
            create: { name },
          })),
        },
      },
      include: { tags: true, author: { select: { name: true } } },
    })

    if (status === 'PUBLISHED') {
      await indexDoc({
        id: doc.id,
        title: doc.title,
        slug: doc.slug,
        content,
        excerpt: ex,
        status: doc.status,
        authorId: doc.authorId,
        authorName: doc.author.name,
        tags: doc.tags.map(t => t.name),
        publishedAt: doc.publishedAt,
        viewCount: 0,
        likeCount: 0,
      }).catch(() => {})
    }

    return NextResponse.json(doc, { status: 201 })
  } catch (e: any) {
    if (e.name === 'ZodError') return NextResponse.json({ error: '参数错误', issues: e.issues }, { status: 400 })
    return NextResponse.json({ error: '服务器错误' }, { status: 500 })
  }
}
