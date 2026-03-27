import { NextRequest, NextResponse } from 'next/server'
import { db } from '@/lib/db'
import { getSession } from '@/lib/auth'
import { z } from 'zod'

const schema = z.object({
  content: z.string().min(1).max(2000),
  parentId: z.string().optional(),
})

export async function GET(_req: NextRequest, { params }: { params: { id: string } }) {
  const comments = await db.comment.findMany({
    where: { docId: params.id, parentId: null },
    include: {
      user: { select: { id: true, name: true, avatar: true } },
      replies: {
        include: { user: { select: { id: true, name: true, avatar: true } } },
        orderBy: { createdAt: 'asc' },
      },
    },
    orderBy: { createdAt: 'desc' },
  })
  return NextResponse.json(comments)
}

export async function POST(req: NextRequest, { params }: { params: { id: string } }) {
  const user = await getSession()
  if (!user) return NextResponse.json({ error: '未登录' }, { status: 401 })

  const body = await req.json()
  const { content, parentId } = schema.parse(body)

  const doc = await db.doc.findUnique({ where: { id: params.id }, select: { title: true, slug: true, authorId: true } })
  if (!doc) return NextResponse.json({ error: '文档不存在' }, { status: 404 })

  const comment = await db.comment.create({
    data: { content, userId: user.id, docId: params.id, parentId },
    include: { user: { select: { id: true, name: true, avatar: true } } },
  })

  if (doc.authorId !== user.id) {
    await db.notification.create({
      data: {
        userId: doc.authorId,
        type: 'comment',
        actorName: user.name,
        docTitle: doc.title,
        docSlug: doc.slug,
      },
    }).catch(() => {})
  }

  return NextResponse.json(comment, { status: 201 })
}
