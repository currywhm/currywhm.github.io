import { NextRequest, NextResponse } from 'next/server'
import { db } from '@/lib/db'
import { getSession } from '@/lib/auth'

export async function POST(req: NextRequest, { params }: { params: { id: string } }) {
  const user = await getSession()
  if (!user) return NextResponse.json({ error: '未登录' }, { status: 401 })

  const doc = await db.doc.findUnique({ where: { id: params.id }, select: { title: true, slug: true, authorId: true } })
  if (!doc) return NextResponse.json({ error: '文档不存在' }, { status: 404 })

  const existing = await db.repost.findUnique({ where: { userId_docId: { userId: user.id, docId: params.id } } })
  if (existing) {
    await db.repost.delete({ where: { id: existing.id } })
    return NextResponse.json({ reposted: false })
  }

  await db.repost.create({ data: { userId: user.id, docId: params.id } })
  await db.doc.update({ where: { id: params.id }, data: { shareCount: { increment: 1 } } })

  if (doc.authorId !== user.id) {
    await db.notification.create({
      data: { userId: doc.authorId, type: 'repost', actorName: user.name, docTitle: doc.title, docSlug: doc.slug },
    }).catch(() => {})
  }

  return NextResponse.json({ reposted: true })
}
