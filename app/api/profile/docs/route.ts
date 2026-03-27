import { NextResponse } from 'next/server'
import { db } from '@/lib/db'
import { getSession } from '@/lib/auth'

export async function GET() {
  const user = await getSession()
  if (!user) return NextResponse.json({ error: '未登录' }, { status: 401 })

  const docs = await db.doc.findMany({
    where: { authorId: user.id },
    orderBy: { createdAt: 'desc' },
    include: { tags: true, _count: { select: { likes: true } } },
  })
  return NextResponse.json(docs)
}
