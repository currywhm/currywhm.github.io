import { NextResponse } from 'next/server'
import { db } from '@/lib/db'
import { getSession } from '@/lib/auth'

export async function GET() {
  const user = await getSession()
  if (!user) return NextResponse.json({ error: '未登录' }, { status: 401 })

  const bookmarks = await db.bookmark.findMany({
    where: { userId: user.id },
    orderBy: { createdAt: 'desc' },
    include: {
      doc: {
        include: { tags: true, _count: { select: { likes: true } }, author: { select: { name: true } } },
      },
    },
  })
  return NextResponse.json(bookmarks)
}
