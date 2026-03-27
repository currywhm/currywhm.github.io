import { NextRequest, NextResponse } from 'next/server'
import { db } from '@/lib/db'
import { getSession } from '@/lib/auth'

export async function POST(_req: NextRequest, { params }: { params: { id: string } }) {
  const user = await getSession()
  if (!user) return NextResponse.json({ error: '未登录' }, { status: 401 })

  const existing = await db.like.findUnique({
    where: { userId_docId: { userId: user.id, docId: params.id } },
  })

  if (existing) {
    await db.like.delete({ where: { userId_docId: { userId: user.id, docId: params.id } } })
  } else {
    await db.like.create({ data: { userId: user.id, docId: params.id } })
  }

  const count = await db.like.count({ where: { docId: params.id } })
  return NextResponse.json({ liked: !existing, count })
}
