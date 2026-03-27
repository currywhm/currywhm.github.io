import { NextRequest, NextResponse } from 'next/server'
import { db } from '@/lib/db'
import { getSession } from '@/lib/auth'
import { z } from 'zod'

export async function GET() {
  const user = await getSession()
  if (!user || user.role !== 'ADMIN') return NextResponse.json({ error: '无权限' }, { status: 403 })

  const users = await db.user.findMany({
    select: { id: true, name: true, email: true, role: true, createdAt: true, _count: { select: { docs: true } } },
    orderBy: { createdAt: 'desc' },
  })
  return NextResponse.json(users)
}

const schema = z.object({
  userId: z.string(),
  role: z.enum(['ADMIN', 'EDITOR', 'VIEWER']),
})

export async function PATCH(req: NextRequest) {
  const user = await getSession()
  if (!user || user.role !== 'ADMIN') return NextResponse.json({ error: '无权限' }, { status: 403 })

  const body = await req.json()
  const { userId, role } = schema.parse(body)
  const updated = await db.user.update({ where: { id: userId }, data: { role } })
  return NextResponse.json({ id: updated.id, role: updated.role })
}
