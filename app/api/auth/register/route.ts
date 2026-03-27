import { NextRequest, NextResponse } from 'next/server'
import { db } from '@/lib/db'
import { hashPassword, createSession } from '@/lib/auth'
import { z } from 'zod'

const schema = z.object({
  name: z.string().min(2).max(50),
  email: z.string().email(),
  password: z.string().min(6).max(100),
})

export async function POST(req: NextRequest) {
  try {
    const body = await req.json()
    const { name, email, password } = schema.parse(body)

    const existing = await db.user.findUnique({ where: { email } })
    if (existing) return NextResponse.json({ error: '邮箱已注册' }, { status: 409 })

    const isFirst = (await db.user.count()) === 0
    const user = await db.user.create({
      data: { name, email, password: await hashPassword(password), role: isFirst ? 'ADMIN' : 'VIEWER' },
    })

    const token = await createSession(user.id)
    const res = NextResponse.json({ id: user.id, name: user.name, role: user.role })
    res.cookies.set('session', token, { httpOnly: true, secure: process.env.NODE_ENV === 'production', sameSite: 'lax', maxAge: 60 * 60 * 24 * 7 })
    return res
  } catch (e: any) {
    if (e.name === 'ZodError') return NextResponse.json({ error: '参数错误', issues: e.issues }, { status: 400 })
    return NextResponse.json({ error: '服务器错误' }, { status: 500 })
  }
}
