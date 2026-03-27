import { NextRequest, NextResponse } from 'next/server'
import { db } from '@/lib/db'
import { verifyPassword, createSession } from '@/lib/auth'
import { z } from 'zod'

const schema = z.object({
  email: z.string().email(),
  password: z.string().min(1),
})

export async function POST(req: NextRequest) {
  try {
    const body = await req.json()
    const { email, password } = schema.parse(body)

    const user = await db.user.findUnique({ where: { email } })
    if (!user) return NextResponse.json({ error: '邮箱或密码错误' }, { status: 401 })

    const valid = await verifyPassword(password, user.password)
    if (!valid) return NextResponse.json({ error: '邮箱或密码错误' }, { status: 401 })

    const token = await createSession(user.id)
    const res = NextResponse.json({ id: user.id, name: user.name, role: user.role })
    res.cookies.set('session', token, { httpOnly: true, secure: process.env.NODE_ENV === 'production', sameSite: 'lax', maxAge: 60 * 60 * 24 * 7 })
    return res
  } catch (e: any) {
    if (e.name === 'ZodError') return NextResponse.json({ error: '参数错误' }, { status: 400 })
    return NextResponse.json({ error: '服务器错误' }, { status: 500 })
  }
}
