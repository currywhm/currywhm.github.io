import { db } from '@/lib/db'
import { redis } from '@/lib/redis'
import bcrypt from 'bcryptjs'
import { nanoid } from 'nanoid'
import { cookies } from 'next/headers'

const SESSION_TTL = 60 * 60 * 24 * 7 // 7 days

export async function hashPassword(password: string) {
  return bcrypt.hash(password, 12)
}

export async function verifyPassword(password: string, hash: string) {
  return bcrypt.compare(password, hash)
}

export async function createSession(userId: string) {
  const token = nanoid(48)
  const expiresAt = new Date(Date.now() + SESSION_TTL * 1000)
  await db.session.create({ data: { userId, token, expiresAt } })
  await redis.setex(`session:${token}`, SESSION_TTL, userId)
  return token
}

export async function getSession() {
  const cookieStore = cookies()
  const token = cookieStore.get('session')?.value
  if (!token) return null
  const cached = await redis.get(`session:${token}`)
  if (cached) {
    const user = await db.user.findUnique({ where: { id: cached } })
    return user
  }
  const session = await db.session.findUnique({
    where: { token },
    include: { user: true },
  })
  if (!session || session.expiresAt < new Date()) return null
  await redis.setex(`session:${token}`, SESSION_TTL, session.userId)
  return session.user
}

export async function deleteSession() {
  const cookieStore = cookies()
  const token = cookieStore.get('session')?.value
  if (!token) return
  await redis.del(`session:${token}`)
  await db.session.deleteMany({ where: { token } })
}
