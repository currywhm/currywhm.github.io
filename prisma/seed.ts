import { PrismaClient } from '@prisma/client'
import bcrypt from 'bcryptjs'

const db = new PrismaClient()

async function main() {
  const password = await bcrypt.hash('admin123456', 12)
  const admin = await db.user.upsert({
    where: { email: 'admin@wiki.local' },
    update: {},
    create: {
      name: 'Admin',
      email: 'admin@wiki.local',
      password,
      role: 'ADMIN',
    },
  })
  console.log('Seeded admin:', admin.email)
}

main().catch(console.error).finally(() => db.$disconnect())
