import { NextRequest, NextResponse } from 'next/server'
import { db } from '@/lib/db'

export async function POST(_req: NextRequest, { params }: { params: { id: string } }) {
  await db.doc.update({
    where: { id: params.id },
    data: { shareCount: { increment: 1 } },
  })
  return NextResponse.json({ ok: true })
}
