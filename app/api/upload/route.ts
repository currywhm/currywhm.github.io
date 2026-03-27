import { NextRequest, NextResponse } from 'next/server'
import { getSession } from '@/lib/auth'
import { saveUpload } from '@/lib/upload'

export async function POST(req: NextRequest) {
  const user = await getSession()
  if (!user) return NextResponse.json({ error: '未登录' }, { status: 401 })

  const form = await req.formData()
  const file = form.get('file') as File | null
  if (!file) return NextResponse.json({ error: '未找到文件' }, { status: 400 })

  try {
    const record = await saveUpload(file)
    return NextResponse.json({ path: record.path, id: record.id })
  } catch (e: any) {
    return NextResponse.json({ error: e.message }, { status: 400 })
  }
}
