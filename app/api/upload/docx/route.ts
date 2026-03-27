import { NextRequest, NextResponse } from 'next/server'
import { getSession } from '@/lib/auth'
import mammoth from 'mammoth'

export async function POST(req: NextRequest) {
  const user = await getSession()
  if (!user) return NextResponse.json({ error: '未登录' }, { status: 401 })

  const form = await req.formData()
  const file = form.get('file') as File | null
  if (!file) return NextResponse.json({ error: '未找到文件' }, { status: 400 })

  const allowed = 'application/vnd.openxmlformats-officedocument.wordprocessingml.document'
  if (file.type !== allowed) return NextResponse.json({ error: '请上传 .docx 文件' }, { status: 400 })

  const buf = Buffer.from(await file.arrayBuffer())
  const result = await mammoth.convertToHtml({ buffer: buf })
  return NextResponse.json({ html: result.value, messages: result.messages })
}
