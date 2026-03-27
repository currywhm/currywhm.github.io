import { writeFile, mkdir } from 'fs/promises'
import { join, extname } from 'path'
import { nanoid } from 'nanoid'
import sharp from 'sharp'
import { db } from '@/lib/db'

const UPLOAD_DIR = process.env.UPLOAD_DIR || './uploads'
const MAX_SIZE = 10 * 1024 * 1024
const ALLOWED_IMAGE = ['image/jpeg', 'image/png', 'image/gif', 'image/webp']
const ALLOWED_DOC = ['application/vnd.openxmlformats-officedocument.wordprocessingml.document']

export async function saveUpload(file: File) {
  if (file.size > MAX_SIZE) throw new Error('File too large (max 10MB)')
  const isImage = ALLOWED_IMAGE.includes(file.type)
  const isDoc = ALLOWED_DOC.includes(file.type)
  if (!isImage && !isDoc) throw new Error('Unsupported file type')

  const dir = join(UPLOAD_DIR, isImage ? 'images' : 'docs')
  await mkdir(dir, { recursive: true })

  const ext = extname(file.name) || (isImage ? '.jpg' : '.docx')
  const filename = `${nanoid()}${ext}`
  const filepath = join(dir, filename)
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const inputBuf: any = Buffer.from(await file.arrayBuffer())

  if (isImage) {
    const processed = await sharp(inputBuf)
      .resize({ width: 1920, withoutEnlargement: true })
      .webp({ quality: 85 })
      .toBuffer()
    const webpName = filename.replace(ext, '.webp')
    await writeFile(join(dir, webpName), processed)
    const record = await db.upload.create({
      data: { filename: webpName, path: `/uploads/images/${webpName}`, mimeType: 'image/webp', size: processed.length },
    })
    return record
  }

  await writeFile(filepath, inputBuf)
  const record = await db.upload.create({
    data: { filename, path: `/uploads/docs/${filename}`, mimeType: file.type, size: file.size },
  })
  return record
}
