import { clsx, type ClassValue } from 'clsx'
import { twMerge } from 'tailwind-merge'
import slugify from 'slugify'

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

export function makeSlug(title: string) {
  return slugify(title, { lower: true, strict: true, locale: 'zh' }) + '-' + Date.now().toString(36)
}

export function stripHtml(html: string) {
  return html.replace(/<[^>]*>/g, ' ').replace(/\s+/g, ' ').trim()
}

export function excerpt(html: string, length = 160) {
  return stripHtml(html).slice(0, length)
}
