import { NextRequest, NextResponse } from 'next/server'
import { meili, DOCS_INDEX, initMeiliIndex } from '@/lib/meilisearch'

export async function GET(req: NextRequest) {
  const { searchParams } = new URL(req.url)
  const q = searchParams.get('q') || ''
  const page = parseInt(searchParams.get('page') || '1')
  const limit = parseInt(searchParams.get('limit') || '10')

  if (!q.trim()) return NextResponse.json({ hits: [], totalHits: 0 })

  try {
    await initMeiliIndex()
    const index = meili.index(DOCS_INDEX)
    const result = await index.search(q, {
      limit,
      offset: (page - 1) * limit,
      attributesToHighlight: ['title', 'content', 'excerpt'],
      highlightPreTag: '<mark>',
      highlightPostTag: '</mark>',
      attributesToCrop: ['content'],
      cropLength: 200,
      filter: 'status = "PUBLISHED"',
    })
    return NextResponse.json({
      hits: result.hits,
      totalHits: result.estimatedTotalHits ?? 0,
      page,
    })
  } catch (e: any) {
    console.error('Search error:', e?.message)
    return NextResponse.json({ hits: [], totalHits: 0, error: e?.message }, { status: 200 })
  }
}
