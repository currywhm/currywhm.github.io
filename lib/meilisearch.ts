import { MeiliSearch } from 'meilisearch'

export const meili = new MeiliSearch({
  host: process.env.MEILISEARCH_URL || 'http://localhost:7700',
  apiKey: process.env.MEILISEARCH_KEY || 'masterKey',
})

export const DOCS_INDEX = 'docs'

export async function initMeiliIndex() {
  const index = meili.index(DOCS_INDEX)
  await index.updateSettings({
    searchableAttributes: ['title', 'content', 'excerpt', 'tags'],
    filterableAttributes: ['status', 'authorId', 'tags'],
    sortableAttributes: ['publishedAt', 'viewCount', 'likeCount'],
    displayedAttributes: ['id', 'title', 'slug', 'excerpt', 'tags', 'authorName', 'publishedAt', 'viewCount'],
  })
}

export async function indexDoc(doc: {
  id: string
  title: string
  slug: string
  content: string
  excerpt: string | null
  status: string
  authorId: string
  authorName: string
  tags: string[]
  publishedAt: Date | null
  viewCount: number
  likeCount: number
}) {
  const index = meili.index(DOCS_INDEX)
  await index.addDocuments([{
    ...doc,
    publishedAt: doc.publishedAt?.getTime() ?? null,
  }])
}

export async function removeDocFromIndex(id: string) {
  const index = meili.index(DOCS_INDEX)
  await index.deleteDocument(id)
}
