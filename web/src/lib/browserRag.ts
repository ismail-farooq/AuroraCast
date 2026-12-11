// the chatbot's search, run in the browser with transformers.js (for the vercel site, which
// has no server with the vector database). the question is embedded with the same model the
// index was built with (an onnx copy of all-MiniLM-L6-v2), compared with every chunk, and
// the routing rules from rag/route.py (shipped in index.json by `python -m rag.export_web`)
// pick which chunks go to the chat function. only chunk ids leave the browser.

export interface RagConfig {
  k: number
  min_score: number
  project_patterns: string[]
  current_pattern: string
  groups: Record<string, { collection: string; sources: string[] | null }>
  plans: Record<string, [string, number][]>
}

export interface RagIndex {
  model: string
  dim: number
  scale: number
  collections: string[]
  sources: string[]
  ids: string[]
  collection: number[]
  source: number[]
  config: RagConfig
}

export interface Hit {
  id: string
  score: number
}

/** which plan a question uses, same rules as route.plan_for */
export function planFor(q: string, cfg: RagConfig): string {
  if (new RegExp(cfg.project_patterns.join('|'), 'i').test(q)) return 'project'
  return new RegExp(cfg.current_pattern, 'i').test(q) ? 'current' : 'general'
}

/** top k chunks of one group (collection + optional sources) above the score floor */
export function searchGroup(qEmb: Float32Array, idx: RagIndex, emb: Int8Array, group: string): Hit[] {
  const { collection, sources } = idx.config.groups[group]
  const c = idx.collections.indexOf(collection)
  const allowed = sources ? new Set(sources.map((s) => idx.sources.indexOf(s))) : null
  const d = idx.dim
  const hits: Hit[] = []
  for (let i = 0; i < idx.ids.length; i++) {
    if (idx.collection[i] !== c || (allowed && !allowed.has(idx.source[i]))) continue
    let dot = 0
    for (let j = 0, o = i * d; j < d; j++) dot += qEmb[j] * emb[o + j]
    hits.push({ id: idx.ids[i], score: dot / idx.scale })
  }
  hits.sort((a, b) => b.score - a.score)
  return hits.slice(0, idx.config.k).filter((h) => h.score >= idx.config.min_score)
}

/** the k chunks for a question, same quotas as route.retrieve */
export function retrieve(q: string, qEmb: Float32Array, idx: RagIndex, emb: Int8Array): Hit[] {
  const k = idx.config.k
  const out: Hit[] = []
  const rest: Hit[] = []
  for (const [group, n] of idx.config.plans[planFor(q, idx.config)]) {
    const hits = searchGroup(qEmb, idx, emb, group)
    const quota = n >= 0 ? n : k + n
    out.push(...hits.slice(0, quota))
    rest.push(...hits.slice(quota))
  }
  return [...out, ...rest].slice(0, k)
}

type Embed = (text: string) => Promise<Float32Array>
let loading: Promise<{ idx: RagIndex; emb: Int8Array; embed: Embed }> | null = null

/** loads the index and the embedding model once (about 30 MB, cached by the browser after) */
export function loadRag(base = '/rag') {
  loading ??= (async () => {
    const [idx, buf] = await Promise.all([
      fetch(`${base}/index.json`).then((r) => {
        if (!r.ok) throw new Error(`chat index missing (HTTP ${r.status})`)
        return r.json() as Promise<RagIndex>
      }),
      fetch(`${base}/emb.bin`).then((r) => r.arrayBuffer()),
    ])
    const { pipeline } = await import('@huggingface/transformers')
    const extractor = await pipeline('feature-extraction', idx.model, { dtype: 'q8' })
    const embed: Embed = async (text) => {
      const t = await extractor(text, { pooling: 'mean', normalize: true })
      return t.data as Float32Array
    }
    return { idx, emb: new Int8Array(buf), embed }
  })()
  loading.catch(() => {
    loading = null // let the next question try again
  })
  return loading
}

/** chunk ids for a question */
export async function chunkIdsFor(q: string): Promise<string[]> {
  const { idx, emb, embed } = await loadRag()
  return retrieve(q, await embed(q), idx, emb).map((h) => h.id)
}
