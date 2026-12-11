import { describe, expect, it } from 'vitest'
import { planFor, retrieve, type RagIndex } from './browserRag'

// 2-d vectors, scale 100: chunk scores are the cosine with the query
const idx: RagIndex = {
  model: 'test',
  dim: 2,
  scale: 100,
  collections: ['aurora_reference', 'aurora_project'],
  sources: ['donki_cme', 'project', 'swpc_glossary', 'swpc_3day'],
  ids: ['g1', 'g2', 'g3', 'g4', 'd1', 'p1', 'l1', 'weak'],
  collection: [0, 0, 0, 0, 0, 1, 0, 0],
  source: [2, 2, 2, 2, 0, 1, 3, 2],
  config: {
    k: 3,
    min_score: 0.25,
    project_patterns: ['\\baccura', '\\b(your|this|the) (model|forecast)s?\\b'],
    current_pattern: '\\b(latest|tonight)\\b',
    groups: {
      project: { collection: 'aurora_project', sources: null },
      static: { collection: 'aurora_reference', sources: ['swpc_glossary'] },
      live: { collection: 'aurora_reference', sources: ['swpc_3day'] },
      donki: { collection: 'aurora_reference', sources: ['donki_cme'] },
    },
    plans: {
      project: [['project', -2], ['static', 2]],
      current: [['live', 1], ['static', 1], ['donki', 1]],
      general: [['static', 2], ['donki', 1]],
    },
  },
}
// rows: g1..g4 close to the query, weak nearly orthogonal (below min_score)
const emb = new Int8Array([100, 0, 99, 14, 97, 24, 95, 31, 90, 43, 80, 60, 70, 71, 10, 99])
const q = new Float32Array([1, 0])

describe('browser retrieval', () => {
  it('routes like rag/route.py', () => {
    expect(planFor('How accurate is your model?', idx.config)).toBe('project')
    expect(planFor('Can I see it tonight?', idx.config)).toBe('current')
    expect(planFor('What is the Kp index?', idx.config)).toBe('general')
  })
  it('fills quotas in order, then tops up with leftovers', () => {
    expect(retrieve('What is Kp?', q, idx, emb).map((h) => h.id)).toEqual(['g1', 'g2', 'd1'])
    // project plan: k-2 = 1 from our reports, then 2 glossary chunks
    expect(retrieve('your model', q, idx, emb).map((h) => h.id)).toEqual(['p1', 'g1', 'g2'])
  })
  it('drops chunks below the score floor', () => {
    const ids = retrieve('What is Kp?', new Float32Array([0, 1]), idx, emb).map((h) => h.id)
    expect(ids).not.toContain('g1') // cosine 0 with this query
  })
})
