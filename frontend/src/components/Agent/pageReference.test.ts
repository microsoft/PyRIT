import type { AgentPageReference } from '@/types'

import { pageReferenceFromPath } from './pageReference'

const ATTACK_ID = '0b6a1f9e-2c3d-4e5f-8a9b-0c1d2e3f4a5b'
const SCAN_ID = '2d8c3b1a-4e5f-4a71-8cbd-2e3f4a5b6c7d'

describe('pageReferenceFromPath', () => {
  it.each([
    ['an attack', `/attack/chat/${ATTACK_ID}`, { kind: 'attack', id: ATTACK_ID }],
    ["an attack's conversation", `/attack/chat/${ATTACK_ID}/conversations/conversation-1`, { kind: 'attack', id: ATTACK_ID }],
    ['a scan', `/scanner/history/${SCAN_ID}`, { kind: 'scan', id: SCAN_ID }],
    ["a scan's attack as the attack", `/scanner/history/${SCAN_ID}/${ATTACK_ID}`, { kind: 'attack', id: ATTACK_ID }],
  ])('should refer to %s by its ID', (_case: string, pathname: string, reference: AgentPageReference) => {
    expect(pageReferenceFromPath(pathname)).toEqual(reference)
  })

  it.each([
    ['/', 'Home'],
    ['/attack/chat', 'Attacks'],
    ['/attack/history', 'Attacks'],
    ['/scanner', 'Scanner'],
    ['/scanner/launch/garak.encoding', 'Scanner'],
    ['/scanner/history', 'Scanner'],
    ['/scanner/history/suites/executions/execution-1', 'Scanner'],
    ['/analytics', 'Analytics'],
    ['/operations/operation-1', 'Operations'],
    ['/datasets/generate/new', 'Datasets'],
    ['/registry/converters', 'Registry'],
    ['/config', 'Configuration'],
  ])('should refer to %s by its navigation label', (pathname: string, name: string) => {
    expect(pageReferenceFromPath(pathname)).toEqual({ kind: 'page', name })
  })

  it.each([
    ['/attack/chat/not-an-id', 'Attacks'],
    ['/attack/chat/not-an-id/conversations/conversation-1', 'Attacks'],
    ['/scanner/history/not-an-id', 'Scanner'],
    [`/scanner/history/${SCAN_ID}/not-an-id`, 'Scanner'],
  ])('should refer to %s by its page when the ID is not a UUID', (pathname: string, name: string) => {
    expect(pageReferenceFromPath(pathname)).toEqual({ kind: 'page', name })
  })

  it.each(['/nowhere', '/attack'])('should refer to nothing at %s, which no page matches', (pathname: string) => {
    expect(pageReferenceFromPath(pathname)).toBeNull()
  })
})
