import type { ViewName } from '@/components/Sidebar/Navigation'
import type { AgentPageReference } from '@/types'

import { pageReferenceFromPath } from './pageReference'

const ATTACK_ID = '0b6a1f9e-2c3d-4e5f-8a9b-0c1d2e3f4a5b'
const SCAN_ID = '2d8c3b1a-4e5f-4a71-8cbd-2e3f4a5b6c7d'

describe('pageReferenceFromPath', () => {
  it.each([
    ['an attack', `/attack/chat/${ATTACK_ID}`, 'chat', { kind: 'attack', id: ATTACK_ID }],
    ["an attack's conversation", `/attack/chat/${ATTACK_ID}/conversations/conversation-1`, 'chat', { kind: 'attack', id: ATTACK_ID }],
    ['a scan', `/scanner/history/${SCAN_ID}`, 'scenarios', { kind: 'scan', id: SCAN_ID }],
    ["a scan's attack as the attack", `/scanner/history/${SCAN_ID}/${ATTACK_ID}`, 'scenarios', { kind: 'attack', id: ATTACK_ID }],
  ])('should refer to %s by its ID', (_case: string, pathname: string, view: ViewName, reference: AgentPageReference) => {
    expect(pageReferenceFromPath(pathname, view)).toEqual(reference)
  })

  it.each([
    ['home', 'Home'],
    ['chat', 'Attacks'],
    ['scenarios', 'Scanner'],
    ['analytics', 'Analytics'],
    ['operations', 'Operations'],
    ['datasets', 'Datasets'],
    ['registry', 'Registry'],
    ['configuration', 'Configuration'],
  ])('should refer to the %s view by its navigation label', (view: ViewName, name: string) => {
    expect(pageReferenceFromPath('/page', view)).toEqual({ kind: 'page', name })
  })

  it.each([
    ['/attack/chat/not-an-id', 'chat', 'Attacks'],
    ['/attack/chat/not-an-id/conversations/conversation-1', 'chat', 'Attacks'],
    ['/scanner/history/not-an-id', 'scenarios', 'Scanner'],
    [`/scanner/history/${SCAN_ID}/not-an-id`, 'scenarios', 'Scanner'],
  ])('should refer to %s, whose ID is not a UUID, by the page App shows there', (
    pathname: string, view: ViewName, name: string,
  ) => {
    expect(pageReferenceFromPath(pathname, view)).toEqual({ kind: 'page', name })
  })
})
