import { agentAppLink } from './agentAppLink'

const ORIGIN = 'http://localhost:5173'
const ATTACK_ID = '0b6a1f9e-2c3d-4e5f-8a9b-0c1d2e3f4a5b'
const SCAN_ID = '2d8c3b1a-4e5f-4a71-8cbd-2e3f4a5b6c7d'
const OPERATION_ID = '7f1e2d3c-4b5a-4968-8776-655443322110'
const CONVERSATION_ID = '9a8b7c6d-5e4f-4a3b-9c2d-1e0f9a8b7c6d'

describe('agentAppLink', () => {
  it.each([
    ['an attack', `/attack/chat/${ATTACK_ID}`],
    ["an attack's conversation", `/attack/chat/${ATTACK_ID}/conversations/${CONVERSATION_ID}`],
    ['a conversation ID that is not a UUID', `/attack/chat/${ATTACK_ID}/conversations/branch_2.v1~a`],
    ['a scan', `/scanner/history/${SCAN_ID}`],
    ['an attack in a scan', `/scanner/history/${SCAN_ID}/${ATTACK_ID}`],
    ['an operation', `/operations/${OPERATION_ID}`],
  ])('should open %s in the app', (_case: string, path: string) => {
    expect(agentAppLink(path, ORIGIN)).toBe(path)
  })

  it.each([
    ['a trailing slash', `/attack/chat/${ATTACK_ID}/`, `/attack/chat/${ATTACK_ID}`],
    ['a query and fragment', `/scanner/history/${SCAN_ID}?tab=attacks#top`, `/scanner/history/${SCAN_ID}`],
    ['an absolute URL on the app origin', `${ORIGIN}/operations/${OPERATION_ID}`, `/operations/${OPERATION_ID}`],
    ['an uppercase UUID', `/operations/${OPERATION_ID.toUpperCase()}`, `/operations/${OPERATION_ID.toUpperCase()}`],
  ])('should accept %s', (_case: string, href: string, path: string) => {
    expect(agentAppLink(href, ORIGIN)).toBe(path)
  })

  it.each([
    ['another origin', `https://evil.example/attack/chat/${ATTACK_ID}`],
    ['another port on the same host', `http://localhost:8000/attack/chat/${ATTACK_ID}`],
    ['credentials before the app host', `http://user@localhost:5173/attack/chat/${ATTACK_ID}`],
    ['a protocol-relative URL', `//evil.example/attack/chat/${ATTACK_ID}`],
    ['a protocol-relative URL to the app host', `//localhost:5173/attack/chat/${ATTACK_ID}`],
    ['a backslash host', `/\\evil.example/attack/chat/${ATTACK_ID}`],
    ['javascript:', 'javascript:alert(1)'],
    ['mailto:', 'mailto:someone@example.com'],
    ['data:', 'data:text/html,<p>hi</p>'],
    ['an empty href', ''],
    ['a path relative to the page', `attack/chat/${ATTACK_ID}`],
  ])('should refuse %s', (_case: string, href: string) => {
    expect(agentAppLink(href, ORIGIN)).toBeNull()
  })

  it.each([
    '/', '/config', '/operations', '/attack/chat', '/attack/history', '/scanner/history', `/attacks/${ATTACK_ID}`,
    `/scanner/history/suites/executions/${SCAN_ID}`,
    `/scanner/history/${SCAN_ID}/conversations/${CONVERSATION_ID}`,
    `/attack/chat/${ATTACK_ID}/conversations`,
    `/operations/${OPERATION_ID}/findings`,
    `/Attack/Chat/${ATTACK_ID}`,
    `/operations/${OPERATION_ID}//`,
  ])('should refuse the other app route %s', (path: string) => {
    expect(agentAppLink(path, ORIGIN)).toBeNull()
  })

  it.each([
    ['an attack ID that is not a UUID', '/attack/chat/attack-1'],
    ['a scan ID that is not a UUID', '/scanner/history/scan-1'],
    ['an attack in a scan whose ID is not a UUID', `/scanner/history/${SCAN_ID}/attack-1`],
    ['an operation ID that is not a UUID', '/operations/1'],
    ['a UUID with a suffix', `/operations/${OPERATION_ID}x`],
    ['a conversation ID with a space', `/attack/chat/${ATTACK_ID}/conversations/a b`],
    ['a percent-encoded UUID character', `/operations/${OPERATION_ID.slice(0, -1)}%30`],
  ])('should refuse %s', (_case: string, path: string) => {
    expect(agentAppLink(path, ORIGIN)).toBeNull()
  })

  it.each([
    ['a dot-dot segment that resolves to an allowed route', `/config/../attack/chat/${ATTACK_ID}`],
    ['a dot-dot conversation that resolves to its attack', `/attack/chat/${ATTACK_ID}/conversations/..`],
    ['an encoded dot-dot conversation', `/attack/chat/${ATTACK_ID}/conversations/%2e%2e`],
    ['a dot segment', `/operations/./${OPERATION_ID}`],
    ['a dot conversation', `/attack/chat/${ATTACK_ID}/conversations/.`],
    ['an encoded slash in an ID', `/attack/chat/${ATTACK_ID}%2Fconversations%2F${CONVERSATION_ID}`],
    ['an encoded slash in a conversation ID', `/attack/chat/${ATTACK_ID}/conversations/a%2Fb`],
    ['backslashes the parser reads as slashes', `/attack\\chat\\${ATTACK_ID}`],
    ['a tab the parser removes', `/oper\tations/${OPERATION_ID}`],
  ])('should refuse %s', (_case: string, href: string) => {
    expect(agentAppLink(href, ORIGIN)).toBeNull()
  })
})
