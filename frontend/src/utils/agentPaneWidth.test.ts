import { clampAgentPaneWidth } from './agentPaneWidth'

describe('clampAgentPaneWidth', () => {
  it.each([
    ['dock at the 240px floor in a 751px app with expanded navigation', 390, 527, false, 240],
    ['keep the default width in a wide app', 390, 1216, false, 390],
    ['keep a 320px workspace beside a docked pane', 520, 700, false, 380],
    ['never dock wider than 600px', 900, 1216, false, 600],
    ['show a docked pane at 300px or more when there is room', 240, 1216, false, 300],
    ['let an overlay cover more of a narrow workspace', 520, 686, true, 520],
    ['fit an overlay into a workspace narrower than 300px', 390, 296, true, 296],
  ])('should %s', (_description: string, width: number, availableWidth: number, overlay: boolean, expected: number) => {
    expect(clampAgentPaneWidth({ width, availableWidth, overlay })).toBe(expected)
  })
})
