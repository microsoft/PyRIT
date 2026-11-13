import { agentPaneWidthBounds, clampAgentPaneWidth } from './agentPaneWidth'

describe('agentPaneWidthBounds', () => {
  it.each([
    ['allow 300 to 600px in a wide app', 1216, false, { min: 300, max: 600 }],
    ['keep a 320px workspace beside a docked pane', 700, false, { min: 300, max: 380 }],
    ['hold a docked pane at 240px when space is short', 527, false, { min: 240, max: 240 }],
    ['let an overlay span a narrow workspace', 296, true, { min: 296, max: 296 }],
    ['allow 300 to 600px before the workspace is measured', Number.POSITIVE_INFINITY, false, { min: 300, max: 600 }],
  ])('should %s', (_description: string, availableWidth: number, overlay: boolean, expected: { min: number; max: number }) => {
    expect(agentPaneWidthBounds({ availableWidth, overlay })).toEqual(expected)
  })
})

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
