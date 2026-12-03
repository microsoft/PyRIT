import { agentPaneWidthBounds } from './agentPaneWidth'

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
