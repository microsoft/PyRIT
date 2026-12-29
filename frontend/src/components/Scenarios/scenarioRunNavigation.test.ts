import { launchBackPath, scenarioRunBackLink } from './scenarioRunNavigation'

describe('scenarioRunBackLink', () => {
  it('returns to the preset run that opened it', () => {
    expect(scenarioRunBackLink({ suiteExecutionId: 'suite-1', suiteName: 'Nightly', fromScenarioHistory: true }))
      .toEqual({ path: '/scanner/history/suites/executions/suite-1', label: 'Back to Nightly' })
    expect(scenarioRunBackLink({ suiteExecutionId: 'suite-1' }).label).toBe('Back to preset run')
  })

  it('returns to scan history with its filters', () => {
    expect(scenarioRunBackLink({ scenarioHistorySearch: '?status=FAILED' }))
      .toEqual({ path: '/scanner/history?status=FAILED', label: 'Back to scans' })
    expect(scenarioRunBackLink({ fromScenarioHistory: true }))
      .toEqual({ path: '/scanner/history', label: 'Back to scans' })
  })

  it('returns to the operation or the attack history that linked to it', () => {
    expect(scenarioRunBackLink({ operationId: 'op/1', operationName: 'Contoso' }))
      .toEqual({ path: '/operations/op%2F1', label: 'Back to Contoso' })
    expect(scenarioRunBackLink({ operationId: 'op-1' }).label).toBe('Back to operation')
    expect(scenarioRunBackLink({ attackHistorySearch: '?outcome=success' }))
      .toEqual({ path: '/attack/history?outcome=success', label: 'Back to attacks' })
    expect(scenarioRunBackLink({ attackHistorySearch: '' }))
      .toEqual({ path: '/attack/history', label: 'Back to attacks' })
  })

  it('returns to the launched scenario with its Launch view, or the Launch tab', () => {
    expect(scenarioRunBackLink({ scenarioName: 'garak/encoding', launchSearch: '?q=inject&open=garak' })).toEqual({
      path: '/scanner/launch/garak%2Fencoding',
      label: 'Back to scenario',
      state: { launchSearch: '?q=inject&open=garak' },
    })
    expect(scenarioRunBackLink(null)).toEqual({ path: '/scanner/launch', label: 'Back to Launch' })
  })
})

describe('launchBackPath', () => {
  it('returns to the Launch tab with the modules that were open', () => {
    expect(launchBackPath({ launchSearch: '?open=airt&open=garak' })).toBe('/scanner/launch?open=airt&open=garak')
  })

  it.each([null, {}, { launchSearch: '' }, { launchSearch: '/elsewhere' }])(
    'returns to the plain Launch tab without a query from %p',
    (state) => {
      expect(launchBackPath(state)).toBe('/scanner/launch')
    },
  )
})
