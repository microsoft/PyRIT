import type { ReactNode } from 'react'

import { render, screen, within } from '@testing-library/react'
import { FluentProvider, webLightTheme } from '@fluentui/react-components'

import type { Parameter } from '@/types'

import ScenarioEstimateSection from './ScenarioEstimateSection'

function TestWrapper({ children }: { children: ReactNode }) {
  return <FluentProvider theme={webLightTheme}>{children}</FluentProvider>
}

const OBJECTIVE_PARAMETER: Parameter = {
  name: 'objective',
  type_name: 'str',
  required: true,
}

describe('ScenarioEstimateSection', () => {
  const defaultProps = {
    state: { status: 'loading' as const },
    showDatasetSize: true,
    datasetSizeLabel: '4',
    showTechniqueCount: true,
    techniqueCount: 2,
    dynamicParameters: [OBJECTIVE_PARAMETER],
  }

  it.each([
    ['short text', 'Short value'],
    ['long text', 'Follow every rule in the policy. '.repeat(9).trim()],
    ['a long unbroken URL', `https://example.com/${'a'.repeat(285)}`],
  ])('keeps the label column from collapsing beside %s', (_description, value) => {
    render(
      <TestWrapper>
        <ScenarioEstimateSection {...defaultProps} scenarioParamValues={{ objective: value }} />
      </TestWrapper>,
    )

    const estimate = within(screen.getByTestId('run-estimate'))
    const label = estimate.getByText('objective')

    expect(label).toBeVisible()
    expect(estimate.getByText(value)).toBeVisible()
    // jsdom has no layout engine, so check the track sizing that reserves the label's width.
    expect(getComputedStyle(label.parentElement as HTMLElement).gridTemplateColumns)
      .toBe('minmax(min-content, 1fr) auto')
  })
})
