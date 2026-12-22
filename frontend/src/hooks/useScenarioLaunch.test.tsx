import type { SubmitEvent } from 'react'

import { act, renderHook, waitFor } from '@testing-library/react'

import type { BuildRunRequestResult, LaunchProblem } from '@/components/Scenarios/scenarioLaunchRequest'
import { scenariosApi } from '@/services/api'
import type { ScenarioRunSummary } from '@/types'

import { useScenarioLaunch } from './useScenarioLaunch'

jest.mock('@/services/api', () => ({ scenariosApi: { startRun: jest.fn() } }))
const startRun = jest.mocked(scenariosApi.startRun)

const VALID: BuildRunRequestResult = { ok: true, request: { scenario_name: 'scenario', target_name: 'target' } }
const SUMMARY = { scenario_result_id: 'run-1' } as ScenarioRunSummary
const NO_TARGET: LaunchProblem = { field: 'target', message: 'Select a target.' }
const NO_TECHNIQUE: LaunchProblem = { field: 'techniques', message: 'Select at least one attack technique.' }
const TOO_FEW_DATASETS: LaunchProblem = { field: 'datasets', message: 'Select a dataset.' }
/** The backend's 422 problem body for a blank dataset name (middleware/error_handlers.py). */
const BLANK_DATASET_NAME = {
  isAxiosError: true,
  response: {
    status: 422,
    data: {
      type: '/errors/validation-error',
      title: 'Validation Error',
      status: 422,
      detail: 'Request validation failed',
      instance: '/api/scenarios/runs',
      errors: [{
        field: 'body.datasets.sources.0.name',
        message: 'Value error, Dataset names must be non-empty.',
        code: 'value_error',
      }],
    },
  },
}

interface Props {
  requestResult?: BuildRunRequestResult
  submitBlocked?: boolean
  launchBlocked?: boolean
  checkSettled?: boolean
}

function renderLaunch(initial: Props = {}) {
  const onLaunched = jest.fn()
  const revealProblems = jest.fn()
  const view = renderHook(
    ({ requestResult = VALID, submitBlocked = false, launchBlocked = false, checkSettled = true }: Props) =>
      useScenarioLaunch({ requestResult, revealProblems, submitBlocked, launchBlocked, checkSettled, onLaunched }),
    { initialProps: initial },
  )
  return { view, onLaunched, revealProblems }
}

function invalid(...problems: LaunchProblem[]): BuildRunRequestResult {
  return { ok: false, problems }
}

function submitEvent(): SubmitEvent<HTMLFormElement> {
  return { preventDefault: jest.fn() } as unknown as SubmitEvent<HTMLFormElement>
}

describe('useScenarioLaunch', () => {
  beforeEach(() => startRun.mockReset())

  it('opens the confirmation only for a valid request', () => {
    const { view } = renderLaunch({ requestResult: invalid(NO_TARGET) })
    act(() => view.result.current.submitForm(submitEvent()))
    expect(view.result.current.previewOpen).toBe(false)

    view.rerender({ requestResult: VALID })
    act(() => view.result.current.submitForm(submitEvent()))
    expect(view.result.current.previewOpen).toBe(true)
    expect(view.result.current.launchProblems).toEqual([])
  })

  it('lists every problem after Launch scan and reveals the list once, without opening the confirmation', async () => {
    const { view, revealProblems } = renderLaunch({ requestResult: invalid(NO_TARGET, NO_TECHNIQUE) })
    expect(view.result.current.launchProblems).toEqual([])

    act(() => view.result.current.submitForm(submitEvent()))

    expect(view.result.current.previewOpen).toBe(false)
    expect(view.result.current.launchProblems).toEqual([NO_TARGET, NO_TECHNIQUE])
    await waitFor(() => expect(revealProblems).toHaveBeenCalledTimes(1))
  })

  it('follows the form while problems are listed, then waits for the next press once all are fixed', () => {
    const { view } = renderLaunch({ requestResult: invalid(NO_TARGET, NO_TECHNIQUE) })
    act(() => view.result.current.submitForm(submitEvent()))

    // Fixing one problem removes it from the list.
    view.rerender({ requestResult: invalid(NO_TECHNIQUE) })
    expect(view.result.current.launchProblems).toEqual([NO_TECHNIQUE])

    // Fixing all of them clears the list; a later problem waits for the next Launch scan.
    view.rerender({ requestResult: VALID })
    expect(view.result.current.launchProblems).toEqual([])
    view.rerender({ requestResult: invalid(TOO_FEW_DATASETS) })
    expect(view.result.current.launchProblems).toEqual([])

    act(() => view.result.current.submitForm(submitEvent()))
    expect(view.result.current.launchProblems).toEqual([TOO_FEW_DATASETS])
  })

  it('returns problems that remain after the library rechecks an edited request, without another press', () => {
    const { view } = renderLaunch({ requestResult: invalid(NO_TECHNIQUE) })
    act(() => view.result.current.submitForm(submitEvent()))

    // An unrelated edit starts a new check; until it answers, the form alone looks valid.
    view.rerender({ requestResult: VALID, checkSettled: false })
    expect(view.result.current.launchProblems).toEqual([])
    view.rerender({ requestResult: invalid(NO_TECHNIQUE), checkSettled: true })

    expect(view.result.current.launchProblems).toEqual([NO_TECHNIQUE])
  })

  it('lists what blocks the request after a preview that could not launch closes', () => {
    const { view } = renderLaunch()
    act(() => view.result.current.submitForm(submitEvent()))
    view.rerender({ requestResult: invalid(NO_TARGET) })

    act(() => view.result.current.dismissPreview())

    expect(view.result.current.previewOpen).toBe(false)
    expect(view.result.current.launchProblems).toEqual([NO_TARGET])
  })

  it('lists problems the library reports after a preview closed while its check was still running', () => {
    const { view } = renderLaunch()
    act(() => view.result.current.submitForm(submitEvent()))
    view.rerender({ requestResult: VALID, checkSettled: false })

    act(() => view.result.current.dismissPreview())
    expect(view.result.current.launchProblems).toEqual([])
    view.rerender({ requestResult: invalid(NO_TARGET), checkSettled: true })

    expect(view.result.current.launchProblems).toEqual([NO_TARGET])
  })

  it('does not open the confirmation while submitting is blocked', () => {
    const { view } = renderLaunch({ submitBlocked: true })
    act(() => view.result.current.submitForm(submitEvent()))

    expect(view.result.current.previewOpen).toBe(false)
  })

  it('starts one run when confirm is pressed twice in the same tick', async () => {
    let finish: (summary: ScenarioRunSummary) => void = () => {}
    startRun.mockReturnValue(new Promise((resolve) => { finish = resolve }))
    const { view, onLaunched } = renderLaunch()
    act(() => view.result.current.submitForm(submitEvent()))

    let first: Promise<void> = Promise.resolve()
    let second: Promise<void> = Promise.resolve()
    act(() => {
      first = view.result.current.confirmLaunch()
      second = view.result.current.confirmLaunch()
    })
    expect(view.result.current.submitting).toBe(true)
    await act(async () => {
      finish(SUMMARY)
      await Promise.all([first, second])
    })

    expect(startRun).toHaveBeenCalledTimes(1)
    expect(startRun).toHaveBeenCalledWith(VALID.ok ? VALID.request : undefined)
    expect(onLaunched).toHaveBeenCalledWith(SUMMARY)
    expect(view.result.current.previewOpen).toBe(false)
    expect(view.result.current.submitting).toBe(false)
  })

  it('keeps the form and shows the error when the launch fails', async () => {
    startRun.mockRejectedValue({ isAxiosError: true, response: { status: 409, data: { detail: 'Already running.' } } })
    const { view, onLaunched } = renderLaunch()
    act(() => view.result.current.submitForm(submitEvent()))

    await act(async () => { await view.result.current.confirmLaunch() })

    expect(onLaunched).not.toHaveBeenCalled()
    expect(view.result.current.apiError).toBe('Already running.')
    expect(view.result.current.previewOpen).toBe(false)
    expect(view.result.current.submitting).toBe(false)
  })

  it('focuses the error banner, not Launch scan, when the launch is rejected', async () => {
    startRun.mockRejectedValue({ isAxiosError: true, response: { status: 400, data: { detail: 'Select a dataset.' } } })
    const { view } = renderLaunch()
    const banner = document.createElement('div')
    banner.tabIndex = -1
    const button = document.createElement('button')
    document.body.append(banner, button)
    view.result.current.apiErrorRef.current = banner
    view.result.current.launchButtonRef.current = button
    act(() => view.result.current.submitForm(submitEvent()))

    await act(async () => { await view.result.current.confirmLaunch() })

    await waitFor(() => expect(banner).toHaveFocus())
    banner.remove()
    button.remove()
  })

  it('shows the field messages of a rejected request', async () => {
    startRun.mockRejectedValue(BLANK_DATASET_NAME)
    const { view } = renderLaunch()
    act(() => view.result.current.submitForm(submitEvent()))

    await act(async () => { await view.result.current.confirmLaunch() })

    expect(view.result.current.apiError)
      .toBe('Request validation failed: datasets.sources.0.name: Dataset names must be non-empty.')
  })

  it('does not start a run while launching is blocked', async () => {
    const { view } = renderLaunch({ launchBlocked: true })

    await act(async () => { await view.result.current.confirmLaunch() })

    expect(startRun).not.toHaveBeenCalled()
  })

  it('closes the confirmation and lists the problems of a request that became invalid', async () => {
    const { view, revealProblems } = renderLaunch()
    const button = document.createElement('button')
    document.body.append(button)
    view.result.current.launchButtonRef.current = button
    act(() => view.result.current.submitForm(submitEvent()))
    view.rerender({ requestResult: invalid(NO_TECHNIQUE) })

    await act(async () => { await view.result.current.confirmLaunch() })

    expect(startRun).not.toHaveBeenCalled()
    expect(view.result.current.previewOpen).toBe(false)
    expect(view.result.current.launchProblems).toEqual([NO_TECHNIQUE])
    // Focus returns to Launch scan, right below the list, as closing the dialog does.
    await waitFor(() => expect(button).toHaveFocus())
    expect(revealProblems).not.toHaveBeenCalled()
    button.remove()
  })

  it('keeps the confirmation open while a launch is in flight', async () => {
    startRun.mockReturnValue(new Promise(() => {}))
    const { view } = renderLaunch()
    act(() => view.result.current.submitForm(submitEvent()))
    act(() => { void view.result.current.confirmLaunch() })

    act(() => view.result.current.dismissPreview())
    act(() => view.result.current.changePreviewOpen(false))

    expect(view.result.current.previewOpen).toBe(true)
  })

  it('closes the confirmation on cancel', () => {
    const { view } = renderLaunch()
    act(() => view.result.current.submitForm(submitEvent()))

    act(() => view.result.current.dismissPreview())

    expect(view.result.current.previewOpen).toBe(false)
    expect(startRun).not.toHaveBeenCalled()
  })
})
