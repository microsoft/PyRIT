import { type SubmitEvent, type RefObject, useRef, useState } from 'react'

import type { BuildRunRequestResult, LaunchProblem } from '@/components/Scenarios/scenarioLaunchRequest'
import { scenariosApi } from '@/services/api'
import { apiErrorMessage, toApiError } from '@/services/errors'
import type { ScenarioRunSummary } from '@/types'

interface UseScenarioLaunchInput {
  /** The run request built from the current form, or every problem that keeps it from being built. */
  requestResult: BuildRunRequestResult
  /** Moves to the problem's field; the form owns the fields. Launch scan calls it with the first problem. */
  focusProblem: (problem: LaunchProblem) => void
  /** True when the form can't open the confirmation, for example while a conversation is being edited. */
  submitBlocked: boolean
  /** True when a confirmed launch must not start, for example while the runtime is not ready. */
  launchBlocked: boolean
  onLaunched: (summary: ScenarioRunSummary) => void
}

export interface ScenarioLaunch {
  previewOpen: boolean
  submitting: boolean
  apiError: string | null
  /** What blocks the launch after Launch scan; the list follows the form until everything is fixed. */
  launchProblems: LaunchProblem[]
  /** Synchronous submit state, for guards that run before React re-renders. */
  isSubmitting: () => boolean
  launchButtonRef: RefObject<HTMLButtonElement | null>
  /** The banner for a rejected launch; it takes focus so the reason scrolls into view. */
  apiErrorRef: RefObject<HTMLDivElement | null>
  /** The dataset picker; Go to datasets focuses it. */
  datasetPickerRef: RefObject<HTMLInputElement | null>
  submitForm: (event: SubmitEvent<HTMLFormElement>) => void
  dismissPreview: () => void
  changePreviewOpen: (open: boolean) => void
  confirmLaunch: () => Promise<void>
}

/** Runs after the current render commits, so newly shown elements can take focus. */
function runSoon(callback: () => void): void {
  if (typeof requestAnimationFrame === 'function') {
    requestAnimationFrame(callback)
  } else {
    setTimeout(callback, 0)
  }
}

function focusSoon(ref: RefObject<HTMLElement | null>): void {
  runSoon(() => {
    ref.current?.focus()
  })
}

/** Own the confirmation dialog and the single in-flight launch for a scenario run. */
export function useScenarioLaunch({
  requestResult,
  focusProblem,
  submitBlocked,
  launchBlocked,
  onLaunched,
}: UseScenarioLaunchInput): ScenarioLaunch {
  const [previewOpen, setPreviewOpen] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const [apiError, setApiError] = useState<string | null>(null)
  const [showProblems, setShowProblems] = useState(false)
  // Synchronous guard against a double-submit racing ahead of the state update.
  const isSubmittingRef = useRef(false)
  const launchButtonRef = useRef<HTMLButtonElement | null>(null)
  const apiErrorRef = useRef<HTMLDivElement | null>(null)
  const datasetPickerRef = useRef<HTMLInputElement | null>(null)

  // Fixing everything clears the list, so a later problem waits for the next Launch scan.
  if (showProblems && requestResult.ok) {
    setShowProblems(false)
  }

  const showRequestProblems = (problems: LaunchProblem[]): void => {
    setShowProblems(true)
    const first = problems[0]
    if (first) runSoon(() => focusProblem(first))
  }

  const submitForm = (event: SubmitEvent<HTMLFormElement>): void => {
    event.preventDefault()
    if (submitBlocked || isSubmittingRef.current) return
    setApiError(null)
    if (!requestResult.ok) {
      showRequestProblems(requestResult.problems)
      return
    }
    setPreviewOpen(true)
  }

  const dismissPreview = (): void => {
    if (!submitting) {
      setPreviewOpen(false)
      focusSoon(launchButtonRef)
    }
  }

  const changePreviewOpen = (open: boolean): void => {
    if (!submitting) {
      setPreviewOpen(open)
      if (!open) {
        focusSoon(launchButtonRef)
      }
    }
  }

  const confirmLaunch = async (): Promise<void> => {
    if (isSubmittingRef.current || launchBlocked) {
      return
    }

    setApiError(null)
    if (!requestResult.ok) {
      setPreviewOpen(false)
      showRequestProblems(requestResult.problems)
      return
    }

    isSubmittingRef.current = true
    setSubmitting(true)

    try {
      const summary = await scenariosApi.startRun(requestResult.request)
      setPreviewOpen(false)
      onLaunched(summary)
    } catch (err) {
      setApiError(apiErrorMessage(toApiError(err)))
      setPreviewOpen(false)
      focusSoon(apiErrorRef)
    } finally {
      isSubmittingRef.current = false
      setSubmitting(false)
    }
  }

  return {
    previewOpen,
    submitting,
    apiError,
    launchProblems: showProblems && !requestResult.ok ? requestResult.problems : [],
    isSubmitting: () => isSubmittingRef.current,
    launchButtonRef,
    apiErrorRef,
    datasetPickerRef,
    submitForm,
    dismissPreview,
    changePreviewOpen,
    confirmLaunch,
  }
}
