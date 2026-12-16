import { type SubmitEvent, type RefObject, useRef, useState } from 'react'

import type { BuildRunRequestResult, LaunchProblem } from '@/components/Scenarios/scenarioLaunchRequest'
import { scenariosApi } from '@/services/api'
import { apiErrorMessage, toApiError } from '@/services/errors'
import type { ScenarioRunSummary } from '@/types'

interface UseScenarioLaunchInput {
  /** The run request built from the current form, or every problem that keeps it from being built. */
  requestResult: BuildRunRequestResult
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
  /**
   * The list's first entry: its Go to link, or the list itself when that problem has no field. A press with
   * problems focuses it, so the list above Launch scan stays in view and one more press reaches the field.
   */
  firstProblemRef: RefObject<HTMLElement | null>
  /** The banner for a rejected launch; it takes focus so the reason scrolls into view. */
  apiErrorRef: RefObject<HTMLDivElement | null>
  submitForm: (event: SubmitEvent<HTMLFormElement>) => void
  dismissPreview: () => void
  changePreviewOpen: (open: boolean) => void
  confirmLaunch: () => Promise<void>
}

function focusSoon(ref: RefObject<HTMLElement | null>): void {
  const focus = () => {
    ref.current?.focus()
  }
  if (typeof requestAnimationFrame === 'function') {
    requestAnimationFrame(focus)
  } else {
    setTimeout(focus, 0)
  }
}

/** Own the confirmation dialog and the single in-flight launch for a scenario run. */
export function useScenarioLaunch({
  requestResult,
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
  const firstProblemRef = useRef<HTMLElement | null>(null)
  const apiErrorRef = useRef<HTMLDivElement | null>(null)

  // Fixing everything clears the list, so a later problem waits for the next Launch scan.
  if (showProblems && requestResult.ok) {
    setShowProblems(false)
  }

  const submitForm = (event: SubmitEvent<HTMLFormElement>): void => {
    event.preventDefault()
    if (submitBlocked || isSubmittingRef.current) return
    setApiError(null)
    if (!requestResult.ok) {
      setShowProblems(true)
      focusSoon(firstProblemRef)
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
      // Confirm is disabled while the request is invalid, so this guards a change in the same tick. Focus returns
      // to Launch scan, right below the list, as closing the dialog does, rather than racing the dialog's own return.
      setPreviewOpen(false)
      setShowProblems(true)
      focusSoon(launchButtonRef)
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
    firstProblemRef,
    apiErrorRef,
    submitForm,
    dismissPreview,
    changePreviewOpen,
    confirmLaunch,
  }
}
