import { type SubmitEvent, type RefObject, useRef, useState } from 'react'

import type { BuildRunRequestResult, LaunchProblem } from '@/components/Scenarios/scenarioLaunchRequest'
import { scenariosApi } from '@/services/api'
import { apiErrorMessage, seedGroupSelectionProblems, selectionProblemsMessage, toApiError } from '@/services/errors'
import type { ScenarioRunSummary } from '@/types'

interface UseScenarioLaunchInput {
  /** The run request built from the current form, or every problem that keeps it from being built. */
  requestResult: BuildRunRequestResult
  /**
   * True while the form's own fields build a request readiness hasn't answered yet, such as while it checks. The
   * request may still be refused, so the list stays; and `requestResult` may still hold what readiness found for an
   * earlier request, so Launch scan opens the confirmation, which waits for the answer.
   */
  awaitingReadiness: boolean
  /** Checks the request again, or null while the form's own fields have problems, which another check can't clear. */
  recheckReadiness: (() => void) | null
  /** Takes the server's refusal of the request's exact seed groups, so the form marks their rows. */
  onSelectionRefused: (err: unknown) => void
  /**
   * Brings the list of problems into view and focuses its first entry. The form owns the list and its scroll
   * area; Launch scan calls it once the list has rendered.
   */
  revealProblems: () => void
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
  submitForm: (event: SubmitEvent<HTMLFormElement>) => void
  dismissPreview: () => void
  changePreviewOpen: (open: boolean) => void
  confirmLaunch: () => Promise<void>
}

/** Runs after the current render commits, so newly shown elements can be measured and take focus. */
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
  awaitingReadiness,
  recheckReadiness,
  onSelectionRefused,
  revealProblems,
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

  // Fixing everything, as readiness confirms, clears the list, so a later problem waits for the next Launch scan.
  if (showProblems && requestResult.ok && !awaitingReadiness) {
    setShowProblems(false)
  }

  const submitForm = (event: SubmitEvent<HTMLFormElement>): void => {
    event.preventDefault()
    if (submitBlocked || isSubmittingRef.current) return
    setApiError(null)
    if (!requestResult.ok && !awaitingReadiness) {
      if (!showProblems || recheckReadiness === null) {
        setShowProblems(true)
        runSoon(revealProblems)
        return
      }
      // The list was already showing, so what it asks for may be fixed outside the form, such as in another tab.
      recheckReadiness()
    }
    setPreviewOpen(true)
  }

  const closePreview = (): void => {
    setPreviewOpen(false)
    // A preview that listed problems leaves them in the form's list, beside the fields that fix them.
    if (!requestResult.ok) {
      setShowProblems(true)
    }
    focusSoon(launchButtonRef)
  }

  const dismissPreview = (): void => {
    if (!submitting) {
      closePreview()
    }
  }

  const changePreviewOpen = (open: boolean): void => {
    if (!submitting) {
      if (open) {
        setPreviewOpen(true)
      } else {
        closePreview()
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
      const error = toApiError(err)
      const selectionProblems = seedGroupSelectionProblems(error)
      setApiError(selectionProblemsMessage(selectionProblems ?? []) ?? apiErrorMessage(error))
      if (selectionProblems) onSelectionRefused(err)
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
    submitForm,
    dismissPreview,
    changePreviewOpen,
    confirmLaunch,
  }
}
