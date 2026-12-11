import { useCallback } from 'react'

import { Toast, ToastTitle, useToastController } from '@fluentui/react-components'
import type { ToastIntent } from '@fluentui/react-components'

/** The id of the one app-level `Toaster` that `AppToaster` renders. */
export const APP_TOASTER_ID = 'app-toaster'

/**
 * Shows a short confirmation in the app's toaster, such as "Copied".
 * Toasts dismiss themselves and announce politely, except errors, which announce assertively;
 * anything the user must act on belongs in a MessageBar.
 */
export function useAppToast(): (title: string, intent?: ToastIntent) => void {
  const { dispatchToast } = useToastController(APP_TOASTER_ID)
  return useCallback((title: string, intent: ToastIntent = 'success') => {
    // Fluent announces success and warning toasts assertively unless told otherwise.
    const politeness = intent === 'error' ? 'assertive' : 'polite'
    dispatchToast(<Toast><ToastTitle>{title}</ToastTitle></Toast>, { intent, politeness })
  }, [dispatchToast])
}
