import { createContext, useCallback, useContext, useEffect, useRef, useState } from 'react'
import type { ReactNode } from 'react'

import type {
  AttackSummary, MessageSendObservation, MessageSendStatus, RegisteredComponentReference,
  RunScenarioRequest, ScorerInstance, TargetInstance, TargetPreferences, TargetReference, UserPreferences,
} from '@/types'
import { observeMessageSend } from '@/services/messageSendObservation'
import { toApiError } from '@/services/errors'
import { resolveChatScorerReference } from '@/utils/scorerPresentation'
import { targetReference } from '@/utils/targetIdentity'
import {
  DEFAULT_USER_PREFERENCES,
  readUserPreferences,
  userPreferencesStorageKey,
  writeUserPreferences,
} from '@/utils/userPreferences'

interface PreferenceState {
  preferences: UserPreferences
  error: string | null
}

interface UserPreferencesContextValue extends PreferenceState {
  updatePreferences: (update: (current: UserPreferences) => UserPreferences) => void
  rememberUse: (targets: Partial<TargetPreferences>, chatScorer?: RegisteredComponentReference | null) => void
  observeChatSend: (
    attackId: string, acceptance: Promise<MessageSendStatus>, target: TargetReference,
    scorerChoice: RegisteredComponentReference | null | undefined, scorerExplicit: boolean, scorers: ScorerInstance[],
  ) => MessageSendObservation
  rememberScanTargets: (
    targets: TargetInstance[], request: Pick<RunScenarioRequest, 'target_name' | 'adversarial_target_name'>,
  ) => void
}

const UserPreferencesContext = createContext<UserPreferencesContextValue | null>(null)

function readPreferences(accountKey: string | null): PreferenceState {
  if (accountKey === null) return { preferences: DEFAULT_USER_PREFERENCES, error: null }
  try {
    return { preferences: readUserPreferences(accountKey), error: null }
  } catch {
    return {
      preferences: DEFAULT_USER_PREFERENCES,
      error: 'Could not read saved user preferences.',
    }
  }
}

/** Key this provider by account so state and pending updates cannot cross account boundaries. */
export function UserPreferencesProvider({
  accountKey,
  children,
}: {
  accountKey: string | null
  children: ReactNode
}) {
  const [state, setState] = useState<PreferenceState>(() => readPreferences(accountKey))
  const preferencesRef = useRef(state.preferences)
  const pendingUpdates = useRef<Array<(current: UserPreferences) => UserPreferences>>([])

  useEffect(() => {
    if (accountKey === null) return
    const synchronize = (event: StorageEvent): void => {
      if (event.storageArea !== window.localStorage
        || (event.key !== null && event.key !== userPreferencesStorageKey(accountKey))) return
      const stored = readPreferences(accountKey)
      if (stored.error) {
        setState({ preferences: preferencesRef.current, error: stored.error })
        return
      }
      const preferences = pendingUpdates.current.reduce(
        (current: UserPreferences, update) => update(current), stored.preferences,
      )
      preferencesRef.current = preferences
      const hasPendingUpdates = pendingUpdates.current.length > 0
      setState((current: PreferenceState) => ({
        preferences,
        error: hasPendingUpdates ? current.error : null,
      }))
    }
    window.addEventListener('storage', synchronize)
    return () => { window.removeEventListener('storage', synchronize) }
  }, [accountKey])

  const updatePreferences = useCallback((update: (current: UserPreferences) => UserPreferences): void => {
    const preferences = update(preferencesRef.current)
    preferencesRef.current = preferences
    pendingUpdates.current.push(update)
    setState((current: PreferenceState) => ({ preferences, error: current.error }))

    const reportSaveFailure = (): void => {
      setState({
        preferences: preferencesRef.current,
        error: 'Preferences apply in this session only. Could not save them in this browser.',
      })
    }
    const persist = (): void => {
      if (pendingUpdates.current.length === 0) return
      try {
        if (accountKey === null) throw new Error('Account identity is not ready.')
        const stored = readPreferences(accountKey)
        const merged = stored.error ? preferencesRef.current : pendingUpdates.current.reduce(
          (current: UserPreferences, applyUpdate) => applyUpdate(current), stored.preferences,
        )
        writeUserPreferences(accountKey, merged)
        pendingUpdates.current = []
        preferencesRef.current = merged
        setState({ preferences: merged, error: null })
      } catch {
        reportSaveFailure()
      }
    }
    // Serialize cross-tab read/modify/write on HTTPS and localhost. Older or
    // insecure browsers still merge with the latest stored values on each edit.
    // eslint-disable-next-line @typescript-eslint/no-unnecessary-condition -- navigator.locks is unavailable in insecure contexts and older browsers despite the lib type
    if (accountKey !== null && navigator.locks) {
      void navigator.locks.request(userPreferencesStorageKey(accountKey), persist).catch(reportSaveFailure)
    } else {
      persist()
    }
  }, [accountKey])

  const rememberUse = useCallback((
    targets: Partial<TargetPreferences>, chatScorer?: RegisteredComponentReference | null,
  ): void => {
    updatePreferences((current: UserPreferences) => ({
      ...current,
      lastUsedTargets: { objective: null, adversarial: null, ...current.lastUsedTargets, ...targets },
      ...(chatScorer !== undefined ? { lastUsedChatScorer: chatScorer } : {}),
    }))
  }, [updatePreferences])

  const rememberScanTargets = useCallback((
    targets: TargetInstance[], request: Pick<RunScenarioRequest, 'target_name' | 'adversarial_target_name'>,
  ): void => {
    const objectiveTarget = targets.find((target: TargetInstance) => target.target_registry_name === request.target_name)
    const adversarialTarget = targets.find((target: TargetInstance) =>
      target.target_registry_name === request.adversarial_target_name)
    if (objectiveTarget || adversarialTarget) rememberUse({
      ...(objectiveTarget ? { objective: targetReference(objectiveTarget) } : {}),
      ...(adversarialTarget ? { adversarial: targetReference(adversarialTarget) } : {}),
    })
  }, [rememberUse])

  const observeChatSend = useCallback((
    attackId: string, acceptance: Promise<MessageSendStatus>, target: TargetReference,
    scorerChoice: RegisteredComponentReference | null | undefined, scorerExplicit: boolean, scorers: ScorerInstance[],
  ): MessageSendObservation => observeMessageSend(
    attackId, acceptance,
    (_progress: MessageSendStatus, attack: AttackSummary): void => {
      const scorerUsed = !attack.chat_scorer_inherited && (attack.objective.trim() || scorerExplicit)
        ? attack.chat_scorer
          ? resolveChatScorerReference(attack.chat_scorer, scorers)
          : scorerChoice === null ? null : undefined
        : undefined
      rememberUse({ objective: target }, scorerUsed)
    },
    (cause: unknown): void => {
      setState((current: PreferenceState) => ({
        ...current,
        error: `Could not confirm last-used chat preferences. ${toApiError(cause).detail}`,
      }))
    },
  ), [rememberUse])

  return (
    <UserPreferencesContext.Provider value={{ ...state, updatePreferences, rememberUse, rememberScanTargets, observeChatSend }}>
      {children}
    </UserPreferencesContext.Provider>
  )
}

// eslint-disable-next-line react-refresh/only-export-components
export function useUserPreferences(): UserPreferencesContextValue {
  const context = useContext(UserPreferencesContext)
  if (context === null) throw new Error('User preferences require UserPreferencesProvider.')
  return context
}
