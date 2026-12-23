import { useEffect, useEffectEvent } from 'react'

import type { AgentCall } from '@/types'

const OPERATION_EXECUTED_EVENT = 'pyrit:operation-executed'

/** Tells mounted pages that a call the owner approved in this tab ran. Send it once per call. */
export function notifyOperationExecuted(call: AgentCall): void {
  window.dispatchEvent(new CustomEvent<AgentCall>(OPERATION_EXECUTED_EVENT, { detail: call }))
}

/** Calls `onExecuted` with each call this tab confirms ran while the component is mounted. */
export function useOperationExecuted(onExecuted: (call: AgentCall) => void): void {
  const handle = useEffectEvent(onExecuted)
  useEffect(() => {
    const listener = (event: Event): void => { handle((event as CustomEvent<AgentCall>).detail) }
    window.addEventListener(OPERATION_EXECUTED_EVENT, listener)
    return () => { window.removeEventListener(OPERATION_EXECUTED_EVENT, listener) }
  }, [])
}
