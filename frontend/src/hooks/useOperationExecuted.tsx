import { createContext, useContext, useEffect, useEffectEvent, useState, type ReactNode } from 'react'

import type { AgentCall } from '@/types'

type ExecutedListener = (call: AgentCall) => void

interface OperationExecutedChannel {
  readonly notify: ExecutedListener
  readonly subscribe: (listener: ExecutedListener) => () => void
}

// Without a provider, nothing is announced and nothing is heard.
const OperationExecutedContext = createContext<OperationExecutedChannel>({
  notify: () => {},
  subscribe: () => () => {},
})

function createChannel(): OperationExecutedChannel {
  const listeners = new Set<ExecutedListener>()
  return {
    notify: (call: AgentCall) => { for (const listener of listeners) listener(call) },
    subscribe: (listener: ExecutedListener) => {
      listeners.add(listener)
      return () => { listeners.delete(listener) }
    },
  }
}

/** Shares the calls the owner approves in this tab with the pages that refresh after them. */
export function OperationExecutedProvider({ children }: { readonly children: ReactNode }) {
  const [channel] = useState(createChannel)
  return <OperationExecutedContext.Provider value={channel}>{children}</OperationExecutedContext.Provider>
}

/** Returns the function that tells mounted pages a call the owner approved in this tab ran. Send it once per call. */
// eslint-disable-next-line react-refresh/only-export-components
export function useNotifyOperationExecuted(): ExecutedListener {
  return useContext(OperationExecutedContext).notify
}

/** Calls `onExecuted` with each call this tab confirms ran while the component is mounted. */
// eslint-disable-next-line react-refresh/only-export-components
export function useOperationExecuted(onExecuted: ExecutedListener): void {
  const { subscribe } = useContext(OperationExecutedContext)
  const handle = useEffectEvent(onExecuted)
  useEffect(() => subscribe((call: AgentCall) => { handle(call) }), [subscribe])
}
