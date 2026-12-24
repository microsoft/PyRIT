import type { ComponentProps, ReactNode } from 'react'

import { FluentProvider, webLightTheme } from '@fluentui/react-components'
import { jest } from '@jest/globals'

import AgentPane from '@/components/Agent/AgentPane'
import type { ViewName } from '@/components/Sidebar/Navigation'
import { useAgentConversation } from '@/hooks/useAgentConversation'
import { useAgentPageReference } from '@/hooks/useAgentPageReference'
import { AgentPaneProvider } from '@/hooks/useAgentPane'
import { OperationExecutedProvider } from '@/hooks/useOperationExecuted'
import { useAgentStatus } from '@/hooks/useAgentStatus'
import { UserPreferencesProvider } from '@/hooks/useUserPreferences'

/** The local account's preferences, the Agent pane's state, and approved-call notices, under Fluent, as App provides them. */
export function AgentPaneProviders({ children }: { readonly children: ReactNode }) {
  return (
    <UserPreferencesProvider accountKey="local">
      <AgentPaneProvider>
        <OperationExecutedProvider>
          <FluentProvider theme={webLightTheme}>{children}</FluentProvider>
        </OperationExecutedProvider>
      </AgentPaneProvider>
    </UserPreferencesProvider>
  )
}

interface PaneWithStatusProps {
  readonly registry: ComponentProps<typeof AgentPane>['registry']
  readonly onOpenTargetSetup?: () => void
  readonly pathname?: string
  /** The view App shows at `pathname`. */
  readonly view?: ViewName | null
}

/** The Agent pane for operator alice, with its status, conversation, and page reference read as App reads them. */
export function PaneWithStatus({
  registry, onOpenTargetSetup = jest.fn(), pathname = '/', view = 'home',
}: PaneWithStatusProps) {
  const agent = useAgentStatus(registry.targets)
  const conversation = useAgentConversation('alice')
  const page = useAgentPageReference(pathname, view)
  return (
    <AgentPane registry={registry} onOpenTargetSetup={onOpenTargetSetup} agent={agent} conversation={conversation}
      page={page} operator="alice" />
  )
}
