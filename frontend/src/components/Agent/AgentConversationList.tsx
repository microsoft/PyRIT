import { useEffect, useState } from 'react'
import type { ReactNode } from 'react'

import { Button, MessageBar, MessageBarBody, mergeClasses, Spinner, Text } from '@fluentui/react-components'
import { AddRegular, ArrowSyncRegular } from '@fluentui/react-icons'

import SearchableMultiCombobox from '@/components/SearchableMultiCombobox'
import { agentApi, labelsApi } from '@/services/api'
import { toApiError } from '@/services/errors'
import type { AgentConversationListItem, AgentConversationListResponse, AgentLastState } from '@/types'

import { useAgentConversationListStyles } from './AgentConversationList.styles'

const PAGE_SIZE = 50
const LAST_STATE_LABELS: Readonly<Record<AgentLastState, string>> = {
  responding: 'Responding…',
  stopped: 'Stopped',
  failed: 'Failed',
  interrupted: 'Interrupted',
}

interface ConversationPages {
  /** The filter the pages were listed with. */
  readonly operators: string[]
  readonly items: AgentConversationListItem[]
  readonly nextCursor: string | null
  readonly loadingMore: boolean
  /** Why the first page, or the last request for more, failed. */
  readonly error: string | null
}

function nextCursorOf(page: AgentConversationListResponse): string | null {
  return page.pagination.has_more ? page.pagination.next_cursor ?? null : null
}

function formatDate(value: string): string {
  return new Date(value).toLocaleString(undefined, { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })
}

interface AgentConversationListProps {
  /** Lists the conversations of any of these operators, or everyone's when empty. */
  readonly operators: string[]
  readonly onOperatorsChange: (operators: string[]) => void
  /** The labels bar's operator, always offered by the filter. */
  readonly currentOperator: string | null
  readonly openConversationId: string | null
  readonly onOpen: (conversationId: string) => void
  readonly onNew: () => void
}

/** The Agent pane's History: saved conversations, most recently updated first, with more loaded on demand. */
export default function AgentConversationList({
  operators, onOperatorsChange, currentOperator, openConversationId, onOpen, onNew,
}: AgentConversationListProps) {
  const styles = useAgentConversationListStyles()
  const [pages, setPages] = useState<ConversationPages | null>(null)
  const [retries, setRetries] = useState(0)
  const [labelOperators, setLabelOperators] = useState<string[]>([])
  const [optionsError, setOptionsError] = useState<string | null>(null)
  // Pages listed with another filter are never shown, so a changed filter shows loading until its first page.
  const shown = pages?.operators === operators ? pages : null
  const operatorOptions = [...new Set([...(currentOperator ? [currentOperator] : []), ...labelOperators, ...operators])].sort()

  useEffect(() => {
    let ignore = false
    labelsApi.getLabels('agent_conversations').then((response) => {
      if (!ignore) setLabelOperators(response.labels.operator ?? [])
    }).catch((cause: unknown) => {
      if (!ignore) setOptionsError(toApiError(cause).detail)
    })
    return () => { ignore = true }
  }, [])

  useEffect(() => {
    let ignore = false
    agentApi.listConversations({ operators, limit: PAGE_SIZE }).then((page: AgentConversationListResponse) => {
      if (!ignore) setPages({ operators, items: page.items, nextCursor: nextCursorOf(page), loadingMore: false, error: null })
    }).catch((cause: unknown) => {
      if (!ignore) setPages({ operators, items: [], nextCursor: null, loadingMore: false, error: toApiError(cause).detail })
    })
    return () => { ignore = true }
  }, [operators, retries])

  const retry = (): void => {
    setPages(null)
    setRetries((count: number) => count + 1)
  }

  const loadMore = (): void => {
    if (shown === null || shown.nextCursor === null || shown.loadingMore) return
    const cursor = shown.nextCursor
    setPages({ ...shown, loadingMore: true, error: null })
    agentApi.listConversations({ operators, limit: PAGE_SIZE, cursor }).then((page: AgentConversationListResponse) => {
      setPages((current: ConversationPages | null) => current?.operators !== operators ? current : {
        operators, items: [...current.items, ...page.items], nextCursor: nextCursorOf(page), loadingMore: false, error: null,
      })
    }).catch((cause: unknown) => {
      setPages((current: ConversationPages | null) => current?.operators !== operators ? current : {
        ...current, loadingMore: false, error: toApiError(cause).detail,
      })
    })
  }

  const renderItem = (item: AgentConversationListItem): ReactNode => {
    const open = item.id === openConversationId
    // With one operator listed, every row is theirs.
    const showOperator = operators.length !== 1 && item.operator !== null
    return (
      <li key={item.id}>
        <button type="button" className={mergeClasses(styles.item, open && styles.itemOpen)}
          aria-current={open ? 'true' : undefined} onClick={() => { onOpen(item.id) }}>
          <Text className={styles.title}>{item.title}</Text>
          <Text size={200} className={styles.details}>
            <span>{formatDate(item.updated_at)}{showOperator && ` · ${item.operator}`}</span>
            {item.last_state && <span>{LAST_STATE_LABELS[item.last_state]}</span>}
          </Text>
        </button>
      </li>
    )
  }

  return (
    <div className={styles.root}>
      <div className={styles.controls}>
        <Button icon={<AddRegular />} className={styles.newConversation} onClick={onNew}>New conversation</Button>
        <SearchableMultiCombobox ariaLabel="Operator"
          placeholder={operators.length > 0 ? 'Search operators' : 'All operators'} selectedOptions={operators}
          options={operatorOptions.map((value: string) => ({ value, label: value }))} onSelect={onOperatorsChange}
          testId="agent-operator-filter" className={styles.filter} />
        {optionsError && <MessageBar intent="warning"><MessageBarBody>{optionsError}</MessageBarBody></MessageBar>}
      </div>
      <div className={styles.body}>
        {shown === null ? (
          <Spinner size="small" label="Loading conversations..." />
        ) : shown.error !== null && shown.items.length === 0 ? (
          <>
            <MessageBar intent="error"><MessageBarBody>{shown.error}</MessageBarBody></MessageBar>
            <Button className={styles.action} icon={<ArrowSyncRegular />} onClick={retry}>Retry</Button>
          </>
        ) : shown.items.length === 0 ? (
          <div className={styles.emptyState}>
            <Text size={400}>No conversations found</Text>
            {operators.length > 0 && <Text>Try adjusting your filters.</Text>}
          </div>
        ) : (
          <>
            <ul className={styles.items} aria-label="Past conversations">{shown.items.map(renderItem)}</ul>
            {shown.error && <MessageBar intent="error"><MessageBarBody>{shown.error}</MessageBarBody></MessageBar>}
            {shown.nextCursor !== null && (
              <Button className={styles.action} disabledFocusable={shown.loadingMore}
                {...(shown.loadingMore ? { icon: <Spinner size="tiny" /> } : {})} onClick={loadMore}>
                {shown.loadingMore ? 'Loading more conversations...' : 'Load more conversations'}
              </Button>
            )}
          </>
        )}
      </div>
    </div>
  )
}
