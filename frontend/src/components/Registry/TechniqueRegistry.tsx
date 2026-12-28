import { useCallback, useEffect, useRef, useState } from 'react'

import {
  Badge, Button, Field, Input, MessageBar, MessageBarBody, Select, Spinner,
  Table, TableBody, TableCell, TableHeader, TableHeaderCell, TableRow, Text, useRestoreFocusTarget,
} from '@fluentui/react-components'
import { AddRegular } from '@fluentui/react-icons'

import ContextualHelpLabel from '@/components/ContextualHelpLabel'
import { HELP_DEFINITIONS } from '@/components/helpDefinitions'
import TechniqueEditor from '@/components/Techniques/TechniqueEditor'
import { useRuntime } from '@/hooks/useRuntime'
import { useAutoRefresh } from '@/hooks/useAutoRefresh'
import { useFocusFallback } from '@/hooks/useFocusFallback'
import { techniquesApi } from '@/services/api'
import { toApiError } from '@/services/errors'
import type { TechniqueInstance } from '@/types'
import { fetchAllPages } from '@/utils/fetchAllPages'
import { originHeading } from '@/utils/registryOrigin'

import CreateTechniqueDialog from './CreateTechniqueDialog'
import DeleteEntryButton from './DeleteEntryButton'
import { useRegistryActionStyles } from './DeleteEntryButton.styles'
import EditEntryButton from './EditEntryButton'
import RegistryIdentityRow from './RegistryIdentityRow'
import { useTechniqueRegistryStyles } from './TechniqueRegistry.styles'
import { fluentRef } from '@/utils/fluentRef'

interface TechniqueRegistryPageProps {
  ready: boolean
  runtimeKey: string
}

function TechniqueRegistryPage({ ready, runtimeKey }: TechniqueRegistryPageProps) {
  const styles = useTechniqueRegistryStyles()
  const actionStyles = useRegistryActionStyles()
  const restoreFocusTarget = useRestoreFocusTarget()
  const [items, setItems] = useState<TechniqueInstance[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [search, setSearch] = useState('')
  const [typeFilter, setTypeFilter] = useState('')
  const [tagFilter, setTagFilter] = useState('')
  const [createOpen, setCreateOpen] = useState(false)
  const [edited, setEdited] = useState<{ name: string; button: HTMLButtonElement } | null>(null)
  const [expanded, setExpanded] = useState<Set<string>>(new Set())
  // Which button gets the keyboard next: New technique unless one is given that's still on the page.
  const [focusRestore, setFocusRestore] = useState<{ button: HTMLButtonElement | null } | null>(null)
  const mounted = useRef(true)
  const listEpoch = useRef(0)
  const newButton = useRef<HTMLButtonElement>(null)
  const watchFocus = useFocusFallback(items, newButton)
  const pageRoot = useRef<HTMLDivElement>(null)
  const previousRuntime = useRef(runtimeKey)

  const load = useCallback(async (): Promise<void> => {
    const epoch = ++listEpoch.current
    try {
      const entries = await fetchAllPages(
        (cursor: string | undefined) => techniquesApi.listTechniques(200, cursor),
        undefined,
        (item: TechniqueInstance) => item.name,
      )
      if (mounted.current && epoch === listEpoch.current) {
        setItems(entries)
        setError(null)
      }
    } catch (err) {
      if (mounted.current && epoch === listEpoch.current) setError(toApiError(err).detail)
    } finally {
      if (mounted.current && epoch === listEpoch.current) setLoading(false)
    }
  }, [])

  useEffect(() => {
    mounted.current = true
    listEpoch.current++
    if (previousRuntime.current !== runtimeKey) {
      previousRuntime.current = runtimeKey
      setLoading(true)
      setItems([])
      setSearch('')
      setTypeFilter('')
      setTagFilter('')
      setCreateOpen(false)
      setEdited(null)
      setExpanded(new Set())
      setFocusRestore({ button: null })
    }
    void Promise.resolve().then(() => { if (mounted.current) void load() })
    return () => {
      mounted.current = false
    }
  }, [load, runtimeKey])
  useAutoRefresh(load, ready && !loading)

  useEffect(() => {
    if (!focusRestore) return
    if (focusRestore.button?.isConnected) focusRestore.button.focus()
    else if (newButton.current?.disabled) pageRoot.current?.focus()
    else newButton.current?.focus()
  }, [focusRestore])

  const closeCreate = (): void => {
    setCreateOpen(false)
    setFocusRestore({ button: null })
  }

  const closeEdit = (): void => {
    setEdited(null)
    setFocusRestore({ button: edited?.button ?? null })
  }

  const toggleDetails = (name: string): void => {
    setExpanded((current: Set<string>) => {
      const next = new Set(current)
      if (next.has(name)) next.delete(name)
      else next.add(name)
      return next
    })
  }

  const visible = items.filter((item) => (
    `${item.name} ${item.description ?? ''} ${item.attack_type} ${item.tags.join(' ')}`.toLowerCase().includes(search.toLowerCase())
    && (!typeFilter || item.attack_type === typeFilter)
    && (!tagFilter || item.tags.includes(tagFilter))
  ))
  const types = [...new Set([...items.map((item) => item.attack_type), ...(typeFilter ? [typeFilter] : [])])].sort()
  const tags = [...new Set([...items.flatMap((item) => item.tags), ...(tagFilter ? [tagFilter] : [])])].sort()

  return (
    <div className={styles.root} ref={pageRoot} tabIndex={-1}>
      <div className={styles.header}>
        <div className={styles.headerText}>
          <Text as="h1" aria-label="Technique Registry" size={600} weight="semibold">
            <ContextualHelpLabel term="Technique Registry" labelProps={{ weight: 'semibold' }}>
              {HELP_DEFINITIONS.technique}
            </ContextualHelpLabel>
          </Text>
          <Text size={300} className={styles.subtitle}>Named configurations of existing attack techniques</Text>
        </div>
        <div className={styles.headerActions}>
          <Button {...restoreFocusTarget} className={styles.headerAction} ref={fluentRef(newButton)} appearance="primary" icon={<AddRegular />} disabled={!ready}
            onClick={() => setCreateOpen(true)}>New technique</Button>
        </div>
      </div>
      <div className={styles.filters}>
        <Field label="Search techniques"><Input value={search} onChange={(_, data) => setSearch(data.value)} /></Field>
        <Field label="Filter by attack type"><Select value={typeFilter} onChange={(_, data) => setTypeFilter(data.value)}>
          <option value="">All attack types</option>
          {types.map((type) => <option key={type} value={type}>{type}</option>)}
        </Select></Field>
        <Field label="Filter by tag"><Select value={tagFilter} onChange={(_, data) => setTagFilter(data.value)}>
          <option value="">All tags</option>
          {tags.map((tag) => <option key={tag} value={tag}>{tag}</option>)}
        </Select></Field>
      </div>
      {loading && <Spinner label="Loading techniques..." />}
      {!loading && error && <MessageBar intent="error"><MessageBarBody>{error}</MessageBarBody></MessageBar>}
      {!loading && !error && items.length === 0 && <Text>No techniques registered. Add a technique or run a technique initializer.</Text>}
      {!loading && !error && items.length > 0 && visible.length === 0 && <Text>No techniques match these filters.</Text>}
      {!loading && visible.length > 0 && <Text size={200} className={styles.caption}>Expand a name to view its identity</Text>}
      {!loading && visible.length > 0 && (
        <div className={styles.table}>
          <Table className={styles.tableContent} aria-label="Registered techniques">
            <TableHeader className={styles.tableHeader}><TableRow>
              <TableHeaderCell aria-label="Name"><ContextualHelpLabel term="Name">The registry name used to select this technique for a run. Expand it to see where the technique comes from: saved_technique comes back after the backend restarts or is reinitialized, from_configuration comes back because the server registers it again, and temporary_technique is gone.</ContextualHelpLabel></TableHeaderCell>
              <TableHeaderCell aria-label="Description"><ContextualHelpLabel term="Description">A short summary of the technique's purpose or setup.</ContextualHelpLabel></TableHeaderCell>
              <TableHeaderCell aria-label="Attack type"><ContextualHelpLabel term="Attack type">The algorithm that manages the attack conversation.</ContextualHelpLabel></TableHeaderCell>
              <TableHeaderCell aria-label="Tags"><ContextualHelpLabel term="Tags">Labels used to find and group techniques. Tags do not change the attack algorithm.</ContextualHelpLabel></TableHeaderCell>
              <TableHeaderCell className={actionStyles.actionColumn} aria-label="Actions" />
            </TableRow></TableHeader>
            <TableBody>{visible.map((item) => (
              <RegistryIdentityRow key={item.name} name={item.name} identity={item.identifier} columns={5}
                expanded={expanded.has(item.name)} onToggle={() => toggleDetails(item.name)}
                identityHeading={originHeading(item.origin, 'technique')}>
                <TableCell>{item.description ?? 'No description'}</TableCell>
                <TableCell className={styles.nameCell}>{item.attack_type}</TableCell>
                <TableCell><div className={styles.tags}>{item.tags.map((tag) => <Badge key={tag}>{tag}</Badge>)}</div></TableCell>
                <TableCell className={actionStyles.actionCell}>
                  <EditEntryButton singular="technique" name={item.name} origin={item.origin}
                    onEdit={(button) => { setEdited({ name: item.name, button }) }} />
                  <DeleteEntryButton kind="techniques" name={item.name} iconOnly onDeleted={() => {
                    setFocusRestore({ button: null })
                    void load()
                  }} />
                </TableCell>
              </RegistryIdentityRow>
            ))}</TableBody>
          </Table>
        </div>
      )}
      {createOpen && <CreateTechniqueDialog onClose={closeCreate} onCreated={() => { closeCreate(); void load() }} />}
      {edited && <TechniqueEditor onClose={closeEdit}
        job={{ kind: 'saved', name: edited.name, onSaved: () => { closeEdit(); watchFocus(); void load() } }} />}
    </div>
  )
}

export default function TechniqueRegistry() {
  const { generation, ready } = useRuntime()
  return <TechniqueRegistryPage runtimeKey={`${generation}-${ready}`} ready={ready} />
}
