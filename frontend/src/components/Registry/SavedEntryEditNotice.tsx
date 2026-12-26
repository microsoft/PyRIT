import { Button, MessageBar, MessageBarActions, MessageBarBody, Spinner, Text } from '@fluentui/react-components'

import type { SavedEntryEdit } from '@/hooks/useSavedEntryEdit'

interface SavedEntryEditNoticeProps {
  edit: Pick<SavedEntryEdit<unknown>, 'reading' | 'unavailable' | 'retry'>
  /** What the entry is, such as "converter". */
  singular: string
  /** What the form calls a setting. Defaults to the setting's own name. */
  settingLabel?: (name: string) => string
  /** What the change reaches. Defaults to what it does for an entry that chats, runs, and other entries use. */
  reach?: string
}

/** Says whether a saved entry can be changed, what changing it reaches, and after Look again, what to check. */
export default function SavedEntryEditNotice({
  edit, singular, settingLabel = (name) => name,
  reach = `From now on, chats and runs that use this ${singular} get the new settings. Work already running, and other `
    + 'entries that use it, keep the old ones until PyRIT is reinitialized or the backend restarts.',
}: SavedEntryEditNoticeProps) {
  if (edit.unavailable !== null) {
    return (
      <MessageBar intent="error">
        <MessageBarBody role="alert">This {singular} can't be changed now. {edit.unavailable}</MessageBarBody>
        <MessageBarActions><Button type="button" onClick={edit.retry}>Retry</Button></MessageBarActions>
      </MessageBar>
    )
  }
  if (edit.reading === null) return <Spinner label={`Loading saved ${singular}...`} />
  const { alsoChanged } = edit.reading
  return (
    <>
      <Text>{reach}</Text>
      {alsoChanged && (
        <MessageBar intent="warning">
          <MessageBarBody role="status">
            These are the latest settings, with your changes on top.
            {alsoChanged.length > 0 && ` Also changed since you opened it: ${alsoChanged.map(settingLabel).join(', ')}.`} Check them, then
            save.
          </MessageBarBody>
        </MessageBar>
      )}
    </>
  )
}
