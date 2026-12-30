import { Button, MessageBar, MessageBarActions, MessageBarBody, Spinner, Text } from '@fluentui/react-components'

import type { SavedEntryEdit } from '@/hooks/useSavedEntryEdit'
import { sameJson } from '@/utils/savedRecipe'

interface SavedEntryEditNoticeProps {
  edit: Pick<SavedEntryEdit<unknown>, 'reading' | 'unavailable' | 'retry'>
  /** What the entry is, such as "converter". */
  singular: string
  /** What the form calls a setting. Defaults to the setting's own name. */
  settingLabel?: (name: string) => string
}

/** Says whether a saved entry can be changed, what changing it reaches, and after Look again, what that found. */
export default function SavedEntryEditNotice({
  edit, singular, settingLabel = (name) => name,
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
  const { alsoChanged, saved, draft } = edit.reading
  return (
    <>
      <Text>
        Chats and runs use your changes from now on, except work already running. Entries that use this {singular} change
        after PyRIT is reinitialized or restarts.
      </Text>
      {alsoChanged && (
        <MessageBar intent={alsoChanged.length > 0 ? 'warning' : 'info'}>
          <MessageBarBody role="status">
            {sameJson(saved, draft)
              ? 'The saved settings already have your changes.'
              : 'These are the latest settings, with your changes on top.'}
            {alsoChanged.length > 0
              && ` Someone else also changed ${alsoChanged.map(settingLabel).join(', ')}; saving replaces their ${alsoChanged.length === 1 ? 'value' : 'values'}.`}
          </MessageBarBody>
        </MessageBar>
      )}
    </>
  )
}
