import { useMemo } from 'react'

import { Button, Menu, MenuItem, MenuList, MenuPopover, MenuTrigger } from '@fluentui/react-components'
import { ChatAddRegular, ChatRegular } from '@fluentui/react-icons'

import type { ImportDestinationType, SeedRecord } from '@/types'
import { buildSeedImport } from '@/utils/seedImport'

import { useSeedTableStyles } from './SeedTable.styles'

interface SeedUseItemsProps {
  /** Why the row can't be used yet, shown under the first item; null when it can. */
  readonly reason: string | null
  readonly hasActiveAttack: boolean
  readonly hasActiveConversation: boolean
  readonly onUse: (destination: ImportDestinationType) => void
}

/** The menu items that stage a row in Chat: a new attack, and the open conversation or attack when there is one. */
export function SeedUseItems({ reason, hasActiveAttack, hasActiveConversation, onUse }: SeedUseItemsProps) {
  const styles = useSeedTableStyles()
  const disabled = reason != null
  return (
    <>
      <MenuItem
        data-testid="import-new-attack-item"
        icon={<ChatAddRegular />}
        disabled={disabled}
        onClick={() => { onUse('new_attack') }}
      >
        <span className={styles.menuItemText}>
          Use in a new attack
          {reason ? <span className={styles.menuReason}>{reason}</span> : null}
        </span>
      </MenuItem>
      {hasActiveConversation ? (
        <MenuItem
          data-testid="import-current-conversation-item"
          icon={<ChatRegular />}
          disabled={disabled}
          onClick={() => { onUse('current_conversation') }}
        >
          Use in the current conversation
        </MenuItem>
      ) : null}
      {hasActiveAttack ? (
        <MenuItem
          data-testid="import-new-conversation-item"
          icon={<ChatAddRegular />}
          disabled={disabled}
          onClick={() => { onUse('new_conversation') }}
        >
          Use in a new conversation
        </MenuItem>
      ) : null}
    </>
  )
}

interface SeedUseMenuProps {
  readonly members: readonly SeedRecord[]
  readonly hasActiveAttack: boolean
  readonly hasActiveConversation: boolean
  readonly onUse: (members: readonly SeedRecord[], destination: ImportDestinationType) => void
}

/** A Use button for a row whose details are open but whose row menu isn't on the page. */
export default function SeedUseMenu({ members, hasActiveAttack, hasActiveConversation, onUse }: SeedUseMenuProps) {
  const styles = useSeedTableStyles()
  const outcome = useMemo(() => buildSeedImport(members), [members])
  return (
    <Menu positioning="below-end">
      <MenuTrigger disableButtonEnhancement>
        <Button className={styles.touchTarget} appearance="primary" icon={<ChatRegular />}>Use</Button>
      </MenuTrigger>
      <MenuPopover>
        <MenuList>
          <SeedUseItems
            reason={outcome.type === 'unsupported' ? outcome.reason : null}
            hasActiveAttack={hasActiveAttack}
            hasActiveConversation={hasActiveConversation}
            onUse={(destination) => { onUse(members, destination) }}
          />
        </MenuList>
      </MenuPopover>
    </Menu>
  )
}
