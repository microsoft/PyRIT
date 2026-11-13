import { Button, Tooltip } from '@fluentui/react-components'
import { PanelRightContractRegular, SparkleRegular } from '@fluentui/react-icons'

import { useAgentPane } from '@/hooks/useAgentPane'

import AgentComposer from './AgentComposer'
import { useAgentPaneStyles } from './AgentPane.styles'

/** The Agent pane's contents: its header, the conversation area, and the message box. */
export default function AgentPane() {
  const styles = useAgentPaneStyles()
  const { setOpen } = useAgentPane()

  return (
    <div className={styles.root}>
      <div className={styles.header}>
        <SparkleRegular className={styles.mark} aria-hidden="true" />
        <h2 className={styles.title}>Agent</h2>
        <Tooltip content="Collapse" relationship="description">
          <Button
            appearance="subtle"
            icon={<PanelRightContractRegular />}
            aria-label="Collapse agent pane"
            className={styles.collapse}
            onClick={() => { setOpen(false) }}
          />
        </Tooltip>
      </div>
      <div className={styles.conversation} />
      <AgentComposer />
    </div>
  )
}
