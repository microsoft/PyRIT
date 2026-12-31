import { Toaster } from '@fluentui/react-components'

import { useAgentPane } from '@/hooks/useAgentPane'
import { APP_TOASTER_ID } from '@/hooks/useAppToast'

const AGENT_PANE_TOAST_GAP_PX = 16

/** The app's one toaster; pages show toasts in it with `useAppToast`. Toasts sit beside the docked Agent pane. */
export default function AppToaster() {
  const { open, overlay, drawnWidth } = useAgentPane()
  const besidePane = open && !overlay ? { offset: { horizontal: drawnWidth + AGENT_PANE_TOAST_GAP_PX } } : {}
  return <Toaster toasterId={APP_TOASTER_ID} position="bottom-end" pauseOnHover pauseOnWindowBlur {...besidePane} />
}
