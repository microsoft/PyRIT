import {
  Button,
  Dialog,
  DialogActions,
  DialogBody,
  DialogContent,
  DialogSurface,
  DialogTitle,
} from '@fluentui/react-components'

import { useReturnFocus } from '@/hooks/useReturnFocus'

import { useConfirmDialogStyles } from './ConfirmDialog.styles'

interface ConfirmDialogProps {
  open: boolean
  title: string
  confirmLabel?: string
  cancelLabel?: string
  /** Disables Confirm while the action no longer applies, such as after a reload. */
  confirmDisabled?: boolean
  /** Shows Confirm in red, for an action that can't be undone. */
  destructive?: boolean
  /** Moves focus somewhere sensible when the control that opened the dialog left the page. */
  onOpenerGone?: () => void
  onConfirm: () => void
  onCancel: () => void
  children: React.ReactNode
}

export default function ConfirmDialog({
  open,
  title,
  confirmLabel = 'Confirm',
  cancelLabel = 'Cancel',
  confirmDisabled = false,
  destructive = false,
  onOpenerGone,
  onConfirm,
  onCancel,
  children,
}: ConfirmDialogProps) {
  const styles = useConfirmDialogStyles()
  useReturnFocus(open, onOpenerGone)

  return (
    <Dialog open={open} onOpenChange={(_e, data) => { if (!data.open) onCancel() }}>
      <DialogSurface>
        <DialogBody>
          <DialogTitle>{title}</DialogTitle>
          <DialogContent>{children}</DialogContent>
          <DialogActions>
            <Button appearance="secondary" onClick={onCancel}>{cancelLabel}</Button>
            <Button
              appearance="primary"
              className={destructive ? styles.destructive : undefined}
              disabled={confirmDisabled}
              onClick={onConfirm}
            >
              {confirmLabel}
            </Button>
          </DialogActions>
        </DialogBody>
      </DialogSurface>
    </Dialog>
  )
}
