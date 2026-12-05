import { makeStyles, tokens } from '@fluentui/react-components'

export const useCreateScorerDialogStyles = makeStyles({
  surface: { maxHeight: '90vh', overflowY: 'auto' },
  form: { display: 'flex', flexDirection: 'column', gap: tokens.spacingVerticalM },
})
