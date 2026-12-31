import type { ReactNode } from 'react'

import { Field, FieldContextProvider, type FieldProps } from '@fluentui/react-components'

import { usePromptGenerationStyles } from './PromptGeneration.styles'

interface GroupFieldProps extends Pick<FieldProps, 'label' | 'hint' | 'orientation'> {
  readonly children: ReactNode
}

/** A field that holds several controls. Fluent would otherwise give each of them the field's own name and id. */
export default function GroupField({ children, ...field }: GroupFieldProps) {
  const styles = usePromptGenerationStyles()
  return (
    <Field {...field}>
      {(group) => (
        <FieldContextProvider value={undefined}>
          <div {...group} role="group" className={styles.fieldColumn}>{children}</div>
        </FieldContextProvider>
      )}
    </Field>
  )
}
