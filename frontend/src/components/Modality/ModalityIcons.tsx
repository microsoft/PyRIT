import { forwardRef } from 'react'
import type { ComponentType, HTMLAttributes } from 'react'

import { mergeClasses, Text, Tooltip } from '@fluentui/react-components'
import {
  ArrowHookUpLeftRegular,
  DocumentRegular,
  ImageRegular,
  LightbulbRegular,
  LinkRegular,
  MathFormulaRegular,
  MicRegular,
  TextTRegular,
  VideoRegular,
  WrenchRegular,
} from '@fluentui/react-icons'

import { MODALITY_LABELS, orderModalities } from '@/components/Config/targetFilters'

import { useModalityIconsStyles } from './ModalityIcons.styles'

/** Composite icon: f(x) with a small return-arrow badge for function call outputs. */
const FunctionCallOutputIcon = forwardRef<HTMLSpanElement, HTMLAttributes<HTMLSpanElement> & { className?: string }>(
  function FunctionCallOutputIcon({ className, ...rest }, ref) {
    const styles = useModalityIconsStyles()
    return (
      <span ref={ref} className={styles.compositeIcon} {...rest}>
        <MathFormulaRegular {...(className ? { className } : {})} />
        <ArrowHookUpLeftRegular className={styles.compositeBadge} />
      </span>
    )
  },
)

/** Modality to icon. The icon accepts arbitrary props so Tooltip can inject event handlers and ARIA attributes. */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
const MODALITY_ICONS: Record<string, ComponentType<any>> = {
  text: TextTRegular,
  image_path: ImageRegular,
  audio_path: MicRegular,
  video_path: VideoRegular,
  reasoning: LightbulbRegular,
  function_call: MathFormulaRegular,
  function_call_output: FunctionCallOutputIcon,
  tool_call: WrenchRegular,
  binary_path: DocumentRegular,
  url: LinkRegular,
}

interface ModalityIconsProps {
  /** Stored data types such as `text` or `image_path`, in any order. */
  readonly modalities: readonly string[]
  /** Show each name beside its icon instead of only on hover. */
  readonly showLabels?: boolean
  /** Replaces a modality's name, for example to list the file types a target accepts. */
  readonly labelFor?: ((modality: string, name: string) => string) | undefined
}

/** The Targets page's modality icons, in its order, named on hover or beside each icon. */
export default function ModalityIcons({ modalities, showLabels = false, labelFor }: ModalityIconsProps) {
  const styles = useModalityIconsStyles()
  return (
    <div className={mergeClasses(styles.row, showLabels && styles.labeledRow)}>
      {orderModalities([...modalities]).map((modality) => {
        const name = MODALITY_LABELS[modality] ?? modality
        const label = labelFor ? labelFor(modality, name) : name
        const Icon = MODALITY_ICONS[modality] ?? DocumentRegular
        if (showLabels) {
          return (
            <span key={modality} className={styles.labeled}>
              <Icon className={styles.icon} aria-hidden />
              <Text>{label}</Text>
            </span>
          )
        }
        return (
          <Tooltip key={modality} content={label} relationship="label">
            <Icon className={styles.icon} />
          </Tooltip>
        )
      })}
    </div>
  )
}
