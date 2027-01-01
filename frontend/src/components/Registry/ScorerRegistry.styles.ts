import { makeStyles, tokens } from '@fluentui/react-components'
import { mobileTouchTargetHeight } from '@/styles/touchTargets'

export const useScorerRegistryStyles = makeStyles({
  defaultPicker: {
    width: 'min(100%, 36rem)',
    flexShrink: 0,
  },
  separator: {
    flexGrow: 0,
    flexShrink: 0,
    marginBlock: tokens.spacingVerticalXL,
  },
  section: {
    flexShrink: 0,
    marginBottom: tokens.spacingVerticalXL,
  },
  caption: {
    marginBottom: tokens.spacingVerticalM,
    color: tokens.colorNeutralForeground3,
  },
  heading: {
    display: 'block',
    marginTop: 0,
    marginBottom: tokens.spacingVerticalM,
  },
  comparisonTable: {
    minWidth: '960px',
  },
  nameColumn: {
    width: '20%',
  },
  // Narrower than the others need, so the fixed Actions column fits; long type names wrap at their parentheses.
  typeColumn: {
    width: '16%',
  },
  scorableColumn: {
    width: '11%',
  },
  binaryMetricColumn: {
    width: '9.5%',
  },
  scaleMetricColumn: {
    width: '19%',
  },
  timeColumn: {
    width: '9%',
  },
  sortButton: {
    ...mobileTouchTargetHeight,
    minWidth: 0,
  },
  numeric: {
    display: 'block',
    width: '100%',
    textAlign: 'right',
    fontVariantNumeric: 'tabular-nums',
    whiteSpace: 'nowrap',
  },
  type: {
    overflowWrap: 'anywhere',
  },
  subtitle: {
    color: tokens.colorNeutralForeground3,
  },
})
