import { Combobox, Option } from '@fluentui/react-components'

interface MultiFilterProps {
  readonly label: string
  readonly placeholder: string
  readonly selected: string[]
  readonly options: readonly string[]
  readonly onSelect: (values: string[]) => void
  readonly testId: string
  readonly className: string
  /** Each option's text; options show their values without it. */
  readonly formatOption?: (value: string) => string
}

/** A multi-select filter that shows its first choice, and how many more, while closed. */
export default function MultiFilter({
  label,
  placeholder,
  selected,
  options,
  onSelect,
  testId,
  className,
  formatOption,
}: MultiFilterProps) {
  return (
    <Combobox
      aria-label={label}
      className={className}
      placeholder={placeholder}
      multiselect
      selectedOptions={selected}
      value={selected.length === 0 ? '' : selected.length === 1 ? (selected[0] ?? '') : `${selected[0] ?? ''} (+${selected.length - 1})`}
      onOptionSelect={(_event, data) => onSelect(data.selectedOptions)}
      data-testid={testId}
    >
      {options.map((option) => <Option key={option} value={option}>{formatOption ? formatOption(option) : option}</Option>)}
    </Combobox>
  )
}
