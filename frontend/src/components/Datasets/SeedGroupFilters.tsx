import type { RefObject } from 'react'

import { Button, Checkbox, Input, mergeClasses } from '@fluentui/react-components'
import { DismissRegular, SearchRegular } from '@fluentui/react-icons'

import SearchableMultiCombobox from '@/components/SearchableMultiCombobox'
import type { FilterOption } from '@/types'
import { fluentRef } from '@/utils/fluentRef'

import { useSeedGroupBrowserStyles } from './SeedGroupBrowser.styles'
import {
  clearedSeedFilters,
  SEED_TYPE_DESCRIPTIONS,
  SEED_TYPE_LABELS,
  SEED_TYPES,
  seedFiltersActive,
  type SeedBrowserQuery,
} from './seedGroupQuery'

interface SeedGroupFiltersProps {
  readonly query: SeedBrowserQuery
  readonly searchLabel: string
  /** The seed types, harm categories, and modalities the searched datasets hold. */
  readonly seedTypes: readonly string[]
  readonly harmCategories: readonly string[]
  readonly modalities: readonly string[]
  readonly searchInputRef?: RefObject<HTMLInputElement | null>
  readonly className?: string
  readonly onChange: (query: SeedBrowserQuery) => void
  /** Whether the rows this scan can't run are listed. Left out where no scan marks the rows. */
  readonly includeRejected?: boolean
  readonly onIncludeRejectedChange?: (includeRejected: boolean) => void
}

function toOptions(values: readonly string[]): FilterOption[] {
  return [...new Set(values)]
    .filter((value) => value !== '')
    .sort((left, right) => left.localeCompare(right, 'en', { sensitivity: 'base' }))
    .map((value) => ({ value, label: value }))
}

/** The search box and filters above a table of seed groups. */
export default function SeedGroupFilters({
  query, searchLabel, seedTypes, harmCategories, modalities, searchInputRef, className, onChange,
  includeRejected, onIncludeRejectedChange,
}: SeedGroupFiltersProps) {
  const styles = useSeedGroupBrowserStyles()
  const modalityOptions = toOptions(modalities)
  const seedTypeOptions = SEED_TYPES
    .filter((seedType) => seedTypes.includes(seedType))
    .map((seedType) => ({ value: seedType, label: SEED_TYPE_LABELS[seedType], description: SEED_TYPE_DESCRIPTIONS[seedType] }))
  return (
    <div className={mergeClasses(styles.toolbar, className)} role="search" aria-label="Search and filter rows">
      <Input
        ref={fluentRef(searchInputRef)}
        className={styles.search}
        contentBefore={<SearchRegular />}
        placeholder={searchLabel}
        value={query.search}
        maxLength={1000}
        aria-label={searchLabel}
        onChange={(_event, data) => { onChange({ ...query, search: data.value }) }}
      />
      {seedTypeOptions.length > 1 || query.seedTypes.length > 0 ? (
        <SearchableMultiCombobox
          className={styles.filterControl}
          ariaLabel="Seed types"
          placeholder="All seed types"
          summaryPrefix="Seed types"
          options={seedTypeOptions}
          selectedOptions={[...query.seedTypes]}
          onSelect={(selected) => {
            onChange({ ...query, seedTypes: SEED_TYPES.filter((seedType) => selected.includes(seedType)) })
          }}
          testId="seed-group-seed-type-filter"
        />
      ) : null}
      <SearchableMultiCombobox
        className={styles.filterControl}
        ariaLabel="Harm categories"
        placeholder="All harm categories"
        summaryPrefix="Harm categories"
        options={toOptions(harmCategories)}
        selectedOptions={[...query.harmCategories]}
        onSelect={(selected) => { onChange({ ...query, harmCategories: selected }) }}
        testId="seed-group-harm-filter"
      />
      {modalityOptions.length > 1 || query.modalities.length > 0 ? (
        <SearchableMultiCombobox
          className={styles.filterControl}
          ariaLabel="Modalities"
          placeholder="All modalities"
          summaryPrefix="Modalities"
          options={modalityOptions}
          selectedOptions={[...query.modalities]}
          onSelect={(selected) => { onChange({ ...query, modalities: selected }) }}
          testId="seed-group-modality-filter"
        />
      ) : null}
      {onIncludeRejectedChange && (
        <Checkbox
          className={styles.touchTarget}
          label="Show rows this scan can't run"
          checked={includeRejected === true}
          onChange={(_event, data) => { onIncludeRejectedChange(data.checked === true) }}
        />
      )}
      {seedFiltersActive(query) && (
        <Button
          className={styles.touchTarget}
          appearance="subtle"
          icon={<DismissRegular />}
          onClick={() => { onChange(clearedSeedFilters(query)) }}
        >
          Clear filters
        </Button>
      )}
    </div>
  )
}
