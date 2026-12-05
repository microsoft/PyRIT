import type { ScannerColumnLabels } from '@/components/Scenarios/ScenarioCatalogTable'
import { techniqueSetMembers } from '@/components/Scenarios/scenarioTechniqueSets'
import type {
  PresetIssue,
  RegisteredScenario,
  ScenarioPresetResponse,
  ScenarioSuiteEntryStatus,
  ScenarioSuiteLaunchEntrySnapshot,
  ScenarioSuiteResponse,
} from '@/types'

/** Each scenario in a preset runs with its own pinned settings, so the columns drop "Default". */
export const MEMBER_COLUMNS: ScannerColumnLabels = {
  scenario: 'Scenario / purpose',
  datasets: 'Datasets',
  techniques: 'Techniques',
  runSize: 'Run size',
}

/**
 * One scenario inside a preset, as the GUI shows it. The backend stores a preset as a
 * scenario suite and each of its scenarios as a scenario preset; see `ScenarioSuite`.
 */
export interface SuiteMember {
  readonly entryId: string
  /** The stored scenario preset's name, shown only as secondary text. */
  readonly presetName: string
  readonly status: ScenarioSuiteEntryStatus
  /** Undefined when this deployment has no stored or registered preset by that name. */
  readonly preset: ScenarioPresetResponse | undefined
  /** Undefined when this deployment does not register the preset's scenario. */
  readonly scenario: RegisteredScenario | undefined
}

function uniqueNames(names: string[]): string[] {
  return [...new Set(names)]
}

export function suiteMembers(
  item: ScenarioSuiteResponse,
  presets: ReadonlyMap<string, ScenarioPresetResponse>,
  scenarios: ReadonlyMap<string, RegisteredScenario>,
): SuiteMember[] {
  return item.entry_statuses.map((status) => {
    const preset = presets.get(status.preset_name)
    return {
      entryId: status.entry_id,
      presetName: status.preset_name,
      status,
      preset,
      scenario: preset ? scenarios.get(preset.preset.scenario_name) : undefined,
    }
  })
}

/** What a member shows as its name: the scenario it runs, or its stored name when that is unknown. */
export function memberScenarioName(member: SuiteMember): string {
  return member.preset?.preset.scenario_name ?? member.presetName
}

/** A stored scenario with the scenario it runs, inside a preset or not. */
type SavedScenario = Pick<SuiteMember, 'preset' | 'scenario'>

export function memberDescription(member: SavedScenario): string | null {
  return member.preset?.preset.description || member.scenario?.description || null
}

/**
 * The concrete techniques a member runs, expanding any technique set it pins.
 *
 * A selection is a technique or set name with optional modifiers, such as
 * 'all:converter.base64' (see `pyrit/scenario/core/technique_tokens.py`). The run executes
 * each concrete technique once with every modifier that reaches it, applying a modifier as
 * often as selections repeat it, so each technique is listed once with those modifiers.
 */
export function memberTechniqueNames(member: SavedScenario): string[] {
  const { preset, scenario } = member
  const selections = preset?.preset.techniques
  if (!selections || selections.length === 0) {
    return uniqueNames(scenario?.default_techniques ?? [])
  }
  const modifiersByTechnique = new Map<string, string[]>()
  for (const selection of selections) {
    const [base = selection, ...rest] = selection.split(':')
    const modifiers = rest.filter((modifier) => modifier.length > 0)
    const members = scenario ? techniqueSetMembers(scenario, base) : []
    for (const name of members.length > 0 ? members : [base]) {
      modifiersByTechnique.set(name, [...(modifiersByTechnique.get(name) ?? []), ...modifiers])
    }
  }
  return [...modifiersByTechnique].map(([name, modifiers]) => [name, ...modifiers].join(':'))
}

export function memberDatasetNames(member: SuiteMember): string[] {
  const sources = member.preset?.preset.datasets?.sources ?? []
  return sources.length > 0
    ? sources.map((source) => source.name)
    : member.scenario?.default_datasets ?? []
}

function suiteIssues(item: ScenarioSuiteResponse): PresetIssue[] {
  return item.entry_statuses.flatMap((status) => status.issues)
}

/** A preset with no scenarios or with issues cannot launch, so only the Registry lists it. */
export function suiteNeedsAttention(item: ScenarioSuiteResponse): boolean {
  return item.suite.entries.length === 0 || suiteIssues(item).length > 0
}

/**
 * The launch entry for a member as the operator saw it. The scenario's origin and version
 * come from the preset the card shows, so if it changed after the preset was read the
 * server's version check rejects the launch instead of running content nobody saw.
 */
export function memberLaunchEntry(member: SuiteMember): ScenarioSuiteLaunchEntrySnapshot {
  return {
    entry_id: member.entryId,
    preset_name: member.presetName,
    origin: member.preset?.origin ?? member.status.origin,
    preset_version: member.preset ? member.preset.version : member.status.preset_version,
  }
}

/** Other presets that run the same stored scenario, so an edit there changes them too. */
export function otherSuitesUsing(
  presetName: string,
  suiteName: string,
  suites: ScenarioSuiteResponse[],
): string[] {
  return suites
    .filter((item) => item.suite.name !== suiteName)
    .filter((item) => item.suite.entries.some((entry) => entry.preset_name === presetName))
    .map((item) => item.suite.name)
}

export function formatScenarioCount(count: number): string {
  return `${count} scenario${count === 1 ? '' : 's'}`
}
