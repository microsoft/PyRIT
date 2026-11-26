// Module loaders for the lazily loaded screens. App.tsx passes these to React.lazy, and the idle
// prefetch calls the same functions, so a screen fetched in the background is the module the
// router renders later. Keep test-utils/preloadLazyScreens.ts in step with this list.
export const screenLoaders = {
  chatWindow: () => import('./components/Chat/ChatWindow'),
  targetConfig: () => import('./components/Config/TargetConfig'),
  converterRegistry: () => import('./components/Registry/ConverterRegistry'),
  techniqueRegistry: () => import('./components/Registry/TechniqueRegistry'),
  registryLayout: () => import('./components/Registry/RegistryLayout'),
  scorerRegistry: () => import('./components/Registry/ScorerRegistry'),
  scenarioPresetRegistry: () => import('./components/Registry/ScenarioPresetRegistry'),
  configuration: () => import('./components/Configuration/Configuration'),
  attackHistory: () => import('./components/History/AttackHistory'),
  analyticsPage: () => import('./components/Analytics/AnalyticsPage'),
  operationDetailPage: () => import('./components/Operations/OperationDetailPage'),
  operationsPage: () => import('./components/Operations/OperationsPage'),
  scenarioHistory: () => import('./components/History/ScenarioHistory'),
  scenarioCatalog: () => import('./components/Scenarios/ScenarioCatalog'),
  scenarioDetail: () => import('./components/Scenarios/ScenarioDetail'),
  scenarioRunPage: () => import('./components/Scenarios/ScenarioRunPage'),
  scanConversationRedirect: () => import('./components/Scenarios/ScanConversationRedirect'),
  scenarioQueuePage: () => import('./components/Scenarios/ScenarioQueuePage'),
  scenarioPresetEditor: () => import('./components/ScenarioPresets/ScenarioPresetEditor'),
  scenarioSuiteEditor: () => import('./components/ScenarioSuites/ScenarioSuiteEditor'),
  scenarioSuiteExecutionPage: () => import('./components/ScenarioSuites/ScenarioSuiteExecutionPage'),
  datasetCatalog: () => import('./components/Datasets/DatasetCatalog'),
  datasetSelection: () => import('./components/Datasets/DatasetSelection'),
  promptGenerationsPage: () => import('./components/PromptGeneration/PromptGenerationsPage'),
  newPromptGenerationPage: () => import('./components/PromptGeneration/NewPromptGenerationPage'),
  promptGenerationPage: () => import('./components/PromptGeneration/PromptGenerationPage'),
  feedbackDialog: () => import('./components/Feedback/FeedbackDialog'),
} as const

export type ScreenLoaderName = keyof typeof screenLoaders

/**
 * Screens warmed up in the background after startup, most likely next visit first.
 *
 * Chat is first because it is the most common first navigation from Home. The list stays short so
 * background work is bounded; every other screen still loads on its first visit.
 */
export const PREFETCH_ORDER: readonly ScreenLoaderName[] = [
  'chatWindow',
  'attackHistory',
  'scenarioCatalog',
  'datasetCatalog',
  'registryLayout',
  'targetConfig',
]
