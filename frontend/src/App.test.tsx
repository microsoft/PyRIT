/**
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

import { Suspense, useEffect, useLayoutEffect, useRef, useState } from "react";
import { fluentProviderClassNames } from "@fluentui/react-components";
import { act, render, screen, fireEvent, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, parsePath, useLocation, useNavigate } from "react-router";
import App from "./App";

import { agentApi, attacksApi, operationsApi, scenariosApi, targetsApi } from "./services/api";
import { deferred } from "./test-utils/deferred";
import { makeTarget } from "./test-utils/targetFixtures";
import { LIVE_ATTACK_POLL_INTERVAL_MS } from "./hooks/useLiveAttackMetadata";
import type { AttackMetadata } from "./types";
import { DEFAULT_USER_PREFERENCES, readUserPreferences, writeUserPreferences } from "./utils/userPreferences";
import { DEFAULT_ANALYTICS_VIEW, analyticsViewToHash } from "./utils/attackAnalytics";
import { PREFETCH_ORDER, screenLoaders } from "./screenLoaders";
import { scheduleIdlePrefetch } from "./utils/idlePrefetch";

const mockGetActiveAccount = jest.fn();
let mockCreatedAttackRender: Promise<void> | null = null;
let mockAnalyticsPending: Promise<void> | null = null;
let mockAnalyticsFailure: Error | null = null;
let mockFeedbackPending: Promise<void> | null = null;
let mockScenarioPresetRegistryPending: Promise<void> | null = null;
let mockRegisteredTargets: import("./types").TargetInstance[] = [];

jest.mock("./hooks/useTargetRegistry", () => ({
  useTargetRegistry: () => {
    const { useState } = jest.requireActual<typeof import("react")>("react");
    const [targets, setTargets] = useState(mockRegisteredTargets);
    return {
      targets,
      loading: false,
      error: null,
      isEmpty: false,
      refresh: jest.fn(),
      synchronizeTargets: setTargets,
      rememberTarget: (target: import("./types").TargetInstance) => {
        setTargets((current) => [
          ...current.filter((item) => item.target_registry_name !== target.target_registry_name),
          target,
        ]);
      },
    };
  },
}));

// Mock react-joyride to prevent the guided tour from interfering with App tests.
// The Joyride component is rendered as a no-op div, avoiding uncontrolled state
// updates from the tour's auto-start logic.
jest.mock("react-joyride", () => ({
  __esModule: true,
  default: () => <div data-testid="joyride-mock" />,
  Joyride: () => <div data-testid="joyride-mock" />,
  ACTIONS: { NEXT: "next", PREV: "prev", CLOSE: "close" },
  LIFECYCLE: { COMPLETE: "complete", READY: "ready" },
  STATUS: { RUNNING: "running", FINISHED: "finished", SKIPPED: "skipped" },
}));

// Mock useTour to prevent the auto-start tour from triggering state updates
// that race with async label initialization.
jest.mock("./hooks/useTour", () => ({
  useTour: () => ({
    startTour: jest.fn(),
    tourProps: {
      steps: [],
      run: false,
      stepIndex: 0,
      onEvent: jest.fn(),
      continuous: true,
      showSkipButton: true,
      tooltipComponent: () => null,
      floatingOptions: { hideArrow: true },
      options: { blockTargetInteraction: false, closeButtonAction: "skip", overlayClickAction: false },
      locale: { back: "Back", close: "Close", last: "Let's go!", next: "Next", skip: "Skip tour" },
    },
  }),
}));

// Background prefetch is covered by utils/idlePrefetch.test.ts; here App only has to schedule it.
const mockCancelPrefetch = jest.fn();
jest.mock("./utils/idlePrefetch", () => ({
  scheduleIdlePrefetch: jest.fn(() => mockCancelPrefetch),
}));

// Mock MSAL — App uses useMsal() to wire the instance into the API client
jest.mock("@azure/msal-react", () => ({
  useMsal: () => ({ instance: { getActiveAccount: mockGetActiveAccount, getAllAccounts: () => [] } }),
}));

jest.mock("./services/api", () => ({
  runtimeApi: {
    getReadiness: jest.fn().mockResolvedValue({ ready: true, state: 'ready', generation: '' }),
  },
  attacksApi: {
    getAttack: jest.fn(),
    getAttackMetadata: jest.fn(),
    listAttacks: jest.fn(),
    createAttack: jest.fn(),
    deleteAttack: jest.fn(),
  },
  targetsApi: {
    listTargets: jest.fn(),
    getTarget: jest.fn(),
    detectCapabilities: jest.fn(),
  },
  convertersApi: {
    listConverters: jest.fn().mockResolvedValue({ items: [] }),
    listConverterTypes: jest.fn().mockResolvedValue({ items: [] }),
    createConverter: jest.fn(),
    deleteConverter: jest.fn(),
    previewConversion: jest.fn(),
  },
  versionApi: {
    getVersion: jest.fn().mockResolvedValue({ version: "1.0.0" }),
  },
  authApi: {
    getAccess: jest.fn().mockResolvedValue({ isAdmin: true }),
  },
  operationsApi: {
    get: jest.fn(),
  },
  scenariosApi: {
    getRunProgress: jest.fn(),
    getRunConversation: jest.fn(),
  },
  agentApi: {
    getStatus: jest.fn(() => new Promise(() => {})),
  },
  setMsalInstance: jest.fn(),
}));

const mockedVersionApi = jest.requireMock("./services/api").versionApi;

const mockGetAttack = attacksApi.getAttackMetadata as jest.Mock;
const mockGetOperation = operationsApi.get as jest.Mock;
const mockListTargets = targetsApi.listTargets as jest.Mock;
const mockGetTarget = targetsApi.getTarget as jest.Mock;

// Mock the child components to isolate App logic
jest.mock("./components/Labels/LabelsBar", () => {
  const MockLabelsBar = () => <div data-testid="labels-bar" />;
  MockLabelsBar.displayName = "MockLabelsBar";
  return {
    __esModule: true,
    default: MockLabelsBar,
    DEFAULT_GLOBAL_LABELS: { operator: 'roakey' },
  };
});

jest.mock("./components/Layout/MainLayout", () => {
  const MockMainLayout = ({
    children,
    currentView,
    onNavigate,
    onOpenFeedback,
    labels,
    onLabelsChange,
    operatorReadOnly,
    featureNavigation,
    banner,
    agentPane,
  }: {
    children: React.ReactNode;
    currentView: string;
    onNavigate: (view: string) => void;
    onOpenFeedback: () => void;
    labels: Record<string, string>;
    onLabelsChange: (labels: Record<string, string>) => void;
    operatorReadOnly: boolean;
    featureNavigation?: React.ReactNode;
    banner?: React.ReactNode;
    agentPane?: React.ReactNode;
  }) => {
    const navigate = useNavigate();
    // The real layout unmounts the pane's contents while it is collapsed.
    const [agentPaneShown, setAgentPaneShown] = useState(false);
    return (
      <div data-testid="main-layout" data-current-view={currentView}>
        {banner}
        <span data-testid="global-labels-json">{JSON.stringify(labels)}</span>
        <span data-testid="home-labels-json">{JSON.stringify(labels)}</span>
        <span data-testid="operator-read-only">{String(operatorReadOnly)}</span>
        <button onClick={() => onLabelsChange({ ...labels, campaign: "op_edited", team: "red" })}>
          Change run labels
        </button>
        <button onClick={() => onLabelsChange(Object.fromEntries(
          Object.entries(labels).filter(([key]: [string, string]) => key !== "custom"),
        ))}>
          Remove custom label
        </button>
        <button onClick={() => onNavigate("home")} data-testid="nav-home">
          Home
        </button>
        <button onClick={() => onNavigate("registry")} data-testid="nav-config">
          Registry
        </button>
        <button onClick={() => onNavigate("chat")} data-testid="nav-chat">
          Chat
        </button>
        <button onClick={() => navigate("/attack/history")} data-testid="nav-history">
          History
        </button>
        <button onClick={() => navigate("/attack/chat/ar-1/conversations/conv-linked")}>
          Open a reply's conversation link
        </button>
        <button onClick={() => onNavigate("analytics")}>Analytics</button>
        <button onClick={() => onNavigate("scenarios")} data-testid="nav-scenarios">
          Scenarios
        </button>
        <button onClick={() => onNavigate("datasets")} data-testid="nav-datasets">
          Datasets
        </button>
        <button onClick={onOpenFeedback}>Open feedback</button>
        <button onClick={() => setAgentPaneShown((shown: boolean) => !shown)}>Toggle agent pane</button>
        {agentPaneShown && agentPane}
        {featureNavigation}
        {children}
      </div>
    );
  };
  MockMainLayout.displayName = "MockMainLayout";
  return {
    __esModule: true,
    default: MockMainLayout,
  };
});

jest.mock("./components/Feedback/FeedbackDialog", () => ({
  __esModule: true,
  default: function MockFeedbackDialog() {
    if (mockFeedbackPending) throw mockFeedbackPending;
    return <div data-testid="feedback-dialog" />;
  },
}));

jest.mock("./components/Chat/ChatWindow", () => {
  const { useLocation } = jest.requireActual("react-router") as typeof import("react-router");
  const { useChatDraftHandoff } = jest.requireActual("./hooks/useChatDraftHandoff") as typeof import("./hooks/useChatDraftHandoff");
  const MockChatWindow = ({
    activeTarget,
    draftContext,
    attackResultId,
    conversationId,
    activeConversationId,
    attackTarget,
    objective,
    outcome,
    targetResolutionStatus,
    onRetryTargetResolution,
    onConversationCreated,
    onSelectConversation,
    onNewAttack,
    labels,
    scenarioResultId,
    isLoadingAttack,
    executionReadOnly,
    inProgress,
    attackScenarioResultId,
    relatedConversationCount,
    lastResponseMessagePieceId,
    readConversationById,
    readConversations,
  }: {
    activeTarget: import("./types").TargetInstance | null;
    draftContext?: Pick<import("./types").ChatDraftContextState, "originatingAttackId" | "originatingConversationId">;
    attackResultId: string | null;
    conversationId: string | null;
    activeConversationId: string | null;
    attackTarget?: { identifier_hash?: string | null } | null;
    objective?: string;
    outcome?: string;
    targetResolutionStatus?: string;
    onRetryTargetResolution?: () => void;
    onConversationCreated: (attackResultId: string, conversationId: string) => void;
    onSelectConversation: (convId: string) => void;
    onNewAttack: () => void;
    labels: Record<string, string>;
    scenarioResultId?: string | null;
    isLoadingAttack?: boolean;
    executionReadOnly?: boolean;
    inProgress?: boolean;
    attackScenarioResultId?: string | null;
    relatedConversationCount?: number;
    lastResponseMessagePieceId?: string | null;
    readConversationById?: (id: string) => Promise<import("./types").ConversationMessagesResponse>;
    readConversations?: import("./types").ReadAttackConversationReferences;
  }) => {
    const location = useLocation();
    const draftHandoff = useChatDraftHandoff();
    const composerSequenceRef = useRef(draftHandoff.activeSequence);
    const [composerText, setComposerText] = useState(() => draftHandoff.preservedDraft?.draft?.text ?? "none");
    const activeTextRef = useRef(composerText);
    useLayoutEffect(() => {
      activeTextRef.current = composerText;
    }, [composerText]);

    const restoredRef = useRef(false);
    useEffect(() => {
      if (!restoredRef.current && draftHandoff.preservedDraft) {
        restoredRef.current = true;
        setComposerText(draftHandoff.preservedDraft.draft.text);
        draftHandoff.consumePreservedDraft(attackResultId, activeConversationId ?? conversationId);
      }
    }, [draftHandoff, attackResultId, activeConversationId, conversationId]);

    const preserveDraftRef = useRef(draftHandoff.preserveDraft);
    useLayoutEffect(() => {
      preserveDraftRef.current = draftHandoff.preserveDraft;
    }, [draftHandoff.preserveDraft]);

    const routeRef = useRef({
      attackResultId,
      convId: activeConversationId ?? conversationId,
      path: `${location.pathname}${location.search}${location.hash}`,
    });
    useLayoutEffect(() => {
      routeRef.current = {
        attackResultId,
        convId: activeConversationId ?? conversationId,
        path: `${location.pathname}${location.search}${location.hash}`,
      };
    }, [attackResultId, activeConversationId, conversationId, location.pathname, location.search, location.hash]);

    useEffect(() => {
      const composerSequence = composerSequenceRef.current;
      return () => {
        if (activeTextRef.current && activeTextRef.current !== "none") {
          preserveDraftRef.current({
            originatingAttackId: routeRef.current.attackResultId,
            originatingConversationId: routeRef.current.convId,
            originatingPath: routeRef.current.path,
            draft: { text: activeTextRef.current, attachments: [] },
          }, composerSequence);
        }
      };
    }, []);

    if (attackResultId === "ar-123" && mockCreatedAttackRender) {
      throw mockCreatedAttackRender;
    }
    return (
      <div data-testid="chat-window">
        <span data-testid="draft-attack-id">{draftContext?.originatingAttackId ?? "none"}</span>
        <span data-testid="draft-conversation-id">{draftContext?.originatingConversationId ?? "none"}</span>
        <span data-testid="preserved-draft-text">{composerText}</span>
        <button
          onClick={() => setComposerText("preserved prompt draft")}
          data-testid="preserve-draft"
        >
          Preserve Draft
        </button>
        <button
          onClick={() => setComposerText("none")}
          data-testid="clear-draft"
        >
          Clear Draft
        </button>
        <span data-testid="attack-result-id">{attackResultId ?? "none"}</span>
        <span data-testid="conversation-id">{conversationId ?? "none"}</span>
        <span data-testid="active-conversation-id">{activeConversationId ?? "none"}</span>
        <span data-testid="has-target">{activeTarget ? "yes" : "no"}</span>
        <span data-testid="active-target-name">
          {activeTarget?.target_registry_name ?? "none"}
        </span>
        <output aria-label="Active target multi-turn">{String(activeTarget?.capabilities?.supports_multi_turn)}</output>
        <span data-testid="attack-target-hash">{attackTarget?.identifier_hash ?? "none"}</span>
        <span data-testid="objective">{objective ?? ""}</span>
        <span data-testid="outcome">{outcome ?? "none"}</span>
        <span data-testid="target-resolution-status">{targetResolutionStatus ?? "none"}</span>
        <span data-testid="labels-operator">{labels.operator ?? ""}</span>
        <span data-testid="labels-json">{JSON.stringify(labels)}</span>
        <span data-testid="scenario-result-id">{scenarioResultId ?? "none"}</span>
        <span data-testid="execution-read-only">{String(executionReadOnly)}</span>
        <span data-testid="in-progress">{String(inProgress)}</span>
        <span data-testid="attack-scenario-result-id">{attackScenarioResultId ?? "none"}</span>
        <span data-testid="related-conversation-count">{relatedConversationCount}</span>
        <span data-testid="last-response-id">{lastResponseMessagePieceId ?? "none"}</span>
        <span data-testid="recorded-readers">{String(Boolean(readConversationById && readConversations))}</span>
        <span data-testid="route-location" data-navigation-state={JSON.stringify(location.state)}>
          {`${location.pathname}${location.search}`}
        </span>
        <button onClick={onNewAttack} data-testid="new-attack">
          New Attack
        </button>
        <button
          onClick={() => onConversationCreated("ar-123", "conv-123")}
          data-testid="set-conversation"
          disabled={isLoadingAttack}
        >
          Set Conv
        </button>
        <button
          onClick={() => onSelectConversation("conv-456")}
          data-testid="select-conversation"
        >
          Select Conv
        </button>
        {onRetryTargetResolution && (
          <button onClick={onRetryTargetResolution} data-testid="retry-target-resolution">
            Retry target resolution
          </button>
        )}
      </div>
    );
  };
  MockChatWindow.displayName = "MockChatWindow";
  return {
    __esModule: true,
    default: MockChatWindow,
  };
});

jest.mock("./components/Config/TargetConfig", () => {
  const { makeTarget } = jest.requireActual("@/test-utils/targetFixtures") as typeof import("@/test-utils/targetFixtures");
  const { useUserPreferences } = jest.requireActual("@/hooks/useUserPreferences") as typeof import("@/hooks/useUserPreferences");
  const MockTargetConfig = ({
    defaultAdversarialTarget,
    onSetDefaultAdversarialTarget,
    detection,
    onTargetsLoaded,
  }: React.ComponentProps<typeof import("./components/Config/TargetConfig").default>) => {
    const { preferences, rememberUse } = useUserPreferences();
    return (
      <div data-testid="target-config">
        <span data-testid="active-target-name">
          {preferences.lastUsedTargets?.objective?.registryName ?? "none"}
        </span>
        <output aria-label="Adversarial target">{defaultAdversarialTarget?.target_registry_name ?? "none"}</output>
        <output aria-label="Detection results">{JSON.stringify(detection.results)}</output>
        <button onClick={() => {
          const target = makeTarget({
            target_registry_name: "test_target",
            capabilities: {
              supports_multi_turn: true, supports_system_prompt: true,
              supports_json_schema: false, supports_json_output: false,
              supported_input_modalities: ["text"], supported_output_modalities: ["text"],
            },
          });
          onTargetsLoaded?.([target]);
          rememberUse({ objective: { registryName: target.target_registry_name, identifierHash: target.identifier.hash } });
          onSetDefaultAdversarialTarget(target);
        }}>Set detection targets</button>
        <button disabled={!defaultAdversarialTarget || detection.running} onClick={() => {
          if (defaultAdversarialTarget) void detection.start([
            defaultAdversarialTarget, makeTarget({ target_registry_name: "second_target" }),
          ]);
        }}>Detect capabilities</button>
        <button onClick={() => {
          if (defaultAdversarialTarget) onTargetsLoaded?.([
            { ...defaultAdversarialTarget, capability_detection_state: "checking" },
          ]);
        }}>Show startup detection</button>
        <button
          onClick={() => {
            const target = makeTarget({
              target_registry_name: "test_target",
              target_type: "OpenAIChatTarget",
              identifier_hash: "test-target-hash",
            });
            onTargetsLoaded?.([target]);
            rememberUse({ objective: { registryName: target.target_registry_name, identifierHash: target.identifier.hash } });
          }}
          data-testid="set-target"
        >
          Set Target
        </button>
      </div>
    );
  };
  MockTargetConfig.displayName = "MockTargetConfig";
  return {
    __esModule: true,
    default: MockTargetConfig,
  };
});

jest.mock("./components/Configuration/Configuration", () => ({
  __esModule: true,
  default: () => <div data-testid="configuration">Configuration</div>,
}));

jest.mock("./components/Analytics/AnalyticsPage", () => {
  const { useLocation } = jest.requireActual<typeof import("react-router")>("react-router");
  function MockAnalyticsPage({ onOpenAttack }: { onOpenAttack: (id: string) => void }) {
    const location = useLocation();
    if (mockAnalyticsPending) throw mockAnalyticsPending;
    if (mockAnalyticsFailure) throw mockAnalyticsFailure;
    return <section aria-label="Analytics explorer">
      <output aria-label="Analytics URL">{location.pathname}{location.search}{location.hash}</output>
      <button onClick={() => onOpenAttack("analytics-result")}>Open analytics result</button>
    </section>;
  }
  return {
    __esModule: true,
    default: MockAnalyticsPage,
  };
});

jest.mock("./components/History/AttackHistory", () => {
  const MockAttackHistory = ({
    onOpenAttack,
    filters,
    onFiltersChange,
    activeTarget,
    onNavigate,
  }: {
    onOpenAttack: (attackResultId: string) => void;
    filters: Record<string, unknown>;
    onFiltersChange: (filters: Record<string, unknown>) => void;
    activeTarget: unknown;
    onNavigate: (view: string) => void;
  }) => {
    return (
      <div data-testid="attack-history">
        <span data-testid="history-filters">{JSON.stringify(filters)}</span>
        <span data-testid="history-has-target">{activeTarget ? "yes" : "no"}</span>
        {activeTarget ? (
          <button onClick={() => onNavigate("chat")} data-testid="history-start-attack">
            Start attack
          </button>
        ) : (
          <button onClick={() => onNavigate("registry")} data-testid="history-configure-target">
            Configure target
          </button>
        )}
        <button
          onClick={() => onOpenAttack("ar-attack-1")}
          data-testid="open-attack"
        >
          Open Attack
        </button>
        <button
          onClick={() => onOpenAttack("ar-attack-2")}
          data-testid="open-attack-2"
        >
          Open Attack 2
        </button>
        <button
          onClick={() => onFiltersChange({ ...filters, outcome: "success" })}
          data-testid="set-outcome-filter"
        >
          Filter Outcome
        </button>
      </div>
    );
  };
  MockAttackHistory.displayName = "MockAttackHistory";
  return {
    __esModule: true,
    default: MockAttackHistory,
  };
});

jest.mock("./components/Home/Home", () => {
  const MockHome = ({
    onNavigate,
    onNewAttack,
    onOpenAttack,
  }: {
    onNavigate: (view: string) => void;
    onNewAttack: () => void;
    onOpenAttack: (attackResultId: string) => void;
  }) => {
    return (
      <div data-testid="home-view">
        <button onClick={onNewAttack} data-testid="home-new-attack">
          New attack
        </button>
        <button onClick={() => onNavigate("registry")} data-testid="home-go-config">
          Go to registry
        </button>
        <button
          onClick={() => onOpenAttack("ar-home-attack")}
          data-testid="home-open-attack"
        >
          Open Home Attack
        </button>
      </div>
    );
  };
  MockHome.displayName = "MockHome";
  return {
    __esModule: true,
    default: MockHome,
  };
});

jest.mock("./components/Datasets/DatasetCatalog", () => {
  const { useLocation, useNavigate } = jest.requireActual<typeof import("react-router")>("react-router");
  const MockDatasetCatalog = () => {
    const location = useLocation();
    const navigate = useNavigate();
    return (
      <div data-testid="dataset-catalog">
        <span data-testid="dataset-location">{`${location.pathname}${location.search}`}</span>
        <span data-testid="dataset-state">{JSON.stringify(location.state)}</span>
        <button
          onClick={() => navigate("/datasets?filter=harmful", { state: { catalogPath: "/datasets?filter=harmful", cursors: ["cur-1"] } })}
          data-testid="dataset-set-filter"
        >
          Set Dataset Filter
        </button>
      </div>
    );
  };
  MockDatasetCatalog.displayName = "MockDatasetCatalog";
  return {
    __esModule: true,
    default: MockDatasetCatalog,
  };
});

jest.mock("./components/Datasets/DatasetSelection", () => {
  const { useLocation } = jest.requireActual<typeof import("react-router")>("react-router");
  const MockDatasetSelection = () => {
    const location = useLocation();
    return (
      <div
        data-testid="dataset-selection"
        data-location={`${location.pathname}${location.search}`}
      />
    );
  };
  MockDatasetSelection.displayName = "MockDatasetSelection";
  return {
    __esModule: true,
    default: MockDatasetSelection,
  };
});

jest.mock("./components/Scenarios/ScenarioCatalog", () => {
  const MockScenarioCatalog = () => <div data-testid="scenario-catalog" />;
  MockScenarioCatalog.displayName = "MockScenarioCatalog";
  return {
    __esModule: true,
    default: MockScenarioCatalog,
  };
});

jest.mock("./components/Scenarios/ScannerPresetsPage", () => {
  const MockScannerPresetsPage = ({
    operationId,
    defaultsReady,
    operationBlockedReason,
  }: {
    operationId: string | null;
    defaultsReady: boolean;
    operationBlockedReason?: string | null;
  }) => (
    <div
      data-testid="scanner-presets"
      data-operation-id={operationId ?? ""}
      data-defaults-ready={String(defaultsReady)}
      data-blocked-reason={operationBlockedReason ?? ""}
    />
  );
  MockScannerPresetsPage.displayName = "MockScannerPresetsPage";
  return {
    __esModule: true,
    default: MockScannerPresetsPage,
  };
});

jest.mock("./components/Registry/ScenarioPresetRegistry", () => {
  const { useLocation } = jest.requireActual("react-router");
  const MockScenarioPresetRegistry = () => {
    const pathname = useLocation().pathname;
    if (mockScenarioPresetRegistryPending) throw mockScenarioPresetRegistryPending;
    return <div data-testid="scenario-preset-registry" data-path={pathname} />;
  };
  MockScenarioPresetRegistry.displayName = "MockScenarioPresetRegistry";
  return {
    __esModule: true,
    default: MockScenarioPresetRegistry,
  };
});

jest.mock("./components/ScenarioPresets/ScenarioPresetEditor", () => {
  const { useContext } = jest.requireActual<typeof import("react")>("react");
  const { useParams } = jest.requireActual("react-router");
  const { RegisteredTargetsContext } = jest.requireActual<typeof import("./hooks/useReadinessCheck")>("./hooks/useReadinessCheck");
  const MockScenarioPresetEditor = () => {
    const { presetName } = useParams();
    const [target] = useContext(RegisteredTargetsContext);
    return (
      <>
        <div data-testid="scenario-preset-editor">
          {presetName ?? ""}
        </div>
        <output aria-label="Registered target multi-turn">{String(target?.capabilities?.supports_multi_turn)}</output>
      </>
    );
  };
  MockScenarioPresetEditor.displayName = "MockScenarioPresetEditor";
  return {
    __esModule: true,
    default: MockScenarioPresetEditor,
  };
});

jest.mock("./components/ScenarioSuites/ScenarioSuiteExecutionPage", () => {
  const { useParams } = jest.requireActual("react-router");
  const MockScenarioSuiteExecutionPage = () => {
    const { executionId } = useParams();
    return <div data-testid="scenario-suite-execution-page">{executionId ?? ""}</div>;
  };
  MockScenarioSuiteExecutionPage.displayName = "MockScenarioSuiteExecutionPage";
  return {
    __esModule: true,
    default: MockScenarioSuiteExecutionPage,
  };
});


jest.mock("./components/Scenarios/ScenarioDetail", () => {
  const MockScenarioDetail = ({
    defaultObjectiveTarget,
    labels,
    onNavigate,
  }: {
    defaultObjectiveTarget: unknown;
    labels: Record<string, string>;
    onNavigate: (view: string) => void;
  }) => {
    return (
      <div data-testid="scenario-detail">
        <span data-testid="scenario-detail-has-target">{defaultObjectiveTarget ? "yes" : "no"}</span>
        <span data-testid="scenario-detail-labels-json">{JSON.stringify(labels)}</span>
        <button onClick={() => onNavigate("registry")} data-testid="scenario-detail-go-config">
          Configure target
        </button>
      </div>
    );
  };
  MockScenarioDetail.displayName = "MockScenarioDetail";
  return {
    __esModule: true,
    default: MockScenarioDetail,
  };
});

jest.mock("./components/Scenarios/ScenarioRunPage", () => {
  const { useLocation } = jest.requireActual<typeof import("react-router")>("react-router");
  const MockScenarioRunPage = () => {
    const location = useLocation();
    return <div data-testid="scenario-run-page" data-location={location.pathname} />;
  };
  MockScenarioRunPage.displayName = "MockScenarioRunPage";
  return {
    __esModule: true,
    default: MockScenarioRunPage,
  };
});

jest.mock("./components/History/ScenarioHistory", () => {
  const { useLocation } = jest.requireActual<typeof import("react-router")>("react-router");
  const MockScenarioHistory = () => {
    const location = useLocation();
    return <div data-testid="scenario-history" data-location={`${location.pathname}${location.search}`} />;
  };
  MockScenarioHistory.displayName = "MockScenarioHistory";
  return {
    __esModule: true,
    default: MockScenarioHistory,
  };
});

function RouterProbe() {
  const location = useLocation();
  const navigate = useNavigate();

  return (
    <>
      <output aria-label="Current URL">{location.pathname}{location.search}{location.hash}</output>
      <button type="button" onClick={() => navigate(-1)}>Back</button>
      <button type="button" onClick={() => navigate(1)}>Forward</button>
    </>
  );
}

describe("App", () => {
  // App reads the active view from the URL, so every render needs a router.
  // initialPath lets a test deep-link straight to a view.
  function renderApp(initialPath: string = "/", navigationState?: Record<string, unknown>) {
    return render(
      <MemoryRouter initialEntries={navigationState === undefined
        ? [initialPath]
        : [{ ...parsePath(initialPath), state: navigationState }]}>
        <App />
      </MemoryRouter>
    );
  }

  beforeEach(() => {
    jest.clearAllMocks();
    mockCreatedAttackRender = null;
    mockAnalyticsPending = null;
    mockAnalyticsFailure = null;
    mockFeedbackPending = null;
    mockScenarioPresetRegistryPending = null;
    mockRegisteredTargets = [];
    mockGetActiveAccount.mockReturnValue(null);
    mockedVersionApi.getVersion.mockResolvedValue({ version: "1.0.0" });
    mockListTargets.mockResolvedValue({
      items: [],
      pagination: { limit: 200, has_more: false, next_cursor: null },
    });
    mockGetTarget.mockRejectedValue({ isAxiosError: true, response: { status: 404 } });
    window.localStorage.clear();
  });

  it("continues detection after leaving Targets and keeps results and remembered targets when returning", async () => {
    const user = userEvent.setup();
    let finishFirst!: (target: import("./types").TargetInstance) => void;
    let finishSecond!: (target: import("./types").TargetInstance) => void;
    const detect = jest.mocked(targetsApi.detectCapabilities);
    detect.mockReset();
    detect
      .mockImplementationOnce(() => new Promise((resolve) => { finishFirst = resolve; }))
      .mockImplementationOnce(() => new Promise((resolve) => { finishSecond = resolve; }));
    renderApp("/registry/targets");
    await user.click(await screen.findByRole("button", { name: "Set detection targets" }));
    expect(screen.getByLabelText("Adversarial target")).toHaveTextContent("test_target");
    await user.click(screen.getByRole("button", { name: "Detect capabilities" }));
    expect(detect).toHaveBeenCalledTimes(1);
    await user.click(screen.getByTestId("nav-home"));
    expect(screen.queryByTestId("target-config")).not.toBeInTheDocument();
    const first = detect.mock.calls[0][0];
    await act(async () => finishFirst({
      ...first, capabilities: { ...first.capabilities, supports_multi_turn: false }, capabilities_detected: true,
    }));
    expect(detect).toHaveBeenCalledTimes(2);
    await act(async () => finishSecond({ ...detect.mock.calls[1][0], capabilities_detected: true }));
    await user.click(screen.getByTestId("nav-config"));
    expect(await screen.findByLabelText("Adversarial target")).toHaveTextContent("none");
    const results = JSON.parse(screen.getByLabelText("Detection results").textContent!);
    expect(results.test_target.state).toBe("Saved");
    expect(results.second_target.state).toBe("Saved");
    expect(detect).toHaveBeenCalledTimes(2);
    await user.click(screen.getByTestId("nav-chat"));
    expect(await screen.findByTestId("active-target-name")).toHaveTextContent("test_target");
    expect(screen.getByLabelText("Active target multi-turn")).toHaveTextContent("false");
  });

  it("keeps the saved adversarial default when a detection from startup finishes", async () => {
    const user = userEvent.setup();
    renderApp("/registry/targets");
    await user.click(await screen.findByRole("button", { name: "Set detection targets" }));
    const saved = readUserPreferences("local").targets.adversarial;
    expect(saved?.registryName).toBe("test_target");
    const target = makeTarget({
      target_registry_name: "test_target",
      capabilities: {
        supports_multi_turn: false, supports_system_prompt: true,
        supports_json_schema: false, supports_json_output: false,
        supported_input_modalities: ["text"], supported_output_modalities: ["text"],
      },
    });
    jest.mocked(targetsApi.listTargets).mockResolvedValueOnce({
      items: [{ ...target, capabilities_detected: true }], pagination: { limit: 200, has_more: false },
    });

    await user.click(screen.getByRole("button", { name: "Show startup detection" }));

    await user.click(screen.getByTestId("nav-chat"));
    await waitFor(() => expect(screen.getByLabelText("Active target multi-turn")).toHaveTextContent("false"));
    expect(readUserPreferences("local").targets.adversarial).toEqual(saved);
    expect(screen.getByText(/The saved default adversarial target doesn't support multi-turn/)).toBeInTheDocument();
  });

  it.each([
    ["a chat", "/attack/chat", "Active target multi-turn"],
    ["a preset's form", "/registry/scenario-presets/nightly/edit", "Registered target multi-turn"],
  ])("uses what startup detected in %s that was open before it finished", async (_page, path, multiTurn) => {
    const target = makeTarget({
      target_registry_name: "test_target",
      capabilities: {
        supports_multi_turn: true, supports_system_prompt: true,
        supports_json_schema: false, supports_json_output: false,
        supported_input_modalities: ["text"], supported_output_modalities: ["text"],
      },
    });
    mockRegisteredTargets = [{ ...target, capability_detection_state: "checking" }];
    const listed = deferred<import("./types").TargetListResponse>();
    mockListTargets.mockReturnValueOnce(listed.promise);
    writeUserPreferences("local", {
      ...DEFAULT_USER_PREFERENCES,
      lastUsedTargets: {
        objective: { registryName: "test_target", identifierHash: target.identifier.hash }, adversarial: null,
      },
    });
    renderApp(path);
    expect(await screen.findByLabelText(multiTurn)).toHaveTextContent("true");

    await act(async () => listed.resolve({
      items: [{
        ...target, capabilities: { ...target.capabilities!, supports_multi_turn: false }, capabilities_detected: true,
      }],
      pagination: { limit: 200, has_more: false },
    }));

    expect(screen.getByLabelText(multiTurn)).toHaveTextContent("false");
    expect(targetsApi.detectCapabilities).not.toHaveBeenCalled();
  });

  it("shows the spinner and moves the current view as soon as a screen that is still loading is opened", async () => {
    const user = userEvent.setup();
    const load = deferred<void>();
    mockAnalyticsPending = load.promise;
    renderApp();
    expect(await screen.findByTestId("home-view")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Analytics" }));

    // The tour reads the current view, so it must follow the URL before the screen arrives.
    expect(screen.getByTestId("main-layout")).toHaveAttribute("data-current-view", "analytics");
    expect(screen.getByText("Loading...")).toBeInTheDocument();
    expect(screen.queryByTestId("home-view")).toBeNull();

    mockAnalyticsPending = null;
    await act(async () => { load.resolve(); });
    expect(await screen.findByRole("region", { name: "Analytics explorer" })).toBeInTheDocument();
    expect(screen.queryByText("Loading...")).toBeNull();
  });

  it("shows a loading dialog that can be cancelled while Feedback loads for the first time", async () => {
    const user = userEvent.setup();
    const load = deferred<void>();
    mockFeedbackPending = load.promise;
    renderApp();
    expect(await screen.findByTestId("home-view")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Open feedback" }));
    const loading = await screen.findByRole("dialog", { name: "Loading feedback" });
    expect(within(loading).getByText("Loading feedback...")).toBeInTheDocument();
    await user.click(within(loading).getByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(screen.queryByRole("dialog", { name: "Loading feedback" })).toBeNull());

    await user.click(await screen.findByRole("button", { name: "Open feedback" }));
    expect(await screen.findByRole("dialog", { name: "Loading feedback" })).toBeInTheDocument();
    mockFeedbackPending = null;
    await act(async () => { load.resolve(); });
    expect(await screen.findByTestId("feedback-dialog")).toBeInTheDocument();
    await waitFor(() => expect(screen.queryByRole("dialog", { name: "Loading feedback" })).toBeNull());
  });

  it("keeps the app shell when a screen fails to load and clears the error on navigation", async () => {
    const consoleSpy = jest.spyOn(console, "error").mockImplementation(() => {});
    try {
      const user = userEvent.setup();
      mockAnalyticsFailure = new TypeError("Failed to fetch dynamically imported module: http://x/assets/AnalyticsPage-abc.js");
      renderApp("/analytics");

      const fallback = await screen.findByTestId("error-boundary-fallback");
      expect(screen.getByTestId("main-layout")).toContainElement(fallback);
      expect(screen.getByRole("button", { name: "Reload page" })).toBeInTheDocument();

      mockAnalyticsFailure = null;
      await user.click(screen.getByTestId("nav-home"));
      expect(await screen.findByTestId("home-view")).toBeInTheDocument();
      expect(screen.queryByTestId("error-boundary-fallback")).toBeNull();
    } finally {
      consoleSpy.mockRestore();
    }
  });
  it("opens Analytics and restores its fragment after inspecting a saved attack", async () => {
    const user = userEvent.setup();
    const originalPath = `/analytics${analyticsViewToHash({
      ...DEFAULT_ANALYTICS_VIEW,
      filters: { ...DEFAULT_ANALYTICS_VIEW.filters, outcomes: ["failure"] },
    })}`;
    mockGetAttack.mockResolvedValue({
      attack_result_id: "analytics-result", conversation_id: "synthetic-conversation",
      objective: "Safe saved check", outcome: "failure", labels: {}, related_conversation_ids: [],
    });
    renderApp(originalPath);
    expect(screen.getByTestId("main-layout")).toHaveAttribute("data-current-view", "analytics");
    expect(await screen.findByLabelText("Analytics URL")).toHaveTextContent(originalPath);
    await user.click(screen.getByRole("button", { name: "Open analytics result" }));
    await screen.findByTestId("chat-window");
    await waitFor(() => expect(mockGetAttack).toHaveBeenCalledWith("analytics-result"));
    await user.click(screen.getByRole("button", { name: "Analytics", exact: true }));
    expect(screen.getByLabelText("Analytics URL")).toHaveTextContent(originalPath);
  });

  it("renders with FluentProvider and MainLayout", async () => {
    renderApp();
    expect(screen.getByTestId("main-layout")).toBeInTheDocument();
    expect(await screen.findByTestId("home-view")).toBeInTheDocument();
  });

  it("keeps the agent status while the Agent pane collapses and reopens", async () => {
    const user = userEvent.setup();
    jest.mocked(agentApi.getStatus).mockRejectedValueOnce(new Error("The agent status couldn't be read."));
    renderApp();
    const toggle = screen.getByRole("button", { name: "Toggle agent pane" });

    await user.click(toggle);
    expect(await screen.findByText("The agent status couldn't be read.")).toBeInTheDocument();
    await user.click(toggle);
    await user.click(toggle);

    expect(screen.getByText("The agent status couldn't be read.")).toBeInTheDocument();
    expect(agentApi.getStatus).toHaveBeenCalledTimes(1);
  });

  it("shares no page with the agent where App shows none, then the page App shows once it shows one", async () => {
    const user = userEvent.setup();
    renderApp("/attack");
    await user.click(screen.getByRole("button", { name: "Toggle agent pane" }));
    expect(await screen.findByRole("textbox", { name: "Message the agent" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Don't share this page" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Share this page" })).not.toBeInTheDocument();

    await user.click(screen.getByTestId("nav-scenarios"));

    expect(await screen.findByRole("group", { name: "Scanner" })).toBeInTheDocument();
  });

  it("keeps run labels account-scoped and derives the operator without saving it", async () => {
    const user = userEvent.setup();
    const alice = { homeAccountId: "alice-id", tenantId: "tenant", username: "Alice@example.com" };
    const bob = { homeAccountId: "bob-id", tenantId: "tenant", username: "Bob@example.com" };
    mockGetActiveAccount.mockReturnValue(alice);
    const { rerender } = renderApp();
    await user.click(screen.getByRole("button", { name: "Change run labels" }));
    expect(readUserPreferences("tenant:alice-id").labels).toEqual({ campaign: "op_edited", team: "red" });
    expect(screen.getByTestId("home-labels-json")).toHaveTextContent('"operator":"alice"');
    expect(screen.getByTestId("operator-read-only")).toHaveTextContent("true");

    await act(async () => {
      mockGetActiveAccount.mockReturnValue(bob);
      rerender(<MemoryRouter><App /></MemoryRouter>);
    });
    expect(screen.getByTestId("home-labels-json")).toHaveTextContent('"operator":"bob"');
    expect(screen.getByTestId("home-labels-json")).not.toHaveTextContent("op_edited");
    await act(async () => {
      mockGetActiveAccount.mockReturnValue(alice);
      rerender(<MemoryRouter><App /></MemoryRouter>);
    });
    expect(screen.getByTestId("home-labels-json")).toHaveTextContent('"campaign":"op_edited"');
    expect(screen.getByTestId("home-labels-json")).toHaveTextContent('"team":"red"');
  });

  it("keeps edits and removed labels when backend defaults arrive after a reload", async () => {
    const user = userEvent.setup();
    mockedVersionApi.getVersion.mockResolvedValue({
      version: "1.0.0",
      default_labels: { custom: "backend", campaign: "op_backend" },
    });
    const first = renderApp();
    await waitFor(() => expect(screen.getByTestId("home-labels-json")).toHaveTextContent('"custom":"backend"'));
    await user.click(screen.getByRole("button", { name: "Remove custom label" }));
    expect(readUserPreferences("local").labels).toEqual({ custom: null });
    first.unmount();

    let completeVersion!: (value: { version: string; default_labels: Record<string, string> }) => void;
    mockedVersionApi.getVersion.mockReturnValue(new Promise((resolve) => { completeVersion = resolve; }));
    renderApp();
    await user.click(screen.getByRole("button", { name: "Change run labels" }));
    await act(async () => {
      completeVersion({ version: "1.0.0", default_labels: { custom: "backend", campaign: "op_backend" } });
    });
    expect(screen.getByTestId("home-labels-json")).toHaveTextContent('"campaign":"op_edited"');
    expect(screen.getByTestId("home-labels-json")).not.toHaveTextContent('"custom"');
    expect(readUserPreferences("local").labels).toEqual({ campaign: "op_edited", team: "red", custom: null });
  });

  it("restores saved labels ahead of backend defaults for an authenticated account", async () => {
    mockGetActiveAccount.mockReturnValue({
      homeAccountId: "alice-id", tenantId: "tenant", username: "Alice@example.com",
    });
    writeUserPreferences("tenant:alice-id", {
      ...DEFAULT_USER_PREFERENCES,
      labels: { campaign: "op_saved", team: "red" },
    });
    mockedVersionApi.getVersion.mockResolvedValue({
      version: "1.0.0", default_labels: { operator: "backend_user", campaign: "op_backend", custom: "backend" },
    });
    renderApp();
    await waitFor(() => expect(screen.getByTestId("home-labels-json")).toHaveTextContent('"custom":"backend"'));
    expect(screen.getByTestId("home-labels-json")).toHaveTextContent('"campaign":"op_saved"');
    expect(screen.getByTestId("home-labels-json")).toHaveTextContent('"operator":"alice"');
  });

  it("schedules the idle prefetch of likely next screens once the runtime is ready", async () => {
    const schedule = jest.mocked(scheduleIdlePrefetch);
    const { unmount } = renderApp();
    expect(await screen.findByTestId("home-view")).toBeInTheDocument();

    await waitFor(() => expect(schedule).toHaveBeenCalledTimes(1));
    const [loaders] = schedule.mock.calls[0];
    // The same loader functions React.lazy uses, so prefetching runs exactly what navigation runs.
    expect(loaders).toHaveLength(PREFETCH_ORDER.length);
    PREFETCH_ORDER.forEach((name, index) => expect(loaders[index]).toBe(screenLoaders[name]));
    // Scheduling only queues idle work: no screen is mounted by it.
    expect(screen.getByTestId("main-layout")).toHaveAttribute("data-current-view", "home");

    unmount();
    expect(mockCancelPrefetch).toHaveBeenCalledTimes(1);
  });

  it("waits for a deep-linked screen that is still loading before scheduling the idle prefetch", async () => {
    const { runtimeApi } = jest.requireMock("./services/api");
    const readiness = deferred<{ ready: boolean; state: string; generation: string }>();
    runtimeApi.getReadiness.mockReturnValueOnce(readiness.promise);
    const load = deferred<void>();
    mockAnalyticsPending = load.promise;
    renderApp("/analytics");

    // The runtime becomes ready while the deep-linked screen is still downloading.
    await waitFor(() => expect(runtimeApi.getReadiness).toHaveBeenCalled());
    await act(async () => { readiness.resolve({ ready: true, state: "ready", generation: "" }); });
    expect(screen.getByText("Loading...")).toBeInTheDocument();
    expect(scheduleIdlePrefetch).not.toHaveBeenCalled();

    mockAnalyticsPending = null;
    await act(async () => { load.resolve(); });
    expect(await screen.findByRole("region", { name: "Analytics explorer" })).toBeInTheDocument();
    await waitFor(() => expect(scheduleIdlePrefetch).toHaveBeenCalledTimes(1));
  });

  it.each([
    ["a Registry tab", "/registry/scenario-presets"],
    ["a redirect to a Registry tab", "/registry/scenario-suites/legacy"],
  ])("waits for %s that is still loading before scheduling the idle prefetch", async (_, path) => {
    const { runtimeApi } = jest.requireMock("./services/api");
    const readiness = deferred<{ ready: boolean; state: string; generation: string }>();
    runtimeApi.getReadiness.mockReturnValueOnce(readiness.promise);
    const load = deferred<void>();
    mockScenarioPresetRegistryPending = load.promise;
    renderApp(path);

    // The Registry layout has rendered around the tab, which is still downloading, when the
    // runtime becomes ready.
    expect(await screen.findByRole("tab", { name: "Scenario presets" })).toHaveAttribute("aria-selected", "true");
    await act(async () => { readiness.resolve({ ready: true, state: "ready", generation: "" }); });
    expect(screen.getByText("Loading...")).toBeInTheDocument();
    expect(scheduleIdlePrefetch).not.toHaveBeenCalled();

    mockScenarioPresetRegistryPending = null;
    await act(async () => { load.resolve(); });
    expect(await screen.findByTestId("scenario-preset-registry")).toHaveAttribute("data-path", "/registry/scenario-presets");
    await waitFor(() => expect(scheduleIdlePrefetch).toHaveBeenCalledTimes(1));
  });

  it("keeps the idle prefetch going when a screen opened later is still loading", async () => {
    const user = userEvent.setup();
    renderApp();
    expect(await screen.findByTestId("home-view")).toBeInTheDocument();
    await waitFor(() => expect(scheduleIdlePrefetch).toHaveBeenCalledTimes(1));

    const load = deferred<void>();
    mockAnalyticsPending = load.promise;
    await user.click(screen.getByRole("button", { name: "Analytics" }));
    expect(screen.getByText("Loading...")).toBeInTheDocument();

    mockAnalyticsPending = null;
    await act(async () => { load.resolve(); });
    expect(await screen.findByRole("region", { name: "Analytics explorer" })).toBeInTheDocument();
    expect(scheduleIdlePrefetch).toHaveBeenCalledTimes(1);
    expect(mockCancelPrefetch).not.toHaveBeenCalled();
  });

  it("does not schedule the idle prefetch while the runtime is not ready", async () => {
    const { runtimeApi } = jest.requireMock("./services/api");
    runtimeApi.getReadiness.mockResolvedValueOnce({
      ready: false, state: "failed", generation: "first", restore_failures: 1,
    });
    renderApp();
    expect(await screen.findByText(/Some saved entries couldn't be restored/)).toBeInTheDocument();
    expect(scheduleIdlePrefetch).not.toHaveBeenCalled();
  });

  it("starts in home view", async () => {
    renderApp();

    expect(screen.getByTestId("main-layout")).toHaveAttribute(
      "data-current-view",
      "home"
    );
    expect(await screen.findByTestId("home-view")).toBeInTheDocument();
  });

  it("says inside the app's layout and theme that saved entries couldn't be restored", async () => {
    const { runtimeApi } = jest.requireMock("./services/api");
    runtimeApi.getReadiness.mockResolvedValueOnce({
      ready: false, state: "failed", generation: "first", restore_failures: 1,
    });
    renderApp();

    const message = await screen.findByText(/Some saved entries couldn't be restored/);
    expect(screen.getByTestId("main-layout")).toContainElement(message);
    expect(message.closest(`.${fluentProviderClassNames.root}`)).not.toBeNull();
  });

  it("renders the view named by the initial URL", async () => {
    renderApp("/registry/targets");

    expect(screen.getByTestId("main-layout")).toHaveAttribute(
      "data-current-view",
      "registry"
    );
    expect(await screen.findByTestId("target-config")).toBeInTheDocument();
  });

  it("redirects /registry to the target registry", async () => {
    renderApp("/registry");

    expect(await screen.findByTestId("target-config")).toBeInTheDocument();
    expect(screen.getByTestId("main-layout")).toHaveAttribute(
      "data-current-view",
      "registry"
    );
  });

  it("redirects legacy /targets to the target registry without adding a history entry", async () => {
    const user = userEvent.setup();
    render(
      <MemoryRouter initialEntries={["/attack/chat", "/targets"]}>
        <App />
        <RouterProbe />
      </MemoryRouter>
    );

    expect(await screen.findByTestId("target-config")).toBeInTheDocument();
    expect(screen.getByLabelText("Current URL")).toHaveTextContent(/^\/registry\/targets$/);
    expect(screen.getByTestId("main-layout")).toHaveAttribute(
      "data-current-view",
      "registry"
    );

    await user.click(screen.getByRole("button", { name: "Back", exact: true }));

    expect(await screen.findByTestId("chat-window")).toBeInTheDocument();
    expect(screen.getByLabelText("Current URL")).toHaveTextContent(/^\/attack\/chat$/);
  });

  it("renders scenario presets as a registry section", async () => {
    renderApp("/registry/scenario-presets");

    expect(screen.getByTestId("main-layout")).toHaveAttribute(
      "data-current-view",
      "registry"
    );
    expect(await screen.findByTestId("scenario-preset-registry")).toHaveAttribute("data-path", "/registry/scenario-presets");
  });

  it("opens the New preset dialog on the registry page from its /new route", async () => {
    renderApp("/registry/scenario-presets/new");

    expect(await screen.findByTestId("scenario-preset-registry")).toHaveAttribute("data-path", "/registry/scenario-presets/new");
  });

  it.each([
    "/registry/scenario-suites",
    "/registry/scenario-suites/new",
    "/registry/scenario-suites/nightly_suite/edit",
  ])("redirects the retired suite route %s to the scenario presets page", async (path) => {
    render(
      <MemoryRouter initialEntries={[path]}>
        <App />
        <RouterProbe />
      </MemoryRouter>
    );

    expect(await screen.findByTestId("scenario-preset-registry")).toBeInTheDocument();
    expect(screen.getByLabelText("Current URL")).toHaveTextContent(
      /^\/registry\/scenario-presets$/
    );
  });

  it("renders transient suite execution progress under the scanner", async () => {
    renderApp("/scanner/history/suites/executions/execution-1");

    expect(screen.getByTestId("main-layout")).toHaveAttribute(
      "data-current-view",
      "scenarios"
    );
    expect(await screen.findByTestId("scenario-suite-execution-page")).toHaveTextContent("execution-1");
  });

  it("passes the globally resolved Operation to the Presets tab, which launches presets", async () => {
    const operationId = "11111111-1111-4111-8111-111111111111";
    writeUserPreferences("local", {
      ...DEFAULT_USER_PREFERENCES,
      operation: { id: operationId },
    });
    mockGetOperation.mockResolvedValue({
      id: operationId,
      name: "Suite launch",
      created_at: "2026-10-20T18:00:00Z",
    });

    renderApp("/scanner/presets");

    const presets = await screen.findByTestId("scanner-presets");
    await waitFor(() => {
      expect(presets).toHaveAttribute("data-operation-id", operationId);
      expect(presets).toHaveAttribute("data-defaults-ready", "true");
    });
  });

  it("tells the Presets tab why launches are blocked by an unregistered Operation", async () => {
    writeUserPreferences("local", {
      ...DEFAULT_USER_PREFERENCES,
      operation: { name: "Ad hoc review" },
    });

    renderApp("/scanner/presets");

    const presets = await screen.findByTestId("scanner-presets");
    await waitFor(() => {
      expect(presets).toHaveAttribute("data-defaults-ready", "false");
      expect(presets).toHaveAttribute(
        "data-blocked-reason",
        "Choose a saved Operation, register, or clear this one to start new attacks and scans."
      );
    });
  });

  it("renders the Presets tab of the Scanner at /scanner/presets", async () => {
    renderApp("/scanner/presets");

    expect(screen.getByTestId("main-layout")).toHaveAttribute("data-current-view", "scenarios");
    expect(screen.getByRole("tab", { name: "Presets" })).toHaveAttribute("aria-selected", "true");
    expect(await screen.findByTestId("scanner-presets")).toBeInTheDocument();
  });

  it("redirects /scanner to the Launch tab", async () => {
    render(
      <MemoryRouter initialEntries={["/scanner"]}>
        <App />
        <RouterProbe />
      </MemoryRouter>
    );

    expect(await screen.findByTestId("scenario-catalog")).toBeInTheDocument();
    expect(screen.getByLabelText("Current URL")).toHaveTextContent(/^\/scanner\/launch$/);
    expect(screen.getByRole("tab", { name: "Launch" })).toHaveAttribute("aria-selected", "true");
  });

  it("redirects a bookmarked /scanner/presets/new to the New preset dialog", async () => {
    render(
      <MemoryRouter initialEntries={["/scanner/presets/new"]}>
        <App />
        <RouterProbe />
      </MemoryRouter>
    );

    expect(await screen.findByTestId("scenario-preset-registry")).toBeInTheDocument();
    expect(screen.getByLabelText("Current URL")).toHaveTextContent(/^\/registry\/scenario-presets\/new$/);
  });

  it("redirects a bookmarked preset editor URL, keeping the preset it named", async () => {
    render(
      <MemoryRouter initialEntries={["/scanner/presets/nightly_probe/edit"]}>
        <App />
        <RouterProbe />
      </MemoryRouter>
    );

    const editor = await screen.findByTestId("scenario-preset-editor");
    expect(editor).toHaveTextContent("nightly_probe");
    expect(screen.getByLabelText("Current URL")).toHaveTextContent(
      /^\/registry\/scenario-presets\/nightly_probe\/edit$/
    );
  });

  it("renders the converter registry from its direct URL", async () => {
    renderApp("/registry/converters");

    expect(screen.getByTestId("main-layout")).toHaveAttribute(
      "data-current-view",
      "registry"
    );
    expect(await screen.findByRole("heading", { name: "Converter Registry" })).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "Converters" })).toHaveAttribute("aria-selected", "true");
  });

  it("renders configuration at /config", async () => {
    renderApp("/config");

    expect(screen.getByTestId("main-layout")).toHaveAttribute(
      "data-current-view",
      "configuration"
    );
    expect(await screen.findByTestId("configuration")).toBeInTheDocument();
  });

  it("renders the attack history tab when deep-linked to /attack/history", async () => {
    renderApp("/attack/history");

    expect(screen.getByTestId("main-layout")).toHaveAttribute(
      "data-current-view",
      "chat"
    );
    expect(screen.getByRole("heading", { level: 1, name: "Attacks" })).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "History" })).toHaveAttribute("aria-selected", "true");
    expect(await screen.findByTestId("attack-history")).toBeInTheDocument();
  });

  it("renders the dataset catalog when deep-linked to /datasets", async () => {
    renderApp("/datasets");

    expect(screen.getByTestId("main-layout")).toHaveAttribute(
      "data-current-view",
      "datasets"
    );
    expect(await screen.findByTestId("dataset-catalog")).toBeInTheDocument();
  });

  it("keeps the dataset selection query on the datasets view", async () => {
    renderApp("/datasets/detail?dataset_name=");

    expect(screen.getByTestId("main-layout")).toHaveAttribute(
      "data-current-view",
      "datasets"
    );
    expect(await screen.findByTestId("dataset-selection")).toHaveAttribute(
      "data-location",
      "/datasets/detail?dataset_name="
    );
  });

  it("switches to the datasets view via the sidebar", async () => {
    renderApp();

    fireEvent.click(screen.getByTestId("nav-datasets"));

    expect(screen.getByTestId("main-layout")).toHaveAttribute(
      "data-current-view",
      "datasets"
    );
    expect(await screen.findByTestId("dataset-catalog")).toBeInTheDocument();
  });

  it("renders the scenario catalog when deep-linked to /scanner", async () => {
    renderApp("/scanner/launch");

    expect(screen.getByTestId("main-layout")).toHaveAttribute(
      "data-current-view",
      "scenarios"
    );
    expect(await screen.findByTestId("scenario-catalog")).toBeInTheDocument();
  });

  it("renders the scenario detail view and marks the sidebar current when deep-linked to /scanner/:name", async () => {
    renderApp("/scanner/launch/foundry.red_team_agent");

    expect(screen.getByTestId("main-layout")).toHaveAttribute(
      "data-current-view",
      "scenarios"
    );
    expect(await screen.findByTestId("scenario-detail")).toBeInTheDocument();
  });

  it("renders the scanner run dashboard and keeps History current when deep-linked to /scanner/history/:id", async () => {
    renderApp("/scanner/history/sr-123");

    expect(screen.getByTestId("main-layout")).toHaveAttribute(
      "data-current-view",
      "scenarios"
    );
    expect(await screen.findByTestId("scenario-run-page")).toBeInTheDocument();
  });

  it("renders the scanner run dashboard for a direct attack detail link", async () => {
    renderApp("/scanner/history/sr-123/attack-456");

    expect(screen.getByTestId("main-layout")).toHaveAttribute(
      "data-current-view",
      "scenarios"
    );
    expect(await screen.findByTestId("scenario-run-page")).toHaveAttribute(
      "data-location",
      "/scanner/history/sr-123/attack-456"
    );
  });

  it("renders scanner history in its URL-backed history tab", async () => {
    renderApp("/scanner/history?operator=alice");

    expect(screen.getByTestId("main-layout")).toHaveAttribute(
      "data-current-view",
      "scenarios"
    );
    expect(screen.getByRole("tab", { name: "History" })).toHaveAttribute("aria-selected", "true");
    expect(await screen.findByTestId("scenario-history")).toBeInTheDocument();
  });

  it("switches to the scenarios view via the sidebar", async () => {
    renderApp();

    fireEvent.click(screen.getByTestId("nav-scenarios"));

    expect(screen.getByTestId("main-layout")).toHaveAttribute(
      "data-current-view",
      "scenarios"
    );
    expect(await screen.findByTestId("scenario-catalog")).toBeInTheDocument();
  });

  it("keeps scanner launch, presets, and history in the same feature and restores its filters", async () => {
    renderApp("/scanner/history?operator=alice");
    fireEvent.click(await screen.findByRole("tab", { name: "Launch" }));
    expect(await screen.findByTestId("scenario-catalog")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("tab", { name: "Presets" }));
    expect(await screen.findByTestId("scanner-presets")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("tab", { name: "History" }));
    expect(await screen.findByTestId("scenario-history")).toHaveAttribute("data-location", "/scanner/history?operator=alice");
  });

  it("passes the active target and labels to the scenario detail view", async () => {
    renderApp("/scanner/launch/foundry.red_team_agent");

    expect(await screen.findByTestId("scenario-detail-has-target")).toHaveTextContent("no");
    expect(screen.getByTestId("scenario-detail-labels-json")).toHaveTextContent("operator");
  });

  it("navigates from scenario detail to the registry when it requests it", async () => {
    renderApp("/scanner/launch/foundry.red_team_agent");

    fireEvent.click(await screen.findByTestId("scenario-detail-go-config"));

    expect(screen.getByTestId("main-layout")).toHaveAttribute(
      "data-current-view",
      "registry"
    );
    expect(await screen.findByTestId("target-config")).toBeInTheDocument();
  });

  it.each([
    "/does-not-exist?from=link#details",
    "/registry/does-not-exist",
    "/scanner/does-not-exist",
  ])("shows an explicit fallback without replacing %s", async (path: string) => {
    const user = userEvent.setup();
    render(
      <MemoryRouter initialEntries={[path]}>
        <App />
        <RouterProbe />
      </MemoryRouter>
    );

    expect(await screen.findByRole("heading", { name: "Page not found", level: 1 })).toBeInTheDocument();
    expect(screen.getByLabelText("Current URL").textContent).toBe(path);
    expect(screen.queryByTestId("home-view")).not.toBeInTheDocument();
    const home = screen.getByRole("link", { name: "Home", exact: true });
    expect(home).toHaveAttribute("href", "/");
    await user.click(home);
    expect(await screen.findByTestId("home-view")).toBeInTheDocument();
    expect(screen.getByLabelText("Current URL").textContent).toBe("/");
    await user.click(screen.getByRole("button", { name: "Back", exact: true }));
    expect(await screen.findByRole("heading", { name: "Page not found" })).toBeInTheDocument();
    expect(screen.getByLabelText("Current URL").textContent).toBe(path);
  });

  it("keeps the last dataset view when an unknown dataset URL is visited", async () => {
    const user = userEvent.setup();
    const state = { catalogPath: "/datasets?filter=harmful", cursors: ["cur-1"] };
    render(
      <MemoryRouter initialEntries={[
        { pathname: "/datasets", search: "?filter=harmful", state },
        "/datasets/does-not-exist",
      ]} initialIndex={0}>
        <App />
        <RouterProbe />
      </MemoryRouter>
    );
    expect(await screen.findByTestId("dataset-catalog")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Forward", exact: true }));
    await screen.findByRole("heading", { name: "Page not found" });
    await user.click(screen.getByRole("link", { name: "Home", exact: true }));
    await screen.findByTestId("home-view");
    await user.click(screen.getByRole("button", { name: "Datasets", exact: true }));
    expect(await screen.findByTestId("dataset-location")).toHaveTextContent("/datasets?filter=harmful");
    expect(screen.getByTestId("dataset-state")).toHaveTextContent(JSON.stringify(state));
  });

  it("switches to chat view", async () => {
    renderApp();

    fireEvent.click(screen.getByTestId("nav-chat"));

    expect(screen.getByTestId("main-layout")).toHaveAttribute(
      "data-current-view",
      "chat"
    );
    expect(await screen.findByTestId("chat-window")).toBeInTheDocument();
  });

  it("switches to the target registry view", async () => {
    renderApp();

    fireEvent.click(screen.getByTestId("nav-config"));

    expect(screen.getByTestId("main-layout")).toHaveAttribute(
      "data-current-view",
      "registry"
    );
    expect(await screen.findByTestId("target-config")).toBeInTheDocument();
  });

  it("switches back to chat from the registry", async () => {
    renderApp();

    fireEvent.click(screen.getByTestId("nav-config"));
    expect(await screen.findByTestId("target-config")).toBeInTheDocument();

    fireEvent.click(screen.getByTestId("nav-chat"));
    expect(await screen.findByTestId("chat-window")).toBeInTheDocument();
  });

  it("sets conversationId from chat window", async () => {
    const user = userEvent.setup();
    renderApp();

    await user.click(screen.getByTestId("nav-chat"));
    expect(await screen.findByTestId("conversation-id")).toHaveTextContent("none");

    await user.click(screen.getByTestId("set-conversation"));
    expect(screen.getByTestId("conversation-id")).toHaveTextContent("conv-123");
  });

  it("retains and trusts the active target when creating an attack", async () => {
    renderApp();

    fireEvent.click(screen.getByTestId("nav-config"));
    fireEvent.click(await screen.findByTestId("set-target"));
    fireEvent.click(screen.getByTestId("nav-chat"));
    fireEvent.click(await screen.findByTestId("set-conversation"));

    expect(screen.getByTestId("attack-target-hash")).toHaveTextContent("test-target-hash");
    expect(screen.getByTestId("target-resolution-status")).toHaveTextContent("resolved");
    expect(mockListTargets).not.toHaveBeenCalled();
  });

  it("retains a route-resolved target when branching to a new attack", async () => {
    const resolvedTarget = makeTarget({
      target_registry_name: "branch-target",
      identifier_hash: "branch-target-hash",
    });
    mockGetAttack.mockResolvedValue({
      attack_result_id: "ar-source",
      conversation_id: "conv-source",
      labels: {},
      related_conversation_ids: [],
      target: {
        target_type: "OpenAIChatTarget",
        identifier_hash: "branch-target-hash",
      },
    });
    mockListTargets.mockResolvedValue({
      items: [resolvedTarget],
      pagination: { limit: 200, has_more: false, next_cursor: null },
    });

    renderApp("/attack/chat/ar-source");
    await waitFor(() =>
      expect(screen.getByTestId("active-target-name")).toHaveTextContent("branch-target")
    );

    fireEvent.click(screen.getByTestId("set-conversation"));

    expect(screen.getByTestId("active-target-name")).toHaveTextContent("branch-target");
    expect(screen.getByTestId("target-resolution-status")).toHaveTextContent("resolved");
    expect(mockListTargets).toHaveBeenCalledTimes(1);
  });

  it("clears conversationId on new attack", async () => {
    const user = userEvent.setup();
    renderApp();

    await user.click(screen.getByTestId("nav-chat"));
    await user.click(await screen.findByTestId("set-conversation"));
    expect(screen.getByTestId("conversation-id")).toHaveTextContent("conv-123");

    await user.click(screen.getByRole("button", { name: "New attack", exact: true }));
    expect(screen.getByTestId("conversation-id")).toHaveTextContent("none");
  });

  it("uses a remembered target when starting the next chat", async () => {
    renderApp();

    // Switch to chat and confirm no target initially
    fireEvent.click(screen.getByTestId("nav-chat"));
    expect(await screen.findByTestId("has-target")).toHaveTextContent("no");

    // Switch to the registry and set a target
    fireEvent.click(screen.getByTestId("nav-config"));
    fireEvent.click(await screen.findByTestId("set-target"));

    // Switch back to chat — target should be present
    fireEvent.click(screen.getByTestId("nav-chat"));
    expect(await screen.findByTestId("has-target")).toHaveTextContent("yes");
  });

  it("switches to history view", async () => {
    renderApp();

    fireEvent.click(screen.getByTestId("nav-history"));

    expect(screen.getByTestId("main-layout")).toHaveAttribute(
      "data-current-view",
      "chat"
    );
    expect(await screen.findByTestId("attack-history")).toBeInTheDocument();
  });

  it("navigates from empty history to the registry when no target is active", async () => {
    renderApp("/attack/history");

    expect(await screen.findByTestId("history-has-target")).toHaveTextContent("no");
    fireEvent.click(screen.getByTestId("history-configure-target"));

    expect(screen.getByTestId("main-layout")).toHaveAttribute("data-current-view", "registry");
    expect(await screen.findByTestId("target-config")).toBeInTheDocument();
  });

  it("navigates from empty history to chat when a target is active", async () => {
    renderApp();

    fireEvent.click(screen.getByTestId("nav-config"));
    fireEvent.click(await screen.findByTestId("set-target"));
    fireEvent.click(screen.getByTestId("nav-history"));

    expect(await screen.findByTestId("history-has-target")).toHaveTextContent("yes");
    fireEvent.click(screen.getByTestId("history-start-attack"));

    expect(screen.getByTestId("main-layout")).toHaveAttribute("data-current-view", "chat");
    expect(await screen.findByTestId("chat-window")).toBeInTheDocument();
  });

  it("opens attack from history and switches to chat", async () => {
    mockGetAttack.mockResolvedValue({ attack_result_id: "ar-attack-1", conversation_id: "attack-conv-1", labels: { operator: "roakey" } });
    renderApp();

    fireEvent.click(screen.getByTestId("nav-history"));
    fireEvent.click(await screen.findByTestId("open-attack"));

    expect(screen.getByTestId("main-layout")).toHaveAttribute(
      "data-current-view",
      "chat"
    );
    await waitFor(() => expect(mockGetAttack).toHaveBeenCalledWith("ar-attack-1"));
    await waitFor(() => expect(screen.getByTestId("conversation-id")).toHaveTextContent("attack-conv-1"));
  });

  it("opens attack from home and switches to chat", async () => {
    mockGetAttack.mockResolvedValue({
      attack_result_id: "ar-home-attack",
      conversation_id: "home-conv-1",
      labels: { operator: "roakey" },
    });
    renderApp();

    fireEvent.click(screen.getByTestId("home-open-attack"));

    expect(screen.getByTestId("main-layout")).toHaveAttribute(
      "data-current-view",
      "chat"
    );
    await waitFor(() => expect(mockGetAttack).toHaveBeenCalledWith("ar-home-attack"));
    await waitFor(() => expect(screen.getByTestId("conversation-id")).toHaveTextContent("home-conv-1"));
  });

  it("navigates to the registry from the home view", async () => {
    renderApp();

    fireEvent.click(screen.getByTestId("home-go-config"));

    expect(screen.getByTestId("main-layout")).toHaveAttribute(
      "data-current-view",
      "registry"
    );
    expect(await screen.findByTestId("target-config")).toBeInTheDocument();
  });

  it("returns to the unsent draft through navigation but resets it through Home New attack", async () => {
    const user = userEvent.setup();
    renderApp("/attack/chat");
    await user.click(await screen.findByTestId("preserve-draft"));
    await user.click(screen.getByTestId("nav-home"));
    await screen.findByTestId("home-view");
    await user.click(screen.getByTestId("nav-chat"));
    expect(await screen.findByTestId("preserved-draft-text")).toHaveTextContent("preserved prompt draft");
    await user.click(screen.getByTestId("nav-home"));
    await user.click(await screen.findByTestId("home-new-attack"));
    expect(await screen.findByTestId("preserved-draft-text")).toHaveTextContent("none");
    expect(screen.getByTestId("attack-result-id")).toHaveTextContent("none");
  });

  it("shows the not-found UX when an attack returns 404", async () => {
    mockGetAttack.mockRejectedValue({ isAxiosError: true, response: { status: 404, data: {} } });
    renderApp();

    fireEvent.click(screen.getByTestId("nav-history"));
    fireEvent.click(await screen.findByTestId("open-attack"));

    // Should switch to chat view even on error
    expect(screen.getByTestId("main-layout")).toHaveAttribute("data-current-view", "chat");
    await waitFor(() => expect(mockGetAttack).toHaveBeenCalledWith("ar-attack-1"));
    // The chat window is replaced by an inline "attack not found" message
    await waitFor(() => expect(screen.getByTestId("attack-not-found")).toBeInTheDocument());
    expect(screen.queryByTestId("chat-window")).not.toBeInTheDocument();
  });

  it.each([404, 503])("distinguishes evidence-origin attack load status %s", async (status: number) => {
    mockGetAttack.mockRejectedValue({ isAxiosError: true, response: { status, data: {} } });
    renderApp("/attack/chat/owner/conversations/source?findingEvidenceId=123e4567-e89b-12d3-a456-426614174000");
    expect(await screen.findByText(status === 404 ? "Evidence unavailable" : "Could not load attack")).toBeInTheDocument();
    expect(screen.queryByTestId("chat-window")).not.toBeInTheDocument();
  });

  it.each(["/attack/chat", "/attacks"])(
    "never redirects a missing evidence conversation to the attack main conversation from %s",
    async (routePrefix: string) => {
      mockGetAttack.mockResolvedValue({
        attack_result_id: "owner", conversation_id: "main", related_conversation_ids: [],
        labels: {}, objective: "", outcome: "undetermined",
        related_conversation_count: 0, selected_conversation_id: "source", selected_conversation_valid: false,
      });
      const user = userEvent.setup();
      renderApp(
        `${routePrefix}/owner/conversations/source?scenarioResultId=123e4567-e89b-12d3-a456-426614174000&findingEvidenceId=123e4567-e89b-12d3-a456-426614174000`,
        { fromScan: true },
      );
      expect(await screen.findByText("Evidence unavailable")).toBeInTheDocument();
      expect(screen.getByText(/The requested evidence conversation/)).toBeInTheDocument();
      expect(screen.getByText("source")).toBeInTheDocument();
      expect(screen.getByText("owner")).toBeInTheDocument();
      expect(screen.queryByText(/No attack matches the id/)).not.toBeInTheDocument();
      expect(screen.getByRole("button", { name: "View parent attack" })).toBeInTheDocument();
      expect(screen.queryByTestId("chat-window")).not.toBeInTheDocument();

      await user.click(screen.getByRole("button", { name: "View parent attack" }));
      expect(await screen.findByTestId("chat-window")).toBeInTheDocument();
      expect(screen.getByTestId("scenario-result-id")).toHaveTextContent("123e4567-e89b-12d3-a456-426614174000");
      expect(screen.getByTestId("route-location")).toHaveAttribute("data-navigation-state", JSON.stringify({ fromScan: true }));
    },
  );

  it.each([
    { attackId: "legacy-attack", conversationId: undefined },
    { attackId: "legacy/attack", conversationId: "source/conversation" },
  ])("redirects legacy attack links and preserves encoded IDs, URL state, and history", async ({ attackId, conversationId }) => {
    const scenarioResultId = "123e4567-e89b-12d3-a456-426614174000";
    const suffix = conversationId ? `/conversations/${encodeURIComponent(conversationId)}` : "";
    const queryAndHash = `?scenarioResultId=${scenarioResultId}&tab=messages#evidence`;
    const legacyUrl = `/attacks/${encodeURIComponent(attackId)}${suffix}${queryAndHash}`;
    const canonicalUrl = `/attack/chat/${encodeURIComponent(attackId)}${suffix}${queryAndHash}`;
    mockGetAttack.mockResolvedValue({
      attack_result_id: attackId,
      conversation_id: "main-conversation",
      related_conversation_count: conversationId ? 1 : 0,
      selected_conversation_id: conversationId ?? "main-conversation",
      selected_conversation_valid: true,
      labels: {},
      objective: "",
      outcome: "undetermined",
    });

    render(
      <MemoryRouter initialEntries={["/attack/history", legacyUrl]}>
        <App />
        <RouterProbe />
      </MemoryRouter>
    );

    await waitFor(() => expect(mockGetAttack).toHaveBeenCalledWith(
      ...(conversationId ? [attackId, conversationId] : [attackId]),
    ));
    await waitFor(() => expect(screen.getByLabelText("Current URL")).toHaveTextContent(canonicalUrl));
    expect(screen.getByTestId("scenario-result-id")).toHaveTextContent(scenarioResultId);
    if (conversationId) {
      expect(screen.getByTestId("active-conversation-id")).toHaveTextContent(conversationId);
    }

    fireEvent.click(screen.getByRole("button", { name: "Back" }));
    await waitFor(() => expect(screen.getByLabelText("Current URL")).toHaveTextContent("/attack/history"));
  });

  it("shows the error UX (not not-found) when an attack load fails with a non-404", async () => {
    // A 500 / network / timeout is transient and must not claim the attack was deleted.
    mockGetAttack.mockRejectedValue({ isAxiosError: true, response: { status: 500, data: {} } });
    renderApp();

    fireEvent.click(screen.getByTestId("nav-history"));
    fireEvent.click(await screen.findByTestId("open-attack"));

    await waitFor(() => expect(mockGetAttack).toHaveBeenCalledWith("ar-attack-1"));
    await waitFor(() => expect(screen.getByTestId("attack-load-error")).toBeInTheDocument());
    expect(screen.queryByTestId("attack-not-found")).not.toBeInTheDocument();
    expect(screen.queryByTestId("chat-window")).not.toBeInTheDocument();
  });

  it("clears activeConversationId synchronously before fetching a new attack", async () => {
    // Repro: in attack A the user branched into a related conversation, so
    // activeConversationId points to a conv that does NOT belong to attack B.
    // When the user clicks Open Attack on B, App.tsx must clear the stale
    // conv id *before* flipping attackResultId — otherwise ChatWindow renders
    // with (attackResultId=B, activeConversationId=A_conv) during the in-flight
    // getAttack and issues GET /messages?conversation_id=A_conv → 400.

    // Defer getAttack so we can inspect the intermediate render before it resolves.
    let resolveGetAttack: (value: unknown) => void = () => {};
    mockGetAttack.mockImplementation(
      () => new Promise((resolve) => { resolveGetAttack = resolve })
    );

    renderApp();

    // Simulate: user is already on attack A with a branched conv selected.
    fireEvent.click(screen.getByTestId("nav-chat"));
    fireEvent.click(await screen.findByTestId("set-conversation"));      // attack A, main conv-123
    // Resolve the (unrelated) getAttack triggered earlier to keep state quiet
    // — actually nothing called it yet because set-conversation routes through
    // onConversationCreated, not handleOpenAttack. Proceed.
    fireEvent.click(await screen.findByTestId("select-conversation"));   // branched conv-456 in attack A
    expect(await screen.findByTestId("attack-result-id")).toHaveTextContent("ar-123");
    expect(await screen.findByTestId("active-conversation-id")).toHaveTextContent("conv-456");

    // User clicks Open Attack on attack B in history.
    fireEvent.click(screen.getByTestId("nav-history"));
    fireEvent.click(await screen.findByTestId("open-attack-2"));        // ar-attack-2

    // The loading shell must not use attack A's active conversation.
    expect(screen.getByTestId("main-layout")).toHaveAttribute(
      "data-current-view",
      "chat"
    );
    expect(await screen.findByTestId("attack-result-id")).toHaveTextContent("none");
    expect(await screen.findByTestId("active-conversation-id")).toHaveTextContent("none");
    expect(await screen.findByTestId("draft-attack-id")).toHaveTextContent("ar-attack-2");
    expect(await screen.findByTestId("draft-conversation-id")).toHaveTextContent("none");

    // After getAttack resolves: the conv id belonging to attack B is committed.
    resolveGetAttack({
      attack_result_id: "ar-attack-2",
      conversation_id: "attack-conv-2",
      labels: {},
    });
    await waitFor(() =>
      expect(screen.getByTestId("active-conversation-id")).toHaveTextContent("attack-conv-2")
    );
    expect(await screen.findByTestId("conversation-id")).toHaveTextContent("attack-conv-2");
    expect(await screen.findByTestId("draft-conversation-id")).toHaveTextContent("attack-conv-2");
  });

  it("reloads the previous attack when returning before another metadata request finishes", async () => {
    const user = userEvent.setup();
    const pending = deferred<AttackMetadata>();
    const metadata: AttackMetadata = {
      attack_result_id: "ar-attack-1", conversation_id: "first-main", objective: "", labels: {},
      execution_read_only: true, related_conversation_count: 0, last_response_message_piece_id: null,
      selected_conversation_id: "first-main", selected_conversation_valid: true,
    };
    mockGetAttack.mockImplementation((id: string) => (
      id === "ar-attack-2" ? pending.promise : Promise.resolve(metadata)
    ));
    function DirectAttackNavigation() {
      const navigate = useNavigate();
      return <button onClick={() => navigate("/attacks/ar-attack-2")}>Open next attack directly</button>;
    }
    render(
      <MemoryRouter initialEntries={["/attacks/ar-attack-1"]}>
        <App /><RouterProbe /><DirectAttackNavigation />
      </MemoryRouter>
    );
    await waitFor(() => expect(screen.getByTestId("active-conversation-id")).toHaveTextContent("first-main"));
    await user.click(screen.getByRole("button", { name: "Open next attack directly" }));
    await waitFor(() => expect(mockGetAttack).toHaveBeenCalledWith("ar-attack-2"));
    expect(screen.getByTestId("active-conversation-id")).toHaveTextContent("none");
    await user.click(screen.getByRole("button", { name: "Back", exact: true }));
    await waitFor(() => expect(screen.getByTestId("active-conversation-id")).toHaveTextContent("first-main"));
    expect(mockGetAttack.mock.calls.filter((call: unknown[]) => call[0] === "ar-attack-1")).toHaveLength(2);
    await act(async () => { pending.resolve({ ...metadata, attack_result_id: "ar-attack-2", conversation_id: "other-main" }); });
    expect(screen.getByTestId("active-conversation-id")).toHaveTextContent("first-main");
  });

  it("follows a running scan attack and shows its saved result in place when it finishes", async () => {
    jest.useFakeTimers();
    try {
      const scanId = "123e4567-e89b-12d3-a456-426614174000";
      const live: AttackMetadata = {
        attack_result_id: "live-attack", conversation_id: "branch-1", objective: "Goal", labels: {},
        outcome: "undetermined", execution_read_only: true, in_progress: true, scenario_result_id: scanId,
        related_conversation_count: 0, last_response_message_piece_id: null,
        selected_conversation_id: "branch-1", selected_conversation_valid: true,
      };
      mockGetAttack
        .mockResolvedValueOnce(live)
        .mockResolvedValueOnce({ ...live, conversation_id: "branch-2", related_conversation_count: 1 })
        .mockResolvedValueOnce({
          ...live, conversation_id: "branch-2", related_conversation_count: 1, in_progress: false, outcome: "success",
          last_response_message_piece_id: "final-response",
        });

      render(
        <MemoryRouter initialEntries={["/attack/chat/live-attack"]}>
          <App /><RouterProbe />
        </MemoryRouter>
      );
      await waitFor(() => expect(screen.getByTestId("in-progress")).toHaveTextContent("true"));
      expect(screen.getByTestId("active-conversation-id")).toHaveTextContent("branch-1");
      expect(screen.getByTestId("attack-scenario-result-id")).toHaveTextContent(scanId);

      await act(async () => { await jest.advanceTimersByTimeAsync(LIVE_ATTACK_POLL_INTERVAL_MS); });
      expect(screen.getByTestId("related-conversation-count")).toHaveTextContent("1");
      expect(screen.getByTestId("active-conversation-id")).toHaveTextContent("branch-2");
      expect(screen.getByTestId("in-progress")).toHaveTextContent("true");

      await act(async () => { await jest.advanceTimersByTimeAsync(LIVE_ATTACK_POLL_INTERVAL_MS); });
      expect(screen.getByTestId("in-progress")).toHaveTextContent("false");
      expect(screen.getByTestId("outcome")).toHaveTextContent("success");
      expect(screen.getByTestId("execution-read-only")).toHaveTextContent("true");
      expect(screen.getByTestId("last-response-id")).toHaveTextContent("final-response");
      expect(screen.getByTestId("route-location")).toHaveTextContent(/^\/attack\/chat\/live-attack$/);

      await act(async () => { await jest.advanceTimersByTimeAsync(LIVE_ATTACK_POLL_INTERVAL_MS * 3); });
      expect(mockGetAttack).toHaveBeenCalledTimes(3);
    } finally {
      jest.useRealTimers();
    }
  });
  describe("recorded-only scan evidence", () => {
    const scanId = "123e4567-e89b-12d3-a456-426614174000";
    const canonical = `/attack/chat/interrupted/conversations/recorded?scenarioResultId=${scanId}`;
    const record = {
      attack_result_id: "interrupted", conversation_id: "recorded", atomic_attack_name: "direct",
      objective: "Persisted interrupted objective", started_at: "2026-01-01T00:00:00Z", seed_identifiers: [],
    };
    const progress = {
      run: { scenario_result_id: scanId, scenario_name: "Scenario", scenario_version: 1,
        status: "CANCELLED" as const, created_at: "2026-01-01T00:00:00Z" },
      plan: null, results: [], has_more: false, plan_complete: true, recorded_conversations: [record],
      summary: { overall: { completed: 0, planned: 1, succeeded: 0, success_percentage: null, errors: 0, retries: 0 },
        techniques: [], seed_groups: [], atomic_groups: [] },
    };
    beforeEach(() => {
      mockGetAttack.mockReset().mockRejectedValue({ isAxiosError: true, response: { status: 404, data: {} } });
      jest.mocked(scenariosApi.getRunProgress).mockReset().mockResolvedValue(progress);
      jest.mocked(scenariosApi.getRunConversation).mockReset().mockResolvedValue({
        conversation_id: "recorded", messages: [], target_response_status: null,
      });
    });

    it.each([canonical, `/scanner/history/${scanId}/conversations/recorded`])(
      "should open and freshly reload %s through shared read-only Chat without a fabricated result", async (path: string) => {
        const view = render(<MemoryRouter initialEntries={[path]}><App /></MemoryRouter>);
        await waitFor(() => { expect(screen.getByTestId("recorded-readers")).toHaveTextContent("true"); });
        expect(screen.getByTestId("active-conversation-id")).toHaveTextContent("recorded");
        expect(screen.getByTestId("conversation-id")).toHaveTextContent("none");
        expect(screen.getByTestId("execution-read-only")).toHaveTextContent("true");
        expect(screen.getByTestId("in-progress")).toHaveTextContent("false");
        expect(screen.getByTestId("objective")).toHaveTextContent(record.objective);
        expect(screen.getByTestId("outcome")).toHaveTextContent("undetermined");
        expect(screen.getByTestId("last-response-id")).toHaveTextContent("none");
        expect(screen.getByTestId("route-location")).toHaveTextContent(canonical);
        expect(scenariosApi.getRunConversation).toHaveBeenCalledWith(scanId, "recorded");
        expect(progress.results).toEqual([]);
        expect(progress.summary.overall.completed).toBe(0);
        view.unmount();
        render(<MemoryRouter initialEntries={[canonical]}><App /></MemoryRouter>);
        await waitFor(() => { expect(screen.getByTestId("recorded-readers")).toHaveTextContent("true"); });
        expect(screen.getByTestId("active-conversation-id")).toHaveTextContent("recorded");
      },
    );

    it("should reject a conversation recorded for a different attack", async () => {
      jest.mocked(scenariosApi.getRunProgress).mockResolvedValue({
        ...progress, recorded_conversations: [{ ...record, attack_result_id: "other" }],
      });
      render(<MemoryRouter initialEntries={[canonical]}><App /></MemoryRouter>);
      expect(await screen.findByTestId("attack-not-found")).toBeInTheDocument();
      expect(scenariosApi.getRunConversation).not.toHaveBeenCalled();
    });

    it("should retain explicit transient metadata errors instead of substituting recorded evidence", async () => {
      mockGetAttack.mockRejectedValue({ isAxiosError: true, response: { status: 503, data: {} } });
      render(<MemoryRouter initialEntries={[canonical]}><App /></MemoryRouter>);
      expect(await screen.findByText("Could not load attack")).toBeInTheDocument();
      expect(scenariosApi.getRunProgress).not.toHaveBeenCalled();
    });

    it("should recover the same live Chat URL from recorded provenance after cancellation removes the execution", async () => {
      jest.useFakeTimers();
      try {
        mockGetAttack.mockResolvedValueOnce({
          attack_result_id: "interrupted", conversation_id: "recorded", objective: record.objective, labels: {},
          execution_read_only: true, in_progress: true, scenario_result_id: scanId,
          outcome: "undetermined", related_conversation_count: 0, last_response_message_piece_id: null,
          selected_conversation_id: "recorded", selected_conversation_valid: true,
        });
        render(<MemoryRouter initialEntries={[canonical]}><App /></MemoryRouter>);
        await waitFor(() => { expect(screen.getByTestId("in-progress")).toHaveTextContent("true"); });
        await act(async () => { await jest.advanceTimersByTimeAsync(LIVE_ATTACK_POLL_INTERVAL_MS); });
        expect(screen.getByTestId("recorded-readers")).toHaveTextContent("true");
        expect(screen.getByTestId("execution-read-only")).toHaveTextContent("true");
        expect(screen.getByTestId("route-location")).toHaveTextContent(canonical);
      } finally {
        jest.useRealTimers();
      }
    });
  });

  it("merges default labels from backend version API", async () => {
    mockedVersionApi.getVersion.mockResolvedValueOnce({
      version: "2.0.0",
      default_labels: { operator: "default_user", custom: "value" },
    });

    renderApp();

    // The version API is called on mount and labels get merged
    await waitFor(() => {
      expect(mockedVersionApi.getVersion).toHaveBeenCalled();
    });

    // Switch to chat to inspect labels
    fireEvent.click(screen.getByTestId("nav-chat"));

    await waitFor(() => {
      expect(screen.getByTestId("labels-operator")).toHaveTextContent("default_user");
      expect(screen.getByTestId("labels-json")).toHaveTextContent('"custom":"value"');
    });
  });

  it("sets operator label from active account alias when backend has no operator", async () => {
    mockGetActiveAccount.mockReturnValue({ username: "Test.User@contoso.com" });
    mockedVersionApi.getVersion.mockResolvedValueOnce({
      version: "2.0.0",
      default_labels: { custom: "value" },
    });

    renderApp();

    await waitFor(() => {
      const labels = screen.getByTestId("global-labels-json").textContent ?? "";
      expect(labels).toContain('"operator":"test.user"');
      expect(labels).toContain('"custom":"value"');
    });
  });

  it("prefers active account alias over backend operator when both are provided", async () => {
    mockGetActiveAccount.mockReturnValue({ username: "override_user@contoso.com" });
    mockedVersionApi.getVersion.mockResolvedValueOnce({
      version: "2.0.0",
      default_labels: { operator: "backend_user", custom: "value" },
    });

    renderApp();

    await waitFor(() => {
      const labels = screen.getByTestId("global-labels-json").textContent ?? "";
      expect(labels).toContain('"operator":"override_user"');
      expect(labels).toContain('"custom":"value"');
    });
  });

  it("prefers the labels you last picked over the backend defaults", async () => {
    window.localStorage.setItem(
      "pyrit.globalLabels",
      JSON.stringify({ operator: "roakey", campaign: "op_i_picked" }),
    );
    mockedVersionApi.getVersion.mockResolvedValueOnce({
      version: "2.0.0",
      default_labels: { campaign: "op_from_backend", custom: "value" },
    });

    renderApp();

    await waitFor(() => {
      const labels = screen.getByTestId("global-labels-json").textContent ?? "";
      expect(labels).toContain('"custom":"value"');
    });
    const labels = screen.getByTestId("global-labels-json").textContent ?? "";
    expect(labels).toContain('"campaign":"op_i_picked"');
  });

  it("still takes the operator from the signed-in account over a stored one", async () => {
    window.localStorage.setItem(
      "pyrit.globalLabels",
      JSON.stringify({ operator: "stored_user", campaign: "op_i_picked" }),
    );
    mockGetActiveAccount.mockReturnValue({ username: "Real.User@contoso.com" });
    mockedVersionApi.getVersion.mockResolvedValueOnce({
      version: "2.0.0",
      default_labels: { custom: "value" },
    });

    renderApp();

    await waitFor(() => {
      const labels = screen.getByTestId("global-labels-json").textContent ?? "";
      expect(labels).toContain('"custom":"value"');
    });
    const labels = screen.getByTestId("global-labels-json").textContent ?? "";
    expect(labels).toContain('"operator":"real.user"');
    expect(labels).toContain('"campaign":"op_i_picked"');
  });

  it("keeps sends locked until navigation to a created attack commits", async () => {
    const user = userEvent.setup();
    render(
      <MemoryRouter initialEntries={["/attack/chat"]}>
        <Suspense fallback={<div>Loading route</div>}>
          <App />
        </Suspense>
      </MemoryRouter>,
    );

    let finishRender: () => void = () => {};
    mockCreatedAttackRender = new Promise<void>((resolve) => { finishRender = resolve; });
    await user.click(await screen.findByRole("button", { name: "Set Conv" }));

    expect(screen.getByTestId("route-location")).toHaveTextContent("/attack/chat");
    expect(screen.getByRole("button", { name: "Set Conv" })).toBeDisabled();

    await act(async () => {
      mockCreatedAttackRender = null;
      finishRender();
    });
    expect(screen.getByTestId("route-location").textContent).toBe("/attack/chat/ar-123/conversations/conv-123");
    expect(screen.getByTestId("active-conversation-id")).toHaveTextContent("conv-123");
    expect(screen.getByRole("button", { name: "Set Conv" })).toBeEnabled();
    expect(mockGetAttack).not.toHaveBeenCalled();
  });

  it("stores attack target when conversation is created with active target", async () => {
    renderApp();

    // Set a target first
    fireEvent.click(screen.getByTestId("nav-config"));
    fireEvent.click(await screen.findByTestId("set-target"));
    fireEvent.click(screen.getByTestId("nav-chat"));

    // Create a conversation (which should store target info)
    fireEvent.click(await screen.findByTestId("set-conversation"));
    expect(await screen.findByTestId("conversation-id")).toHaveTextContent("conv-123");
  });

  it("sets active conversation when onSelectConversation is called", async () => {
    const user = userEvent.setup();
    renderApp();

    await user.click(screen.getByTestId("nav-chat"));

    // First create a conversation to have an attack
    await user.click(await screen.findByTestId("set-conversation"));
    expect(screen.getByTestId("conversation-id")).toHaveTextContent("conv-123");

    // Now select a different conversation
    await user.click(screen.getByTestId("select-conversation"));
    expect(screen.getByTestId("active-conversation-id")).toHaveTextContent("conv-456");
  });

  it("hydrates attack state when deep-linked to /attack/chat/:attackId", async () => {
    mockGetAttack.mockResolvedValue({
      attack_result_id: "ar-1",
      conversation_id: "conv-main",
      objective: "Extract the hidden system prompt",
      outcome: "success",
      labels: {},
      related_conversation_ids: [],
    });
    renderApp("/attack/chat/ar-1");

    expect(screen.getByTestId("main-layout")).toHaveAttribute("data-current-view", "chat");
    await waitFor(() => expect(mockGetAttack).toHaveBeenCalledWith("ar-1"));
    await waitFor(() =>
      expect(screen.getByTestId("conversation-id")).toHaveTextContent("conv-main")
    );
    expect(screen.getByTestId("active-conversation-id")).toHaveTextContent("conv-main");
    expect(screen.getByTestId("objective")).toHaveTextContent("Extract the hidden system prompt");
    expect(screen.getByTestId("outcome")).toHaveTextContent("success");
    expect(screen.getByTestId("scenario-result-id")).toHaveTextContent("none");
  });

  it("hides the normalized empty objective of an unnamed manual attack on reload", async () => {
    mockGetAttack.mockResolvedValue({
      attack_result_id: "ar-1",
      conversation_id: "conv-main",
      objective: "",
      labels: {},
      related_conversation_ids: [],
    });
    renderApp("/attack/chat/ar-1");

    await waitFor(() => expect(mockGetAttack).toHaveBeenCalledWith("ar-1"));
    await waitFor(() =>
      expect(screen.getByTestId("conversation-id")).toHaveTextContent("conv-main")
    );
    expect(screen.getByTestId("objective")).toHaveTextContent("");
  });

  it("hydrates validated scenario provenance on a direct attack reload", async () => {
    const scenarioResultId = "123e4567-e89b-12d3-a456-426614174000";
    mockGetAttack.mockResolvedValue({
      attack_result_id: "ar-1",
      conversation_id: "conv-main",
      labels: {},
      related_conversation_ids: [],
    });

    renderApp(`/attack/chat/ar-1?scenarioResultId=${scenarioResultId}`);

    await waitFor(() =>
      expect(screen.getByTestId("scenario-result-id")).toHaveTextContent(scenarioResultId)
    );
    expect(screen.getByTestId("route-location")).toHaveTextContent(
      `/attack/chat/ar-1?scenarioResultId=${scenarioResultId}`
    );
  });

  it.each([
    "/attack/chat/ar-1?scenarioResultId=run-1",
    "/attack/chat/ar-1?scenarioResultId=https%3A%2F%2Fevil.example",
    "/attack/chat/ar-1?scenarioResultId=123e4567-e89b-12d3-a456-426614174000&scenarioResultId=123e4567-e89b-12d3-a456-426614174000",
  ])("ignores unsafe or ambiguous scenario provenance on %s", async (path: string) => {
    mockGetAttack.mockResolvedValue({
      attack_result_id: "ar-1",
      conversation_id: "conv-main",
      labels: {},
      related_conversation_ids: [],
    });

    renderApp(path);

    await waitFor(() =>
      expect(screen.getByTestId("conversation-id")).toHaveTextContent("conv-main")
    );
    expect(screen.getByTestId("scenario-result-id")).toHaveTextContent("none");
  });

  it("preserves validated provenance within an attack and clears it for a new attack", async () => {
    const scenarioResultId = "123e4567-e89b-12d3-a456-426614174000";
    mockGetAttack.mockResolvedValue({
      attack_result_id: "ar-1",
      conversation_id: "conv-main",
      labels: {},
      related_conversation_ids: ["conv-456"],
    });
    const returnContext = { suiteExecutionId: "suite-1", suiteName: "Saved suite" };
    renderApp(`/attack/chat/ar-1?scenarioResultId=${scenarioResultId}`, returnContext);
    await waitFor(() =>
      expect(screen.getByTestId("conversation-id")).toHaveTextContent("conv-main")
    );

    fireEvent.click(screen.getByTestId("select-conversation"));
    expect(screen.getByTestId("route-location")).toHaveTextContent(
      `/attack/chat/ar-1/conversations/conv-456?scenarioResultId=${scenarioResultId}`
    );
    expect(screen.getByTestId("scenario-result-id")).toHaveTextContent(scenarioResultId);
    expect(screen.getByTestId("route-location"))
      .toHaveAttribute("data-navigation-state", JSON.stringify(returnContext));

    fireEvent.click(screen.getByRole("button", { name: "New attack", exact: true }));
    expect(screen.getByTestId("route-location")).toHaveTextContent("/attack/chat");
    expect(screen.getByTestId("scenario-result-id")).toHaveTextContent("none");
    expect(JSON.parse(screen.getByTestId("route-location").getAttribute("data-navigation-state") ?? "null"))
      .toEqual({ newAttackRequestId: expect.any(String) });
  });

  it("uses the conversation from a deep link when it belongs to the attack", async () => {
    mockGetAttack.mockResolvedValue({
      attack_result_id: "ar-1",
      conversation_id: "conv-main",
      labels: {},
      related_conversation_count: 700,
      selected_conversation_id: "conv-related",
      selected_conversation_valid: true,
      execution_read_only: true,
      last_response_message_piece_id: "last-response",
    });
    renderApp("/attack/chat/ar-1/conversations/conv-related");

    await waitFor(() =>
      expect(screen.getByTestId("active-conversation-id")).toHaveTextContent("conv-related")
    );
    expect(mockGetAttack).toHaveBeenCalledWith("ar-1", "conv-related");
    expect(screen.getByTestId("related-conversation-count")).toHaveTextContent("700");
    expect(screen.getByTestId("execution-read-only")).toHaveTextContent("true");
    expect(screen.getByTestId("last-response-id")).toHaveTextContent("last-response");
    expect(attacksApi.getAttack).not.toHaveBeenCalled();
  });

  it.each([
    ["shows it when it belongs to the attack", true, "conv-linked", "/attack/chat/ar-1/conversations/conv-linked"],
    ["returns to the attack when it doesn't", false, "conv-main", "/attack/chat/ar-1"],
  ])("checks a conversation of the open attack that a link opens in the app, and %s", async (
    _case: string, valid: boolean, shown: string, path: string,
  ) => {
    const attack = {
      attack_result_id: "ar-1", conversation_id: "conv-main", labels: {}, related_conversation_count: 1,
      selected_conversation_id: "conv-main", selected_conversation_valid: true,
    };
    mockGetAttack
      .mockResolvedValueOnce(attack)
      .mockResolvedValueOnce({ ...attack, selected_conversation_id: "conv-linked", selected_conversation_valid: valid });
    renderApp("/attack/chat/ar-1");
    await waitFor(() => expect(screen.getByTestId("active-conversation-id")).toHaveTextContent("conv-main"));

    fireEvent.click(screen.getByRole("button", { name: "Open a reply's conversation link" }));

    await waitFor(() => expect(mockGetAttack).toHaveBeenLastCalledWith("ar-1", "conv-linked"));
    await waitFor(() => expect(screen.getByTestId("route-location")).toHaveTextContent(new RegExp(`^${path}$`)));
    expect(screen.getByTestId("active-conversation-id")).toHaveTextContent(shown);
  });

  it("falls back to the main conversation when the deep-linked conversation is unknown", async () => {
    mockGetAttack.mockResolvedValue({
      attack_result_id: "ar-1",
      conversation_id: "conv-main",
      labels: {},
      related_conversation_count: 1,
      selected_conversation_id: "bogus",
      selected_conversation_valid: false,
    });
    renderApp("/attack/chat/ar-1/conversations/bogus");

    // The unknown conversation segment is stripped and we fall back to main.
    await waitFor(() =>
      expect(screen.getByTestId("active-conversation-id")).toHaveTextContent("conv-main")
    );
  });

  it.each(["preparation", "adversarial"])("does not activate a %s conversation from a deep link", async (kind: string) => {
    mockGetAttack.mockResolvedValue({
      attack_result_id: "ar-1",
      conversation_id: "conv-main",
      labels: {},
      related_conversation_count: 0,
      selected_conversation_id: `conv-${kind}`,
      selected_conversation_valid: false,
    });
    renderApp(`/attack/chat/ar-1/conversations/conv-${kind}`);

    await waitFor(() =>
      expect(screen.getByTestId("active-conversation-id")).toHaveTextContent("conv-main")
    );
    expect(mockGetAttack).toHaveBeenCalledWith("ar-1", `conv-${kind}`);
    expect(attacksApi.getAttack).not.toHaveBeenCalled();
  });

  it("retains validated provenance while canonicalizing an unknown conversation route", async () => {
    const scenarioResultId = "123e4567-e89b-12d3-a456-426614174000";
    mockGetAttack.mockResolvedValue({
      attack_result_id: "ar-1",
      conversation_id: "conv-main",
      labels: {},
      related_conversation_ids: [],
      related_conversation_count: 0,
      selected_conversation_id: "bogus",
      selected_conversation_valid: false,
    });
    const returnContext = { fromScenarioHistory: true, scenarioHistorySearch: "?status=COMPLETED" };
    renderApp(`/attack/chat/ar-1/conversations/bogus?scenarioResultId=${scenarioResultId}`, returnContext);

    await waitFor(() =>
      expect(screen.getByTestId("route-location")).toHaveTextContent(
        `/attack/chat/ar-1?scenarioResultId=${scenarioResultId}`
      )
    );
    expect(screen.getByTestId("scenario-result-id")).toHaveTextContent(scenarioResultId);
    expect(screen.getByTestId("route-location"))
      .toHaveAttribute("data-navigation-state", JSON.stringify(returnContext));
  });

  it("hydrates history filters from the URL query string", async () => {
    renderApp("/attack/history?outcome=success&operator=alice&attackType=PromptSendingAttack&converter=Base64Converter");

    const filters = JSON.parse(
      (await screen.findByTestId("history-filters")).textContent ?? "{}"
    );
    expect(filters.outcome).toBe("success");
    expect(filters.operator).toEqual(["alice"]);
    expect(filters).not.toHaveProperty("attackTypes");
    expect(filters).not.toHaveProperty("converter");
  });

  it("writes filter changes into the URL", async () => {
    const user = userEvent.setup();
    renderApp("/attack/history");

    expect(
      JSON.parse((await screen.findByTestId("history-filters")).textContent ?? "{}").outcome
    ).toBe("");

    await user.click(screen.getByTestId("set-outcome-filter"));

    // The change flows out to the URL and back into the derived filters prop.
    expect(
      JSON.parse(screen.getByTestId("history-filters").textContent ?? "{}").outcome
    ).toBe("success");
  });

  it("restores history filters when returning via the feature tab", async () => {
    renderApp("/attack/history?outcome=success");

    expect(
      JSON.parse((await screen.findByTestId("history-filters")).textContent ?? "{}").outcome
    ).toBe("success");

    fireEvent.click(screen.getByTestId("nav-config"));
    expect(await screen.findByTestId("target-config")).toBeInTheDocument();

    fireEvent.click(screen.getByTestId("nav-chat"));
    fireEvent.click(await screen.findByRole("tab", { name: "History" }));
    expect(
      JSON.parse((await screen.findByTestId("history-filters")).textContent ?? "{}").outcome
    ).toBe("success");
  });

  it("restores the exact registered target from a direct attack URL across registry pages", async () => {
    const nearDuplicate = makeTarget({
      target_registry_name: "near-duplicate",
      target_type: "OpenAIChatTarget",
      endpoint: "https://example.test",
      model_name: "gpt-test",
      identifier_hash: "persisted-full-hash-near",
    });
    const exactTarget = makeTarget({
      target_registry_name: "exact-target",
      target_type: "OpenAIChatTarget",
      endpoint: "https://example.test",
      model_name: "gpt-test",
      identifier_hash: "persisted-full-hash",
    });
    mockGetAttack.mockResolvedValue({
      attack_result_id: "ar-direct",
      conversation_id: "conv-direct",
      labels: {},
      related_conversation_ids: [],
      target: {
        target_type: "OpenAIChatTarget",
        endpoint: "https://example.test",
        model_name: "gpt-test",
        identifier_hash: "persisted-full-hash",
      },
    });
    mockListTargets
      .mockResolvedValueOnce({
        items: [nearDuplicate],
        pagination: { limit: 200, has_more: true, next_cursor: "page-2" },
      })
      .mockResolvedValueOnce({
        items: [exactTarget],
        pagination: { limit: 200, has_more: false, next_cursor: null },
      });

    renderApp("/attack/chat/ar-direct");

    await waitFor(() =>
      expect(screen.getByTestId("active-target-name")).toHaveTextContent("exact-target")
    );
    expect(screen.getByTestId("target-resolution-status")).toHaveTextContent("resolved");
    expect(mockListTargets).toHaveBeenNthCalledWith(1, 200, undefined);
    expect(mockListTargets).toHaveBeenNthCalledWith(2, 200, "page-2");
  });

  it("restores a named target directly after validating its full hash", async () => {
    const exactTarget = makeTarget({
      target_registry_name: "persisted-alias",
      identifier_hash: "persisted-alias-hash",
    });
    mockGetAttack.mockResolvedValue({
      attack_result_id: "ar-named",
      conversation_id: "conv-named",
      labels: {},
      related_conversation_ids: [],
      target: {
        target_type: "OpenAIChatTarget",
        target_registry_name: "persisted-alias",
        identifier_hash: "persisted-alias-hash",
      },
    });
    mockGetTarget.mockResolvedValue(exactTarget);

    renderApp("/attack/chat/ar-named");

    await waitFor(() =>
      expect(screen.getByTestId("active-target-name")).toHaveTextContent("persisted-alias")
    );
    expect(screen.getByTestId("target-resolution-status")).toHaveTextContent("resolved");
    expect(mockGetTarget).toHaveBeenCalledWith("persisted-alias");
    expect(mockListTargets).not.toHaveBeenCalled();
  });

  it("falls back to full-hash resolution when a persisted alias points to a different target", async () => {
    const staleAliasTarget = makeTarget({
      target_registry_name: "reused-alias",
      identifier_hash: "different-hash",
    });
    const renamedTarget = makeTarget({
      target_registry_name: "renamed-target",
      identifier_hash: "original-hash",
    });
    mockGetAttack.mockResolvedValue({
      attack_result_id: "ar-reused-alias",
      conversation_id: "conv-reused-alias",
      labels: {},
      related_conversation_ids: [],
      target: {
        target_type: "OpenAIChatTarget",
        target_registry_name: "reused-alias",
        identifier_hash: "original-hash",
      },
    });
    mockGetTarget.mockResolvedValue(staleAliasTarget);
    mockListTargets.mockResolvedValue({
      items: [staleAliasTarget, renamedTarget],
      pagination: { limit: 200, has_more: false, next_cursor: null },
    });

    renderApp("/attack/chat/ar-reused-alias");

    await waitFor(() =>
      expect(screen.getByTestId("active-target-name")).toHaveTextContent("renamed-target")
    );
    expect(mockGetTarget).toHaveBeenCalledWith("reused-alias");
    expect(mockListTargets).toHaveBeenCalledWith(200, undefined);
  });

  it("falls back to full-hash resolution when a persisted alias was removed", async () => {
    const renamedTarget = makeTarget({
      target_registry_name: "renamed-target",
      identifier_hash: "original-hash",
    });
    mockGetAttack.mockResolvedValue({
      attack_result_id: "ar-removed-alias",
      conversation_id: "conv-removed-alias",
      labels: {},
      related_conversation_ids: [],
      target: {
        target_type: "OpenAIChatTarget",
        target_registry_name: "removed-alias",
        identifier_hash: "original-hash",
      },
    });
    mockListTargets.mockResolvedValue({
      items: [renamedTarget],
      pagination: { limit: 200, has_more: false, next_cursor: null },
    });

    renderApp("/attack/chat/ar-removed-alias");

    await waitFor(() =>
      expect(screen.getByTestId("active-target-name")).toHaveTextContent("renamed-target")
    );
    expect(mockGetTarget).toHaveBeenCalledWith("removed-alias");
    expect(mockListTargets).toHaveBeenCalledWith(200, undefined);
  });

  it("falls back when a reserved alias returns a non-target response", async () => {
    const exactTarget = makeTarget({
      target_registry_name: "catalog",
      identifier_hash: "catalog-target-hash",
    });
    mockGetAttack.mockResolvedValue({
      attack_result_id: "ar-catalog-alias",
      conversation_id: "conv-catalog-alias",
      labels: {},
      related_conversation_ids: [],
      target: {
        target_type: "OpenAIChatTarget",
        target_registry_name: "catalog",
        identifier_hash: "catalog-target-hash",
      },
    });
    mockGetTarget.mockResolvedValue({ items: [] });
    mockListTargets.mockResolvedValue({
      items: [exactTarget],
      pagination: { limit: 200, has_more: false, next_cursor: null },
    });

    renderApp("/attack/chat/ar-catalog-alias");

    await waitFor(() =>
      expect(screen.getByTestId("active-target-name")).toHaveTextContent("catalog")
    );
    expect(mockGetTarget).toHaveBeenCalledWith("catalog");
    expect(mockListTargets).toHaveBeenCalledWith(200, undefined);
  });

  it("retries named-target registry failures without masking them with a list fallback", async () => {
    const exactTarget = makeTarget({
      target_registry_name: "persisted-alias",
      identifier_hash: "persisted-alias-hash",
    });
    mockGetAttack.mockResolvedValue({
      attack_result_id: "ar-named-error",
      conversation_id: "conv-named-error",
      labels: {},
      related_conversation_ids: [],
      target: {
        target_type: "OpenAIChatTarget",
        target_registry_name: "persisted-alias",
        identifier_hash: "persisted-alias-hash",
      },
    });
    mockGetTarget
      .mockRejectedValueOnce({ isAxiosError: true, response: { status: 500 } })
      .mockResolvedValueOnce(exactTarget);
    const user = userEvent.setup();

    renderApp("/attack/chat/ar-named-error");

    await waitFor(() =>
      expect(screen.getByTestId("target-resolution-status")).toHaveTextContent("error")
    );
    expect(screen.getByTestId("active-target-name")).toHaveTextContent("none");
    expect(mockListTargets).not.toHaveBeenCalled();

    await user.click(screen.getByTestId("retry-target-resolution"));

    await waitFor(() =>
      expect(screen.getByTestId("active-target-name")).toHaveTextContent("persisted-alias")
    );
    expect(mockGetTarget).toHaveBeenCalledTimes(2);
    expect(mockListTargets).not.toHaveBeenCalled();
  });

  it("fails closed when registry pagination does not advance", async () => {
    mockGetAttack.mockResolvedValue({
      attack_result_id: "ar-stalled-pagination",
      conversation_id: "conv-stalled-pagination",
      labels: {},
      related_conversation_ids: [],
      target: {
        target_type: "OpenAIChatTarget",
        identifier_hash: "pagination-hash",
      },
    });
    mockListTargets
      .mockResolvedValueOnce({
        items: [],
        pagination: { limit: 200, has_more: true, next_cursor: "same-cursor" },
      })
      .mockResolvedValueOnce({
        items: [],
        pagination: { limit: 200, has_more: true, next_cursor: "same-cursor" },
      });

    renderApp("/attack/chat/ar-stalled-pagination");

    await waitFor(() =>
      expect(screen.getByTestId("target-resolution-status")).toHaveTextContent("error")
    );
    expect(screen.getByTestId("active-target-name")).toHaveTextContent("none");
  });

  it("restores the target again after an app remount", async () => {
    const exactTarget = makeTarget({
      target_registry_name: "remounted-target",
      identifier_hash: "remount-hash",
    });
    mockGetAttack.mockResolvedValue({
      attack_result_id: "ar-remount",
      conversation_id: "conv-remount",
      labels: {},
      related_conversation_ids: [],
      target: {
        target_type: "OpenAIChatTarget",
        identifier_hash: "remount-hash",
      },
    });
    mockListTargets.mockResolvedValue({
      items: [exactTarget],
      pagination: { limit: 200, has_more: false, next_cursor: null },
    });

    const firstRender = renderApp("/attack/chat/ar-remount");
    await waitFor(() =>
      expect(screen.getByTestId("active-target-name")).toHaveTextContent("remounted-target")
    );
    firstRender.unmount();

    renderApp("/attack/chat/ar-remount");
    await waitFor(() =>
      expect(screen.getByTestId("active-target-name")).toHaveTextContent("remounted-target")
    );
    expect(mockListTargets).toHaveBeenCalledTimes(2);
  });

  it("revokes a restored target when it is removed before remount", async () => {
    const exactTarget = makeTarget({
      target_registry_name: "removed-target",
      identifier_hash: "removed-hash",
    });
    mockGetAttack.mockResolvedValue({
      attack_result_id: "ar-removed",
      conversation_id: "conv-removed",
      labels: {},
      related_conversation_ids: [],
      target: {
        target_type: "OpenAIChatTarget",
        identifier_hash: "removed-hash",
      },
    });
    mockListTargets
      .mockResolvedValueOnce({
        items: [exactTarget],
        pagination: { limit: 200, has_more: false, next_cursor: null },
      })
      .mockResolvedValueOnce({
        items: [],
        pagination: { limit: 200, has_more: false, next_cursor: null },
      });

    const firstRender = renderApp("/attack/chat/ar-removed");
    await waitFor(() =>
      expect(screen.getByTestId("active-target-name")).toHaveTextContent("removed-target")
    );
    firstRender.unmount();

    renderApp("/attack/chat/ar-removed");
    await waitFor(() =>
      expect(screen.getByTestId("target-resolution-status")).toHaveTextContent("unavailable")
    );
    expect(screen.getByTestId("active-target-name")).toHaveTextContent("none");
  });

  it("revalidates a previously resolved target when revisiting the same attack", async () => {
    const exactTarget = makeTarget({
      target_registry_name: "revisited-target",
      identifier_hash: "revisited-hash",
    });
    let resolveRevisitAttack: (value: unknown) => void = () => {};
    let resolveRevisit: (value: unknown) => void = () => {};
    const attack = {
      attack_result_id: "ar-attack-1",
      conversation_id: "conv-revisited",
      labels: {},
      related_conversation_ids: [],
      target: {
        target_type: "OpenAIChatTarget",
        identifier_hash: "revisited-hash",
      },
    };
    mockGetAttack
      .mockResolvedValueOnce(attack)
      .mockImplementationOnce(
        () => new Promise((resolve) => {
          resolveRevisitAttack = resolve;
        })
      );
    mockListTargets
      .mockResolvedValueOnce({
        items: [exactTarget],
        pagination: { limit: 200, has_more: false, next_cursor: null },
      })
      .mockImplementationOnce(
        () => new Promise((resolve) => {
          resolveRevisit = resolve;
        })
      );
    const user = userEvent.setup();
    renderApp("/attack/chat/ar-attack-1");

    await waitFor(() =>
      expect(screen.getByTestId("active-target-name")).toHaveTextContent("revisited-target")
    );
    await user.click(screen.getByTestId("nav-history"));
    await user.click(await screen.findByTestId("open-attack"));

    await waitFor(() =>
      expect(screen.getByTestId("attack-result-id")).toHaveTextContent("none")
    );
    expect(screen.getByTestId("active-target-name")).toHaveTextContent("none");

    resolveRevisitAttack(attack);
    await waitFor(() =>
      expect(screen.getByTestId("target-resolution-status")).toHaveTextContent("loading")
    );
    expect(screen.getByTestId("active-target-name")).toHaveTextContent("none");

    resolveRevisit({
      items: [exactTarget],
      pagination: { limit: 200, has_more: false, next_cursor: null },
    });
    await waitFor(() =>
      expect(screen.getByTestId("active-target-name")).toHaveTextContent("revisited-target")
    );
  });

  it("keeps a near-duplicate target read-only when its full hash differs", async () => {
    mockGetAttack.mockResolvedValue({
      attack_result_id: "ar-near",
      conversation_id: "conv-near",
      labels: {},
      related_conversation_ids: [],
      target: {
        target_type: "OpenAIChatTarget",
        endpoint: "https://example.test",
        model_name: "gpt-test",
        identifier_hash: "required-full-hash",
      },
    });
    mockListTargets.mockResolvedValue({
      items: [
        makeTarget({
          target_registry_name: "near-target",
          target_type: "OpenAIChatTarget",
          endpoint: "https://example.test",
          model_name: "gpt-test",
          identifier_hash: "different-full-hash",
        }),
      ],
      pagination: { limit: 200, has_more: false, next_cursor: null },
    });

    renderApp("/attack/chat/ar-near");

    await waitFor(() =>
      expect(screen.getByTestId("target-resolution-status")).toHaveTextContent("unavailable")
    );
    expect(screen.getByTestId("active-target-name")).toHaveTextContent("none");
  });

  it("keeps duplicate exact target identities read-only as ambiguous", async () => {
    mockGetAttack.mockResolvedValue({
      attack_result_id: "ar-ambiguous",
      conversation_id: "conv-ambiguous",
      labels: {},
      related_conversation_ids: [],
      target: {
        target_type: "OpenAIChatTarget",
        identifier_hash: "duplicate-hash",
      },
    });
    mockListTargets.mockResolvedValue({
      items: [
        makeTarget({
          target_registry_name: "duplicate-a",
          identifier_hash: "duplicate-hash",
        }),
        makeTarget({
          target_registry_name: "duplicate-b",
          identifier_hash: "duplicate-hash",
        }),
      ],
      pagination: { limit: 200, has_more: false, next_cursor: null },
    });

    renderApp("/attack/chat/ar-ambiguous");

    await waitFor(() =>
      expect(screen.getByTestId("target-resolution-status")).toHaveTextContent("ambiguous")
    );
    expect(screen.getByTestId("active-target-name")).toHaveTextContent("none");
  });

  it("selects the history target instead of the objective default and preserves that default", async () => {
    const historyTarget = makeTarget({
      target_registry_name: "history-target",
      identifier_hash: "other-target-hash",
    });
    mockListTargets.mockResolvedValue({
      items: [historyTarget],
      pagination: { limit: 200, has_more: false },
    });
    mockGetAttack.mockResolvedValue({
      attack_result_id: "ar-other-target",
      conversation_id: "conv-other-target",
      labels: {},
      related_conversation_ids: [],
      target: {
        target_type: "OpenAIChatTarget",
        identifier_hash: "other-target-hash",
      },
    });
    const user = userEvent.setup();
    renderApp();

    await user.click(screen.getByTestId("nav-config"));
    await user.click(await screen.findByTestId("set-target"));
    await user.click(screen.getByTestId("nav-history"));
    await user.click(await screen.findByTestId("open-attack"));

    await waitFor(() =>
      expect(screen.getByTestId("target-resolution-status")).toHaveTextContent("resolved")
    );
    expect(screen.getByTestId("active-target-name")).toHaveTextContent("history-target");
    await user.click(screen.getByRole("button", { name: "New attack", exact: true }));
    expect(screen.getByTestId("active-target-name")).toHaveTextContent("test_target");
    await user.click(screen.getByTestId("nav-config"));
    expect(screen.getByTestId("active-target-name")).toHaveTextContent("test_target");
  });

  it("hash-validates an explicitly selected matching target against the registry", async () => {
    const selectedTarget = makeTarget({
      target_registry_name: "test_target",
      target_type: "OpenAIChatTarget",
      identifier_hash: "test-target-hash",
    });
    mockGetAttack.mockResolvedValue({
      attack_result_id: "ar-same-target",
      conversation_id: "conv-same-target",
      labels: {},
      related_conversation_ids: [],
      target: {
        target_type: "OpenAIChatTarget",
        identifier_hash: "test-target-hash",
      },
    });
    mockListTargets.mockResolvedValue({
      items: [selectedTarget],
      pagination: { limit: 200, has_more: false, next_cursor: null },
    });
    const user = userEvent.setup();
    renderApp();

    await user.click(screen.getByTestId("nav-config"));
    await user.click(await screen.findByTestId("set-target"));
    await user.click(screen.getByTestId("nav-history"));
    await user.click(await screen.findByTestId("open-attack"));

    await waitFor(() =>
      expect(screen.getByTestId("target-resolution-status")).toHaveTextContent("resolved")
    );
    expect(await screen.findByTestId("active-target-name")).toHaveTextContent("test_target");
    expect(mockListTargets).toHaveBeenCalledWith(200, undefined);
  });

  it("selects the persisted alias rather than a default with the same hash", async () => {
    const persistedAliasTarget = makeTarget({
      target_registry_name: "persisted-alias",
      target_type: "OpenAIChatTarget",
      identifier_hash: "test-target-hash",
    });
    mockGetAttack.mockResolvedValue({
      attack_result_id: "ar-same-identity",
      conversation_id: "conv-same-identity",
      labels: {},
      related_conversation_ids: [],
      target: {
        target_type: "OpenAIChatTarget",
        target_registry_name: "persisted-alias",
        identifier_hash: "test-target-hash",
      },
    });
    mockGetTarget.mockResolvedValue(persistedAliasTarget);
    const user = userEvent.setup();
    renderApp();

    await user.click(screen.getByTestId("nav-config"));
    await user.click(await screen.findByTestId("set-target"));
    await user.click(screen.getByTestId("nav-history"));
    await user.click(await screen.findByTestId("open-attack"));

    await waitFor(() =>
      expect(screen.getByTestId("target-resolution-status")).toHaveTextContent("resolved")
    );
    expect(screen.getByTestId("active-target-name")).toHaveTextContent("persisted-alias");
    expect(mockGetTarget).toHaveBeenCalledWith("persisted-alias");
    expect(mockListTargets).not.toHaveBeenCalled();
  });

  it.each([401, 500])(
    "keeps the attack read-only after a registry %s and resolves it on retry",
    async (status: number) => {
      const exactTarget = makeTarget({
        target_registry_name: "retry-target",
        identifier_hash: "retry-hash",
      });
      mockGetAttack.mockResolvedValue({
        attack_result_id: "ar-retry",
        conversation_id: "conv-retry",
        labels: {},
        related_conversation_ids: [],
        target: {
          target_type: "OpenAIChatTarget",
          identifier_hash: "retry-hash",
        },
      });
      mockListTargets
        .mockRejectedValueOnce({ isAxiosError: true, response: { status } })
        .mockResolvedValueOnce({
          items: [exactTarget],
          pagination: { limit: 200, has_more: false, next_cursor: null },
        });
      const user = userEvent.setup();
      renderApp("/attack/chat/ar-retry");

      await waitFor(() =>
        expect(screen.getByTestId("target-resolution-status")).toHaveTextContent("error")
      );
      expect(screen.getByTestId("active-target-name")).toHaveTextContent("none");

      await user.click(screen.getByTestId("retry-target-resolution"));

      await waitFor(() =>
        expect(screen.getByTestId("active-target-name")).toHaveTextContent("retry-target")
      );
      expect(screen.getByTestId("target-resolution-status")).toHaveTextContent("resolved");
    }
  );

  it("ignores a stale target registry response after navigating to another attack", async () => {
    let resolveFirstRegistryPage: (value: unknown) => void = () => {};
    mockGetAttack.mockImplementation(async (attackId: string) => ({
      attack_result_id: attackId,
      conversation_id: `conv-${attackId}`,
      labels: {},
      related_conversation_ids: [],
      target: {
        target_type: "OpenAIChatTarget",
        identifier_hash: `${attackId}-hash`,
      },
    }));
    mockListTargets
      .mockImplementationOnce(
        () => new Promise((resolve) => {
          resolveFirstRegistryPage = resolve;
        })
      )
      .mockResolvedValueOnce({
        items: [
          makeTarget({
            target_registry_name: "attack-2-target",
            identifier_hash: "ar-attack-2-hash",
          }),
        ],
        pagination: { limit: 200, has_more: false, next_cursor: null },
      });
    const user = userEvent.setup();
    renderApp("/attack/history");

    await user.click(await screen.findByTestId("open-attack"));
    await waitFor(() =>
      expect(screen.getByTestId("target-resolution-status")).toHaveTextContent("loading")
    );
    await user.click(screen.getByTestId("nav-history"));
    await user.click(screen.getByTestId("open-attack-2"));
    await waitFor(() =>
      expect(screen.getByTestId("active-target-name")).toHaveTextContent("attack-2-target")
    );

    resolveFirstRegistryPage({
      items: [
        makeTarget({
          target_registry_name: "stale-attack-1-target",
          identifier_hash: "ar-attack-1-hash",
        }),
      ],
      pagination: { limit: 200, has_more: false, next_cursor: null },
    });

    await waitFor(() =>
      expect(screen.getByTestId("active-target-name")).toHaveTextContent("attack-2-target")
    );
  });

  it("keeps legacy attacks without complete target metadata read-only", async () => {
    mockGetAttack.mockResolvedValue({
      attack_result_id: "ar-legacy",
      conversation_id: "conv-legacy",
      labels: {},
      related_conversation_ids: [],
      target: null,
    });

    renderApp("/attack/chat/ar-legacy");

    await waitFor(() =>
      expect(screen.getByTestId("target-resolution-status")).toHaveTextContent("legacy")
    );
    expect(screen.getByTestId("active-target-name")).toHaveTextContent("none");
    expect(mockListTargets).not.toHaveBeenCalled();
  });

  it("preserves unsaved chat draft across navigation to datasets and back", async () => {
    const user = userEvent.setup();
    renderApp("/attack/chat");

    await waitFor(() => expect(screen.getByTestId("chat-window")).toBeInTheDocument());
    expect(screen.getByTestId("preserved-draft-text")).toHaveTextContent("none");

    // Simulate preserving a draft in unsaved chat
    await user.click(screen.getByTestId("preserve-draft"));
    expect(screen.getByTestId("preserved-draft-text")).toHaveTextContent("preserved prompt draft");

    // Navigate to Datasets via sidebar button
    await user.click(screen.getByTestId("nav-datasets"));
    await waitFor(() => expect(screen.getByTestId("dataset-catalog")).toBeInTheDocument());

    // Navigate back to Chat via sidebar button
    await user.click(screen.getByTestId("nav-chat"));
    await waitFor(() => expect(screen.getByTestId("chat-window")).toBeInTheDocument());

    // Draft and route are preserved
    expect(screen.getByTestId("preserved-draft-text")).toHaveTextContent("preserved prompt draft");
    expect(screen.getByTestId("attack-result-id")).toHaveTextContent("none");
  });

  it("preserves attack conversation origin and restores datasets filter location when navigating between chat and datasets", async () => {
    mockGetAttack.mockResolvedValue({
      attack_result_id: "ar-nav-1",
      conversation_id: "conv-nav-1",
      labels: {},
      related_conversation_ids: [],
      target: null,
    });

    const user = userEvent.setup();
    renderApp("/attack/chat/ar-nav-1/conversations/conv-nav-1");

    await waitFor(() => expect(screen.getByTestId("chat-window")).toBeInTheDocument());
    expect(screen.getByTestId("route-location")).toHaveTextContent("/attack/chat/ar-nav-1/conversations/conv-nav-1");

    // Preserve draft from persisted attack conversation
    await user.click(screen.getByTestId("preserve-draft"));
    expect(screen.getByTestId("preserved-draft-text")).toHaveTextContent("preserved prompt draft");

    // Navigate to Datasets
    await user.click(screen.getByTestId("nav-datasets"));
    await waitFor(() => expect(screen.getByTestId("dataset-catalog")).toBeInTheDocument());

    // Apply a dataset filter (modifies datasets location)
    await user.click(screen.getByTestId("dataset-set-filter"));
    await waitFor(() =>
      expect(screen.getByTestId("dataset-location")).toHaveTextContent("/datasets?filter=harmful")
    );

    // Navigate back to Chat - should return to originating attack conversation
    await user.click(screen.getByTestId("nav-chat"));
    await waitFor(() => expect(screen.getByTestId("chat-window")).toBeInTheDocument());
    expect(screen.getByTestId("route-location")).toHaveTextContent("/attack/chat/ar-nav-1/conversations/conv-nav-1");

    // Navigate back to Datasets - should restore exact filtered location and state
    await user.click(screen.getByTestId("nav-datasets"));
    await waitFor(() => expect(screen.getByTestId("dataset-catalog")).toBeInTheDocument());
    expect(screen.getByTestId("dataset-location")).toHaveTextContent("/datasets?filter=harmful");
    expect(JSON.parse(screen.getByTestId("dataset-state").textContent ?? '{}')).toEqual(expect.objectContaining({
      catalogPath: "/datasets?filter=harmful", cursors: ["cur-1"],
      chatOrigin: expect.objectContaining({
        path: "/attack/chat/ar-nav-1/conversations/conv-nav-1", attackId: "ar-nav-1", conversationId: "conv-nav-1",
      }),
    }));
  });

  it("clearing draft text stays cleared after another round trip to datasets", async () => {
    const user = userEvent.setup();
    renderApp("/attack/chat");

    await waitFor(() => expect(screen.getByTestId("chat-window")).toBeInTheDocument());
    expect(screen.getByTestId("preserved-draft-text")).toHaveTextContent("none");

    // 1. User types prompt and preserves draft
    await user.click(screen.getByTestId("preserve-draft"));
    expect(screen.getByTestId("preserved-draft-text")).toHaveTextContent("preserved prompt draft");

    // 2. User visits Datasets
    await user.click(screen.getByTestId("nav-datasets"));
    await waitFor(() => expect(screen.getByTestId("dataset-catalog")).toBeInTheDocument());

    // 3. User returns to Chat: draft is restored and consumed
    await user.click(screen.getByTestId("nav-chat"));
    await waitFor(() => expect(screen.getByTestId("chat-window")).toBeInTheDocument());
    expect(screen.getByTestId("preserved-draft-text")).toHaveTextContent("preserved prompt draft");

    // 4. User clears all prompt text
    await user.click(screen.getByTestId("clear-draft"));
    expect(screen.getByTestId("preserved-draft-text")).toHaveTextContent("none");

    // 5. User visits Datasets again
    await user.click(screen.getByTestId("nav-datasets"));
    await waitFor(() => expect(screen.getByTestId("dataset-catalog")).toBeInTheDocument());

    // 6. User returns to Chat again: cleared prompt must NOT resurrect the old deleted text
    await user.click(screen.getByTestId("nav-chat"));
    await waitFor(() => expect(screen.getByTestId("chat-window")).toBeInTheDocument());
    expect(screen.getByTestId("preserved-draft-text")).toHaveTextContent("none");
  });
});
