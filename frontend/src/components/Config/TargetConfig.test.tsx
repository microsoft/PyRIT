import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { FluentProvider, webLightTheme } from "@fluentui/react-components";
import { UserPreferencesProvider } from "@/hooks/useUserPreferences";
import { useTargetCapabilityDetection } from "@/hooks/useTargetCapabilityDetection";
import { makeTarget } from "@/test-utils/targetFixtures";
import TargetConfigView from "./TargetConfig";
import { advanceAutoRefresh, installAutoRefreshTimers } from "@/test-utils/autoRefresh";
import { targetsApi } from "../../services/api";
import type { TargetInstance, TargetListResponse } from "../../types";

installAutoRefreshTimers();
jest.mock("../../services/api", () => ({
  targetsApi: {
    listTargets: jest.fn(),
    getTarget: jest.fn(),
    deleteTarget: jest.fn(),
    createTarget: jest.fn(),
    detectCapabilities: jest.fn(),
  },
}));

let mockRuntimeGeneration = "generation-1";

function TargetConfig(props: Omit<React.ComponentProps<typeof TargetConfigView>, "detection">) {
  const detection = useTargetCapabilityDetection({ generation: mockRuntimeGeneration });
  return <TargetConfigView {...props} detection={detection} />;
}

jest.mock("@/hooks/useRuntime", () => ({
  useRuntime: () => ({ generation: mockRuntimeGeneration, ready: true, state: "ready" }),
}));

jest.mock("./CreateTargetDialog", () => {
  const MockDialog = ({
    open,
    onClose,
    job,
  }: {
    open: boolean;
    onClose: () => void;
    job: { kind: "create"; onCreated: () => void } | { kind: "saved"; name: string; onSaved: () => void };
  }) => {
    if (!open) return null;
    if (job.kind === "saved") {
      return (
        <div role="dialog" aria-label={`Edit target '${job.name}'`}>
          <button onClick={onClose}>Cancel</button>
          <button onClick={job.onSaved}>Save Changes</button>
        </div>
      );
    }
    return (
      <div data-testid="create-dialog">
        <button onClick={onClose} data-testid="dialog-close">
          Cancel
        </button>
        <button onClick={job.onCreated} data-testid="dialog-create">
          Create
        </button>
      </div>
    );
  };
  MockDialog.displayName = "MockCreateTargetDialog";
  return {
    __esModule: true,
    default: MockDialog,
  };
});

const mockedTargetsApi = targetsApi as jest.Mocked<typeof targetsApi>;

const TestWrapper: React.FC<{ children: React.ReactNode }> = ({
  children,
}) => (
  <UserPreferencesProvider accountKey="local">
    <FluentProvider theme={webLightTheme}>{children}</FluentProvider>
  </UserPreferencesProvider>
);

const sampleTargets: TargetInstance[] = [
  makeTarget({
    target_registry_name: "openai_chat_gpt4",
    target_type: "OpenAIChatTarget",
    endpoint: "https://api.openai.com",
    model_name: "gpt-4",
    capabilities: {
      supports_multi_turn: true,
      supports_system_prompt: true,
      supports_json_output: false,
      supports_json_schema: false,
      supported_input_modalities: ["text"],
      supported_output_modalities: ["text"],
    },
  }),
  makeTarget({
    target_registry_name: "openai_image_dalle",
    target_type: "OpenAIImageTarget",
    endpoint: "https://api.openai.com",
    model_name: "dall-e-3",
  }),
];

describe("TargetConfig", () => {
  const defaultProps = {
    defaultAdversarialTarget: null as TargetInstance | null,
    onSetDefaultAdversarialTarget: jest.fn(),
  };

  beforeEach(() => {
    jest.clearAllMocks();
    window.localStorage.clear();
    mockRuntimeGeneration = "generation-1";
  });

  it.each(["fails", "omits"] as const)("should retain saved capabilities when the next batch %s the target", async (outcome) => {
    const user = userEvent.setup();
    const updated: TargetInstance = {
      ...sampleTargets[0],
      capabilities: { ...sampleTargets[0].capabilities, supports_multi_turn: false },
    };
    mockedTargetsApi.listTargets.mockResolvedValue({
      items: sampleTargets,
      pagination: { limit: 200, has_more: false },
    });
    mockedTargetsApi.detectCapabilities.mockReset();
    mockedTargetsApi.detectCapabilities.mockResolvedValueOnce(updated);
    if (outcome === "fails") {
      mockedTargetsApi.detectCapabilities.mockRejectedValueOnce(new Error("Provider unavailable; unchanged"));
    } else {
      mockedTargetsApi.detectCapabilities.mockResolvedValueOnce(sampleTargets[1]);
    }
    render(<TestWrapper><TargetConfig {...defaultProps} /></TestWrapper>);

    await user.click(await screen.findByRole("button", { name: "Auto-detect capabilities" }));
    await user.click(screen.getByRole("checkbox", { name: "Select all shown targets" }));
    await user.click(screen.getByRole("checkbox", { name: "Select openai_chat_gpt4" }));
    await user.click(screen.getByRole("button", { name: "Begin capability detection" }));
    expect(await screen.findByText("Saved")).toBeInTheDocument();
    const adversarialOptions = () => within(screen.getByRole("combobox", { name: "Default adversarial target" }));
    expect(adversarialOptions().queryByRole("option", { name: "openai_chat_gpt4 (gpt-4)" })).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Auto-detect capabilities" }));
    await user.click(screen.getByRole("checkbox", { name: "Select all shown targets" }));
    const nextName = outcome === "fails" ? "openai_chat_gpt4" : "openai_image_dalle";
    await user.click(screen.getByRole("checkbox", { name: `Select ${nextName}` }));
    await user.click(screen.getByRole("button", { name: "Begin capability detection" }));
    expect(await screen.findByText(outcome === "fails" ? "Failed" : "Saved")).toBeInTheDocument();
    expect(adversarialOptions().queryByRole("option", { name: "openai_chat_gpt4 (gpt-4)" })).not.toBeInTheDocument();
    expect(mockedTargetsApi.listTargets).toHaveBeenCalledTimes(1);
    expect(mockedTargetsApi.detectCapabilities).toHaveBeenCalledTimes(2);
  });

  it("should show saved capabilities immediately and use newer registry data on refresh", async () => {
    const user = userEvent.setup();
    const updated: TargetInstance = {
      ...sampleTargets[0],
      capabilities: { ...sampleTargets[0].capabilities, supports_multi_turn: false },
    };
    mockedTargetsApi.listTargets.mockResolvedValue({
      items: sampleTargets,
      pagination: { limit: 200, has_more: false },
    });

    mockedTargetsApi.detectCapabilities.mockResolvedValue(updated);
    const onTargetsLoaded = jest.fn();
    render(
      <TestWrapper>
        <TargetConfig
          {...defaultProps}
          onTargetsLoaded={onTargetsLoaded}
        />
      </TestWrapper>,
    );
    await user.click(await screen.findByRole("button", { name: "Auto-detect capabilities" }));
    expect(
      within(screen.getByRole("combobox", { name: "Default adversarial target" }))
        .getByRole("option", { name: "openai_chat_gpt4 (gpt-4)" }),
    ).toBeInTheDocument();
    await user.click(screen.getByRole("checkbox", { name: "Select all shown targets" }));
    await user.click(screen.getByRole("checkbox", { name: "Select openai_chat_gpt4" }));
    await user.click(screen.getByRole("button", { name: "Begin capability detection" }));
    expect(await screen.findByText("Saved")).toBeInTheDocument();
    expect(onTargetsLoaded).toHaveBeenCalledTimes(1);
    expect(
      within(screen.getByRole("combobox", { name: "Default adversarial target" }))
        .queryByRole("option", { name: "openai_chat_gpt4 (gpt-4)" }),
    ).not.toBeInTheDocument();
    expect(mockedTargetsApi.detectCapabilities).toHaveBeenCalledTimes(1);
    expect(mockedTargetsApi.listTargets).toHaveBeenCalledTimes(1);
    await advanceAutoRefresh();
    await waitFor(() => expect(
      within(screen.getByRole("combobox", { name: "Default adversarial target" }))
        .getByRole("option", { name: "openai_chat_gpt4 (gpt-4)" }),
    ).toBeInTheDocument());
    mockedTargetsApi.detectCapabilities.mockRejectedValueOnce(new Error("Provider unavailable; unchanged"));
    await user.click(screen.getByRole("button", { name: "Auto-detect capabilities" }));
    await user.click(screen.getByRole("checkbox", { name: "Select all shown targets" }));
    await user.click(screen.getByRole("checkbox", { name: "Select openai_chat_gpt4" }));
    await user.click(screen.getByRole("button", { name: "Begin capability detection" }));
    expect(await screen.findByText("Failed")).toBeInTheDocument();
    expect(
      within(screen.getByRole("combobox", { name: "Default adversarial target" }))
        .getByRole("option", { name: "openai_chat_gpt4 (gpt-4)" }),
    ).toBeInTheDocument();
  });

  it("should retain a detection completed during an older registry fetch", async () => {
    const user = userEvent.setup();
    const updated: TargetInstance = {
      ...sampleTargets[0],
      capabilities: { ...sampleTargets[0].capabilities, supports_multi_turn: false },
    };
    const registryResponse = { items: sampleTargets, pagination: { limit: 200, has_more: false } };
    let finishRefresh: (response: TargetListResponse) => void = () => {
      throw new Error("Refresh has not started");
    };
    mockedTargetsApi.listTargets.mockReset();
    mockedTargetsApi.listTargets.mockResolvedValueOnce(registryResponse)
      .mockImplementationOnce(() => new Promise((resolve) => { finishRefresh = resolve; }));
    mockedTargetsApi.detectCapabilities.mockReset();
    mockedTargetsApi.detectCapabilities.mockResolvedValueOnce(updated);
    render(<TestWrapper><TargetConfig {...defaultProps} /></TestWrapper>);
    await screen.findByText("openai_chat_gpt4");
    await advanceAutoRefresh();
    expect(mockedTargetsApi.listTargets).toHaveBeenCalledTimes(2);
    await user.click(screen.getByRole("button", { name: "Auto-detect capabilities" }));
    await user.click(screen.getByRole("checkbox", { name: "Select all shown targets" }));
    await user.click(screen.getByRole("checkbox", { name: "Select openai_chat_gpt4" }));
    await user.click(screen.getByRole("button", { name: "Begin capability detection" }));
    expect(await screen.findByText("Saved")).toBeInTheDocument();
    await act(async () => { finishRefresh(registryResponse); });
    expect(
      within(screen.getByRole("combobox", { name: "Default adversarial target" }))
        .queryByRole("option", { name: "openai_chat_gpt4 (gpt-4)" }),
    ).not.toBeInTheDocument();
  });

  it("should discard saved detection payloads after a runtime generation change", async () => {
    const user = userEvent.setup();
    const updated: TargetInstance = {
      ...sampleTargets[0],
      capabilities: { ...sampleTargets[0].capabilities, supports_multi_turn: false },
    };
    mockedTargetsApi.listTargets.mockResolvedValue({
      items: sampleTargets, pagination: { limit: 200, has_more: false },
    });
    mockedTargetsApi.detectCapabilities.mockReset();
    mockedTargetsApi.detectCapabilities.mockResolvedValueOnce(updated);
    const { rerender } = render(<TestWrapper><TargetConfig {...defaultProps} /></TestWrapper>);
    await user.click(await screen.findByRole("button", { name: "Auto-detect capabilities" }));
    await user.click(screen.getByRole("checkbox", { name: "Select all shown targets" }));
    await user.click(screen.getByRole("checkbox", { name: "Select openai_chat_gpt4" }));
    await user.click(screen.getByRole("button", { name: "Begin capability detection" }));
    expect(await screen.findByText("Saved")).toBeInTheDocument();
    mockRuntimeGeneration = "generation-2";
    rerender(<TestWrapper><TargetConfig {...defaultProps} /></TestWrapper>);
    await waitFor(() => expect(
      within(screen.getByRole("combobox", { name: "Default adversarial target" }))
        .getByRole("option", { name: "openai_chat_gpt4 (gpt-4)" }),
    ).toBeInTheDocument());
    mockedTargetsApi.detectCapabilities.mockRejectedValueOnce(new Error("Provider unavailable; unchanged"));
    await user.click(screen.getByRole("button", { name: "Auto-detect capabilities" }));
    await user.click(screen.getByRole("checkbox", { name: "Select all shown targets" }));
    await user.click(screen.getByRole("checkbox", { name: "Select openai_chat_gpt4" }));
    await user.click(screen.getByRole("button", { name: "Begin capability detection" }));
    expect(await screen.findByText("Failed")).toBeInTheDocument();
    expect(
      within(screen.getByRole("combobox", { name: "Default adversarial target" }))
        .getByRole("option", { name: "openai_chat_gpt4 (gpt-4)" }),
    ).toBeInTheDocument();
  });

  it("should show loading state initially", () => {
    mockedTargetsApi.listTargets.mockReturnValue(new Promise(() => {})); // never resolves

    render(
      <TestWrapper>
        <TargetConfig {...defaultProps} />
      </TestWrapper>
    );

    expect(
      screen.getByRole("heading", { level: 1, name: "Target Registry" })
    ).toBeInTheDocument();
    expect(screen.getByText("Loading targets...")).toBeInTheDocument();
  });

  it("should render target list after loading", async () => {
    mockedTargetsApi.listTargets.mockResolvedValue({
      items: sampleTargets,
      pagination: { limit: 200, has_more: false },
    });

    render(
      <TestWrapper>
        <TargetConfig {...defaultProps} />
      </TestWrapper>
    );

    await waitFor(() => {
      expect(screen.getAllByText("OpenAIChatTarget").length).toBeGreaterThanOrEqual(1);
      expect(screen.getAllByText("OpenAIImageTarget").length).toBeGreaterThanOrEqual(1);
    });
  });

  it("should omit SDK-only targets from the registry and default selector", async () => {
    const sdkTarget = makeTarget({
      target_registry_name: "sdk_demo", target_type: "TextTarget",
      capabilities: { supports_multi_turn: true },
    });
    const onTargetsLoaded = jest.fn();
    mockedTargetsApi.listTargets.mockResolvedValue({
      items: [sdkTarget, ...sampleTargets], pagination: { limit: 200, has_more: false },
    });
    render(<TestWrapper><TargetConfig {...defaultProps} onTargetsLoaded={onTargetsLoaded} /></TestWrapper>);
    expect(await screen.findByText("openai_chat_gpt4")).toBeInTheDocument();
    expect(screen.queryByText("sdk_demo")).not.toBeInTheDocument();
    expect(screen.queryByText("TextTarget")).not.toBeInTheDocument();
    expect(onTargetsLoaded).toHaveBeenCalledWith(sampleTargets);
  });

  it("should load every registry page before offering defaults", async () => {
    const user = userEvent.setup();
    mockedTargetsApi.listTargets
      .mockResolvedValueOnce({
        items: [sampleTargets[0]],
        pagination: { limit: 200, has_more: true, next_cursor: "second-page" },
      })
      .mockResolvedValueOnce({
        items: [sampleTargets[1]],
        pagination: { limit: 200, has_more: false },
      });
    render(<TestWrapper><TargetConfig {...defaultProps} /></TestWrapper>);
    expect(await screen.findByText("openai_image_dalle")).toBeInTheDocument();
    expect(mockedTargetsApi.listTargets).toHaveBeenCalledWith(200, "second-page");
    await user.selectOptions(screen.getByRole("combobox", { name: "Default adversarial target" }), sampleTargets[0].target_registry_name);
    expect(defaultProps.onSetDefaultAdversarialTarget).toHaveBeenCalledWith(sampleTargets[0]);
  });

  it("should show empty state when no targets", async () => {
    mockedTargetsApi.listTargets.mockResolvedValue({
      items: [],
      pagination: { limit: 200, has_more: false },
    });

    render(
      <TestWrapper>
        <TargetConfig {...defaultProps} />
      </TestWrapper>
    );

    await waitFor(() => {
      expect(screen.getByText("No Targets Configured")).toBeInTheDocument();
    });
    expect(screen.getByText("target", { selector: "code" })).toBeInTheDocument();
    expect(
      screen.getByText(/register available prompt targets automatically/i)
    ).toBeInTheDocument();
    expect(
      screen.queryByText("airt", { selector: "code" })
    ).not.toBeInTheDocument();
    expect(
      screen.getByRole("link", { name: ".pyrit_conf_example" })
    ).toHaveAttribute("rel", "noopener noreferrer");
  });

  it(
    "should show error state on API failure",
    async () => {
      mockedTargetsApi.listTargets.mockRejectedValue(
        new Error("Connection refused")
      );

      render(
        <TestWrapper>
          <TargetConfig {...defaultProps} />
        </TestWrapper>
      );

      await waitFor(
        () => {
          expect(screen.getByText(/Connection refused/)).toBeInTheDocument();
        },
        { timeout: 15000 }
      );
    },
    20000
  );

  it("should set the adversarial default", async () => {
    const user = userEvent.setup();
    const onSetDefaultAdversarialTarget = jest.fn();
    mockedTargetsApi.listTargets.mockResolvedValue({
      items: sampleTargets,
      pagination: { limit: 200, has_more: false },
    });

    render(
      <TestWrapper>
        <TargetConfig
          {...defaultProps}
          onSetDefaultAdversarialTarget={onSetDefaultAdversarialTarget}
        />
      </TestWrapper>
    );

    await waitFor(() => {
      expect(screen.getAllByText("OpenAIChatTarget").length).toBeGreaterThanOrEqual(1);
    });

    await user.selectOptions(screen.getByRole("combobox", { name: "Default adversarial target" }), sampleTargets[0].target_registry_name);

    expect(onSetDefaultAdversarialTarget).toHaveBeenCalledWith(sampleTargets[0]);
  });

  it("should move focus to New Target after a target is deleted", async () => {
    const user = userEvent.setup();
    const saved = makeTarget({ target_registry_name: "saved_chat", target_type: "OpenAIChatTarget", origin: "saved" });
    mockedTargetsApi.listTargets
      .mockResolvedValueOnce({ items: [saved, ...sampleTargets], pagination: { limit: 200, has_more: false } })
      .mockResolvedValue({ items: sampleTargets, pagination: { limit: 200, has_more: false } });
    mockedTargetsApi.getTarget.mockResolvedValue(saved);
    mockedTargetsApi.deleteTarget.mockResolvedValue();

    render(
      <TestWrapper>
        <TargetConfig {...defaultProps} />
      </TestWrapper>
    );
    await user.click(await screen.findByRole("button", { name: "Delete target saved_chat" }));
    const dialog = await screen.findByRole("dialog", { name: "Delete target 'saved_chat'?" });
    await within(dialog).findByText(/deleted for everyone/);
    await user.click(within(dialog).getByRole("button", { name: "Delete" }));

    expect(mockedTargetsApi.deleteTarget).toHaveBeenCalledWith("saved_chat", "saved_chat-hash");
    await waitFor(() => expect(screen.queryByText("saved_chat")).not.toBeInTheDocument());
    expect(screen.getByRole("button", { name: "New Target" })).toHaveFocus();
  });

  it("should load the targets again after a change, and return to the row's Edit button", async () => {
    const user = userEvent.setup();
    const saved = makeTarget({ target_registry_name: "saved_chat", target_type: "OpenAIChatTarget", origin: "saved" });
    mockedTargetsApi.listTargets.mockResolvedValue({ items: [saved], pagination: { limit: 200, has_more: false } });

    render(
      <TestWrapper>
        <TargetConfig {...defaultProps} />
      </TestWrapper>
    );
    const edit = await screen.findByRole("button", { name: "Edit target saved_chat" });
    await user.click(edit);
    await user.click(within(screen.getByRole("dialog", { name: "Edit target 'saved_chat'" })).getByRole("button", { name: "Cancel" }));
    expect(edit).toHaveFocus();
    expect(mockedTargetsApi.listTargets).toHaveBeenCalledTimes(1);

    await user.click(edit);
    await user.click(screen.getByRole("button", { name: "Save Changes" }));
    await waitFor(() => expect(mockedTargetsApi.listTargets).toHaveBeenCalledTimes(2));
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(edit).toHaveFocus();
  });

  it("should move to New Target when a change takes the target out of the filters", async () => {
    const user = userEvent.setup();
    const saved = (name: string, ...inputs: string[]) => makeTarget({
      target_registry_name: name, target_type: "OpenAIChatTarget", origin: "saved",
      capabilities: {
        supports_multi_turn: true, supports_system_prompt: true, supports_json_output: false, supports_json_schema: false,
        supported_input_modalities: inputs, supported_output_modalities: ["text"],
      },
    });
    const page = (...items: TargetInstance[]) => ({ items, pagination: { limit: 200, has_more: false } });
    mockedTargetsApi.listTargets
      .mockResolvedValueOnce(page(saved("saved_chat", "text", "image_path"), saved("text_only", "text")))
      .mockResolvedValue(page(saved("saved_chat", "text"), saved("text_only", "text")));

    render(
      <TestWrapper>
        <TargetConfig {...defaultProps} />
      </TestWrapper>
    );
    const filter = await screen.findByRole("combobox", { name: "Filter by input:" });
    expect(document.body).toHaveFocus();
    await user.click(filter);
    await user.click(await screen.findByRole("menuitemcheckbox", { name: "Image" }));
    await user.keyboard("{Escape}");
    await user.click(screen.getByRole("button", { name: "Edit target saved_chat" }));
    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    expect(await screen.findByText("No targets match the selected filters.")).toBeVisible();
    expect(screen.getByRole("button", { name: "New Target" })).toHaveFocus();
  });

  it("should show the adversarial default without an objective default control", async () => {
    mockedTargetsApi.listTargets.mockResolvedValue({
      items: sampleTargets,
      pagination: { limit: 200, has_more: false },
    });

    render(
      <TestWrapper>
        <TargetConfig
          {...defaultProps}
          defaultAdversarialTarget={sampleTargets[0]}
        />
      </TestWrapper>
    );

    await waitFor(() => {
      expect(screen.getByRole("combobox", { name: "Default adversarial target" })).toHaveValue(sampleTargets[0].target_registry_name);
    });
    expect(screen.queryByRole("combobox", { name: "Default objective target" })).not.toBeInTheDocument();
  });

  it("should update targets after a visible minute without a Refresh control", async () => {
    const onTargetsLoaded = jest.fn();
    mockedTargetsApi.listTargets.mockResolvedValue({
      items: sampleTargets,
      pagination: { limit: 200, has_more: false },
    });

    render(
      <TestWrapper>
        <TargetConfig {...defaultProps} onTargetsLoaded={onTargetsLoaded} />
      </TestWrapper>
    );

    await waitFor(() => {
      expect(screen.getAllByText("OpenAIChatTarget").length).toBeGreaterThanOrEqual(1);
    });

    expect(mockedTargetsApi.listTargets).toHaveBeenCalledTimes(1);
    expect(onTargetsLoaded).toHaveBeenCalledWith(sampleTargets);

    expect(screen.queryByRole("button", { name: "Refresh" })).not.toBeInTheDocument();
    await advanceAutoRefresh();

    await waitFor(() => {
      expect(mockedTargetsApi.listTargets).toHaveBeenCalledTimes(2);
    });
    expect(onTargetsLoaded).toHaveBeenCalledTimes(2);
  });

  it("should keep table filters, expanded rows, and defaults across a runtime reload", async () => {
    const user = userEvent.setup();
    const imageCapabilities = {
      supports_multi_turn: true,
      supports_json_schema: false,
      supports_json_output: false,
      supports_system_prompt: true,
      supported_input_modalities: ["text", "image_path"],
      supported_output_modalities: ["text"],
    };
    const roundRobin = makeTarget({
      target_registry_name: "rr_image",
      target_type: "RoundRobinTarget",
      capabilities: imageCapabilities,
      target_specific_params: { weights: [1, 1] },
      inner_targets: [
        { target_registry_name: "inner_a", target_type: "OpenAIChatTarget" },
        { target_registry_name: "inner_b", target_type: "OpenAIChatTarget" },
      ],
    });
    const textTarget = makeTarget({
      target_registry_name: "text_only",
      target_type: "OpenAIChatTarget",
      capabilities: { ...imageCapabilities, supported_input_modalities: ["text"] },
    });
    mockedTargetsApi.listTargets.mockResolvedValue({
      items: [roundRobin, textTarget],
      pagination: { limit: 200, has_more: false },
    });
    const onTargetsLoaded = jest.fn();
    const { rerender } = render(
      <TestWrapper>
        <TargetConfig {...defaultProps} defaultAdversarialTarget={roundRobin} onTargetsLoaded={onTargetsLoaded} />
      </TestWrapper>
    );
    await user.click(await screen.findByRole("combobox", { name: "Filter by input:" }));
    await user.click(await screen.findByRole("menuitemcheckbox", { name: "Image" }));
    await user.keyboard("{Escape}");
    await user.click(screen.getByRole("button", { name: "Expand inner targets" }));
    const scrollRegion = screen.getByTestId("target-table-scroll-region");

    mockRuntimeGeneration = "generation-2";
    rerender(
      <TestWrapper>
        <TargetConfig {...defaultProps} defaultAdversarialTarget={roundRobin} onTargetsLoaded={onTargetsLoaded} />
      </TestWrapper>
    );
    await waitFor(() => {
      expect(onTargetsLoaded).toHaveBeenCalledTimes(2);
    });

    expect(screen.getByTestId("target-table-scroll-region")).toBe(scrollRegion);
    expect(screen.getByRole("combobox", { name: "Filter by input:" })).toHaveValue("Inputs: Image");
    expect(screen.queryByRole("row", { name: /text_only/ })).not.toBeInTheDocument();
    expect(screen.getByText("#1 inner_a")).toBeInTheDocument();
    const defaults = within(screen.getByRole("region", { name: "Target defaults" }));
    expect(defaults.getByRole("combobox", { name: "Default adversarial target" })).toHaveValue("rr_image");
  });

  it("should retain a filter chosen while a runtime read is still loading", async () => {
    const user = userEvent.setup();
    const textCapabilities = {
      supports_multi_turn: true,
      supports_json_schema: false,
      supports_json_output: false,
      supports_system_prompt: true,
      supported_input_modalities: ["text"],
      supported_output_modalities: ["text"],
    };
    const imageTarget = makeTarget({
      target_registry_name: "image_chat",
      target_type: "OpenAIChatTarget",
      capabilities: { ...textCapabilities, supported_input_modalities: ["text", "image_path"] },
    });
    const textTarget = makeTarget({
      target_registry_name: "text_chat",
      target_type: "OpenAIChatTarget",
      capabilities: textCapabilities,
    });
    mockedTargetsApi.listTargets.mockResolvedValueOnce({
      items: [imageTarget, textTarget],
      pagination: { limit: 200, has_more: false },
    });
    const { rerender } = render(
      <TestWrapper>
        <TargetConfig {...defaultProps} />
      </TestWrapper>
    );
    await screen.findByRole("combobox", { name: "Filter by input:" });

    let resolveReload: (response: TargetListResponse) => void = () => {};
    mockedTargetsApi.listTargets.mockReturnValueOnce(
      new Promise<TargetListResponse>((resolve) => {
        resolveReload = resolve;
      })
    );
    mockRuntimeGeneration = "generation-2";
    rerender(
      <TestWrapper>
        <TargetConfig {...defaultProps} />
      </TestWrapper>
    );
    await waitFor(() => {
      expect(mockedTargetsApi.listTargets).toHaveBeenCalledTimes(2);
    });
    await user.click(screen.getByRole("combobox", { name: "Filter by input:" }));
    await user.click(await screen.findByRole("menuitemcheckbox", { name: "Image" }));
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("row", { name: /text_chat/ })).not.toBeInTheDocument();

    await act(async () => {
      resolveReload({ items: [textTarget], pagination: { limit: 200, has_more: false } });
    });

    expect(screen.queryByRole("row", { name: /text_chat/ })).not.toBeInTheDocument();
    expect(screen.getByRole("combobox", { name: "Filter by input:" })).toHaveValue("Inputs: Image");
    expect(screen.getByRole("status")).toHaveTextContent("No targets match the selected filters.");
    await user.click(screen.getByRole("button", { name: "Reset all filters" }));
    expect(screen.getByRole("row", { name: /text_chat/ })).toBeInTheDocument();
  });

  it("should keep a selected filter mounted when an automatic read returns no targets", async () => {
    const user = userEvent.setup();
    mockedTargetsApi.listTargets
      .mockResolvedValueOnce({ items: sampleTargets, pagination: { limit: 200, has_more: false } })
      .mockResolvedValueOnce({ items: [], pagination: { limit: 200, has_more: false } });
    render(<TestWrapper><TargetConfig {...defaultProps} /></TestWrapper>);
    const filter = await screen.findByRole("combobox", { name: "Filter by type:" });
    await user.click(filter);
    await user.click(screen.getByRole("menuitemcheckbox", { name: "OpenAIChatTarget", exact: true }));
    await user.keyboard("{Escape}");
    filter.focus();
    await advanceAutoRefresh();
    await waitFor(() => expect(mockedTargetsApi.listTargets).toHaveBeenCalledTimes(2));
    expect(screen.getByRole("combobox", { name: "Filter by type:" })).toBe(filter);
    expect(filter).toHaveValue("Type: OpenAIChatTarget");
    expect(filter).toHaveFocus();
  });

  it("should open create dialog when New Target is clicked", async () => {
    mockedTargetsApi.listTargets.mockResolvedValue({
      items: [],
      pagination: { limit: 200, has_more: false },
    });

    render(
      <TestWrapper>
        <TargetConfig {...defaultProps} />
      </TestWrapper>
    );

    await waitFor(() => {
      expect(screen.getByText("No Targets Configured")).toBeInTheDocument();
    });

    await userEvent.click(screen.getByText("New Target"));

    expect(screen.getByTestId("create-dialog")).toBeInTheDocument();
  });

  it("should refresh list after target creation", async () => {
    const user = userEvent.setup();
    const onTargetsLoaded = jest.fn();
    mockedTargetsApi.listTargets
      .mockResolvedValueOnce({ items: [], pagination: { limit: 200, has_more: false } })
      .mockResolvedValueOnce({ items: sampleTargets, pagination: { limit: 200, has_more: false } });

    render(
      <TestWrapper>
        <TargetConfig {...defaultProps} onTargetsLoaded={onTargetsLoaded} />
      </TestWrapper>
    );

    await waitFor(() => {
      expect(screen.getByText("No Targets Configured")).toBeInTheDocument();
    });

    expect(onTargetsLoaded).toHaveBeenCalledWith([]);
    await user.click(screen.getByRole("button", { name: "New Target" }));
    await user.click(screen.getByRole("button", { name: "Cancel" }));
    expect(onTargetsLoaded).toHaveBeenCalledTimes(1);
    await user.click(screen.getByRole("button", { name: "New Target" }));
    await user.click(screen.getByRole("button", { name: "Create", exact: true }));

    await waitFor(() => {
      expect(screen.getAllByText("OpenAIChatTarget").length).toBeGreaterThanOrEqual(1);
    });
    expect(onTargetsLoaded).toHaveBeenCalledTimes(2);
    expect(onTargetsLoaded).toHaveBeenLastCalledWith(sampleTargets);
  });

  it("should display target type, endpoint, and model", async () => {
    mockedTargetsApi.listTargets.mockResolvedValue({
      items: sampleTargets,
      pagination: { limit: 200, has_more: false },
    });

    render(
      <TestWrapper>
        <TargetConfig {...defaultProps} />
      </TestWrapper>
    );

    await waitFor(() => {
      expect(screen.getAllByText("OpenAIChatTarget").length).toBeGreaterThanOrEqual(1);
      expect(screen.getByText("gpt-4")).toBeInTheDocument();
      expect(
        screen.getAllByText("https://api.openai.com").length
      ).toBeGreaterThanOrEqual(1);
    });
  });

  it("should open dialog when Create First Target button is clicked in empty state", async () => {
    mockedTargetsApi.listTargets.mockResolvedValue({
      items: [],
      pagination: { limit: 200, has_more: false },
    });

    render(
      <TestWrapper>
        <TargetConfig {...defaultProps} />
      </TestWrapper>
    );

    await waitFor(() => {
      expect(screen.getByText("No Targets Configured")).toBeInTheDocument();
    });

    // Click the "Create First Target" button (in the empty state)
    await userEvent.click(screen.getByText("Create First Target"));

    expect(screen.getByTestId("create-dialog")).toBeInTheDocument();
  });

  it("should close the create dialog when Cancel is clicked", async () => {
    mockedTargetsApi.listTargets.mockResolvedValue({
      items: sampleTargets,
      pagination: { limit: 200, has_more: false },
    });

    render(
      <TestWrapper>
        <TargetConfig {...defaultProps} />
      </TestWrapper>
    );

    await waitFor(() => {
      expect(screen.getByText("New Target")).toBeInTheDocument();
    });

    // Open the dialog
    await userEvent.click(screen.getByText("New Target"));
    expect(screen.getByTestId("create-dialog")).toBeInTheDocument();

    // Close via Cancel
    await userEvent.click(screen.getByTestId("dialog-close"));
    expect(screen.queryByTestId("create-dialog")).not.toBeInTheDocument();
  });

});
