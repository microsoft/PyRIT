/**
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

import { useEffect } from "react";
import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router";
import { AgentPaneProvider } from "@/hooks/useAgentPane";
import { ThemeProvider, useTheme } from "@/hooks/useTheme";
import { UserPreferencesProvider } from "@/hooks/useUserPreferences";
import { saveAgentPane } from "@/test-utils/agentFixtures";
import { AgentPaneProviders, PaneWithStatus } from "@/test-utils/agentPane";
import { mockAppWidth, mockElementWidth } from "@/test-utils/layout";
import { readUserPreferences } from "@/utils/userPreferences";
import MainLayout from "./MainLayout";

// Mock the api module
jest.mock("../../services/api", () => ({
  versionApi: {
    getVersion: jest.fn(),
  },
  labelsApi: {
    getLabels: jest.fn().mockResolvedValue({ labels: {} }),
  },
  operationsApi: {
    list: jest.fn(() => new Promise(() => {})),
  },
  agentApi: {
    getStatus: jest.fn(),
  },
}));

// Without sign-in configuration the real account button renders nothing.
jest.mock("@/components/UserAccountButton", () => ({
  UserAccountButton: () => <button>Account</button>,
}));

import { agentApi, versionApi } from "../../services/api";

const mockedVersionApi = versionApi as jest.Mocked<typeof versionApi>;

const renderWithProvider = (ui: React.ReactElement) => render(<MemoryRouter>{ui}</MemoryRouter>, { wrapper: AgentPaneProviders });

const defaultMatchMedia = jest.mocked(window.matchMedia).getMockImplementation();

describe("MainLayout", () => {
  beforeEach(() => {
    jest.clearAllMocks();
    window.localStorage.clear();
  });

  const defaultProps = {
    currentView: 'chat' as const,
    onNavigate: jest.fn(),
    onOpenFeedback: jest.fn(),
    canManageConfiguration: true,
    labels: { operator: 'alice', operation: 'test_op' },
    onLabelsChange: jest.fn(),
  };

  it("saves expansion without remounting the workspace and restores it on reload", async () => {
    mockedVersionApi.getVersion.mockResolvedValue({ version: "1.0.0" });
    const user = userEvent.setup();
    const content = (
      <MainLayout {...defaultProps}>
        <input aria-label="Draft" />
      </MainLayout>
    );
    const app = renderWithProvider(content);
    const draft = screen.getByRole("textbox", { name: "Draft" });
    const labels = screen.getByRole("region", { name: "Default Labels" });
    await user.type(draft, "Keep this draft");
    await user.click(screen.getByRole("button", { name: "Collapse sidebar" }));
    expect(screen.getByRole("button", { name: "Expand sidebar" })).toHaveAttribute("aria-expanded", "false");
    expect(readUserPreferences("local").sidebarExpanded).toBe(false);
    expect(screen.getByRole("textbox", { name: "Draft" })).toBe(draft);
    expect(draft).toHaveValue("Keep this draft");
    expect(screen.getByRole("region", { name: "Default Labels" })).toBe(labels);

    app.unmount();
    renderWithProvider(content);
    await user.click(screen.getByRole("button", { name: "Expand sidebar" }));
    expect(readUserPreferences("local").sidebarExpanded).toBe(true);
    expect(screen.getByRole("button", { name: "Collapse sidebar" })).toHaveAttribute("aria-expanded", "true");
  });

  it("shows a banner between the skip link and the top bar, in the layout column", async () => {
    mockedVersionApi.getVersion.mockResolvedValue({ version: "1.0.0" });

    renderWithProvider(
      <MainLayout {...defaultProps} banner={<div role="status">Saved entries need attention</div>}>
        <div>Child Content</div>
      </MainLayout>
    );

    const skipLink = screen.getByRole("link", { name: "Skip to main content" });
    const banner = screen.getByRole("status");
    const subtitle = screen.getByText("Python Risk Identification Tool");
    expect(skipLink.compareDocumentPosition(banner) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(banner.compareDocumentPosition(subtitle) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(screen.getByRole("main")).not.toContainElement(banner);
    expect(await screen.findByText("CoPyRIT 1.0.0")).toBeInTheDocument();
  });

  it("renders the header with title and subtitle", async () => {
    mockedVersionApi.getVersion.mockResolvedValue({ version: "1.0.0" });

    renderWithProvider(
      <MainLayout {...defaultProps}>
        <div>Child Content</div>
      </MainLayout>
    );

    expect(
      screen.getByText("Python Risk Identification Tool")
    ).toBeInTheDocument();

    expect(await screen.findByText("CoPyRIT 1.0.0")).toBeInTheDocument();
    expect(document.title).toBe("CoPyRIT 1.0.0");
  });

  it("renders children content", async () => {
    mockedVersionApi.getVersion.mockResolvedValue({ version: "1.0.0" });

    renderWithProvider(
      <MainLayout {...defaultProps}>
        <div data-testid="child-content">Child Content</div>
      </MainLayout>
    );

    expect(screen.getByTestId("child-content")).toBeInTheDocument();

    await waitFor(() => {
      expect(mockedVersionApi.getVersion).toHaveBeenCalled();
    });
  });

  it("renders the logo image", async () => {
    mockedVersionApi.getVersion.mockResolvedValue({ version: "1.0.0" });

    renderWithProvider(
      <MainLayout {...defaultProps}>
        <div>Content</div>
      </MainLayout>
    );

    const logo = screen.getByAltText("CoPyRIT Logo");
    expect(logo).toBeInTheDocument();
    expect(logo).toHaveAttribute("src", "/roakey.png");

    await waitFor(() => {
      expect(mockedVersionApi.getVersion).toHaveBeenCalled();
    });
  });

  it("displays the version, commit, and database for a development release", async () => {
    mockedVersionApi.getVersion.mockResolvedValue({
      version: "1.1.0.dev0",
      commit: "729b7dd0446cc95412345662a1a921e2a4bf1979",
      display: "729b7dd0446cc95412345662a1a921e2a4bf1979",
      database_info: "AzureSQLMemory (airtprod)",
    });
    const user = userEvent.setup();

    renderWithProvider(
      <MainLayout {...defaultProps}>
        <div>Content</div>
      </MainLayout>
    );

    await waitFor(() => {
      expect(mockedVersionApi.getVersion).toHaveBeenCalled();
    });

    await user.hover(screen.getByAltText("CoPyRIT Logo"));

    const tooltip = await screen.findByRole("tooltip");
    expect(tooltip).toHaveTextContent("PyRIT 1.1.0.dev0");
    expect(tooltip).toHaveTextContent(
      "Commit: 729b7dd0446cc95412345662a1a921e2a4bf1979"
    );
    expect(tooltip).toHaveTextContent("AzureSQLMemory (airtprod)");
  });

  it("does not display the commit for a release version", async () => {
    mockedVersionApi.getVersion.mockResolvedValue({
      version: "1.1.0",
      commit: "729b7dd0446cc95412345662a1a921e2a4bf1979",
      display: "729b7dd0446cc95412345662a1a921e2a4bf1979",
      database_info: "AzureSQLMemory (airtprod)",
    });
    const user = userEvent.setup();

    renderWithProvider(
      <MainLayout {...defaultProps}>
        <div>Content</div>
      </MainLayout>
    );

    await waitFor(() => {
      expect(mockedVersionApi.getVersion).toHaveBeenCalled();
    });

    await user.hover(screen.getByAltText("CoPyRIT Logo"));

    const tooltip = await screen.findByRole("tooltip");
    expect(tooltip).toHaveTextContent("PyRIT 1.1.0");
    expect(tooltip).not.toHaveTextContent("Commit:");
    expect(tooltip).toHaveTextContent("AzureSQLMemory (airtprod)");
  });

  it("displays 'Unknown' when version API fails", async () => {
    mockedVersionApi.getVersion.mockRejectedValue(new Error("API Error"));

    renderWithProvider(
      <MainLayout {...defaultProps}>
        <div>Content</div>
      </MainLayout>
    );

    expect(await screen.findByText("CoPyRIT")).toBeInTheDocument();
    expect(document.title).toBe("CoPyRIT");
    expect(mockedVersionApi.getVersion).toHaveBeenCalled();
  });

  it("renders a 'Take a tour' button in the top bar when onStartTour is provided", async () => {
    mockedVersionApi.getVersion.mockResolvedValue({ version: "1.0.0" });

    renderWithProvider(
      <MainLayout {...defaultProps} onStartTour={jest.fn()}>
        <div>Content</div>
      </MainLayout>
    );

    expect(screen.getByRole("button", { name: /take a tour/i })).toBeInTheDocument();

    await waitFor(() => {
      expect(mockedVersionApi.getVersion).toHaveBeenCalled();
    });
  });

  it("calls onStartTour when the 'Take a tour' button is clicked", async () => {
    mockedVersionApi.getVersion.mockResolvedValue({ version: "1.0.0" });
    const onStartTour = jest.fn();
    const user = userEvent.setup();

    renderWithProvider(
      <MainLayout {...defaultProps} onStartTour={onStartTour}>
        <div>Content</div>
      </MainLayout>
    );

    await user.click(screen.getByRole("button", { name: /take a tour/i }));
    expect(onStartTour).toHaveBeenCalledTimes(1);

    await waitFor(() => {
      expect(mockedVersionApi.getVersion).toHaveBeenCalled();
    });
  });

  it("does not render the 'Take a tour' button when onStartTour is not provided", async () => {
    mockedVersionApi.getVersion.mockResolvedValue({ version: "1.0.0" });

    renderWithProvider(
      <MainLayout {...defaultProps}>
        <div>Content</div>
      </MainLayout>
    );

    expect(screen.queryByRole("button", { name: /take a tour/i })).not.toBeInTheDocument();

    await waitFor(() => {
      expect(mockedVersionApi.getVersion).toHaveBeenCalled();
    });
  });

  it("renders a skip link as the first focusable element that targets the main landmark", async () => {
    mockedVersionApi.getVersion.mockResolvedValue({ version: "1.0.0" });

    const { container } = renderWithProvider(
      <MainLayout {...defaultProps}>
        <div>Content</div>
      </MainLayout>
    );

    const skipLink = screen.getByRole("link", { name: /skip to main content/i });
    expect(skipLink).toHaveAttribute("href", "#main-content");

    const main = container.querySelector("main");
    expect(main).toHaveAttribute("id", "main-content");
    expect(main).toHaveAttribute("tabIndex", "-1");

    // The skip link must be the first focusable element in the shell so
    // keyboard users reach it on the very first Tab press.
    const focusable = container.querySelectorAll<HTMLElement>(
      'a[href], button, [tabindex]:not([tabindex="-1"])'
    );
    expect(focusable[0]).toBe(skipLink);

    await waitFor(() => {
      expect(mockedVersionApi.getVersion).toHaveBeenCalled();
    });
  });

  it("changes decoration without remounting workspace content or the shared labels editor", async () => {
    mockedVersionApi.getVersion.mockResolvedValue({ version: "1.0.0" });
    const user = userEvent.setup();

    function Workspace() {
      const { setMode } = useTheme();
      return (
        <MainLayout {...defaultProps}>
          <input aria-label="Draft" defaultValue="" />
          <button onClick={() => setMode("jimothy")}>Use Jimothy</button>
          <button onClick={() => setMode("dark")}>Use Dark</button>
        </MainLayout>
      );
    }

    render(<UserPreferencesProvider accountKey="local"><AgentPaneProvider><ThemeProvider><Workspace /></ThemeProvider></AgentPaneProvider></UserPreferencesProvider>);
    await screen.findByText("CoPyRIT 1.0.0");
    const draft = screen.getByRole("textbox", { name: "Draft" });
    const labels = screen.getByRole("region", { name: "Default Labels" });
    expect(screen.queryByText("New run labels")).not.toBeInTheDocument();
    expect(screen.queryByText("Used for new attacks and scans. Existing runs keep their original labels."))
      .not.toBeInTheDocument();
    await user.type(draft, "draft");
    expect(screen.queryByTestId("workspace-background")).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Use Jimothy" }));
    expect(screen.getByTestId("workspace-background")).toHaveAttribute("aria-hidden", "true");
    expect(screen.getByRole("textbox", { name: "Draft" })).toBe(draft);
    expect(draft).toHaveValue("draft");
    expect(screen.getByRole("region", { name: "Default Labels" })).toBe(labels);
    expect(screen.getAllByTestId("labels-bar")).toHaveLength(1);

    await user.click(screen.getByRole("button", { name: "Use Dark" }));
    expect(screen.queryByTestId("workspace-background")).not.toBeInTheDocument();
    expect(draft).toHaveValue("draft");
    expect(screen.getByRole("region", { name: "Default Labels" })).toBe(labels);
    expect(screen.getAllByTestId("labels-bar")).toHaveLength(1);
  });

  it("collapses the sidebar into an overlay drawer at tablet widths (<= 900px)", async () => {
    mockedVersionApi.getVersion.mockResolvedValue({ version: "1.0.0" });
    // setupTests.ts defines window.matchMedia as a non-configurable jest.fn,
    // so swap its implementation instead of redefining the property.
    const matchMediaMock = window.matchMedia as jest.Mock;
    const buildMediaQueryList = (matches: boolean, query: string) => ({
      matches,
      media: query,
      onchange: null,
      addListener: jest.fn(),
      removeListener: jest.fn(),
      addEventListener: jest.fn(),
      removeEventListener: jest.fn(),
      dispatchEvent: jest.fn(),
    });
    matchMediaMock.mockImplementation((query: string) =>
      buildMediaQueryList(query === "(max-width: 900px)", query)
    );

    try {
      const user = userEvent.setup();
      renderWithProvider(
        <MainLayout {...defaultProps}>
          <div>Content</div>
        </MainLayout>
      );

      const expandButton = screen.getByRole("button", { name: "Expand sidebar" });
      expect(expandButton).toHaveAttribute("aria-expanded", "false");
      expect(screen.queryByRole("dialog", { name: "Navigation" })).not.toBeInTheDocument();

      await user.click(expandButton);
      expect(await screen.findByRole("dialog", { name: "Navigation" })).toBeInTheDocument();

      await waitFor(() => {
        expect(mockedVersionApi.getVersion).toHaveBeenCalled();
      });
    } finally {
      matchMediaMock.mockImplementation((query: string) =>
        buildMediaQueryList(false, query)
      );
    }
  });

  describe("Agent pane", () => {
    const NO_REGISTRY = { targets: [], loading: false, error: null, refresh: jest.fn() };

    const renderLayout = (agentPane: React.ReactNode = <PaneWithStatus registry={NO_REGISTRY} />) => renderWithProvider(
      <MainLayout {...defaultProps} onStartTour={jest.fn()} agentPane={agentPane}>
        <div>Page</div>
      </MainLayout>
    );

    beforeEach(() => {
      mockedVersionApi.getVersion.mockResolvedValue({ version: "1.0.0" });
      jest.mocked(agentApi.getStatus).mockReturnValue(new Promise(() => {}));
      mockAppWidth(1280);
    });

    afterEach(() => {
      jest.restoreAllMocks();
      if (defaultMatchMedia) jest.mocked(window.matchMedia).mockImplementation(defaultMatchMedia);
    });

    it("should place a collapsed Agent button after the tour and before the account button", async () => {
      renderLayout();

      const agentButton = screen.getByRole("button", { name: "Agent" });
      const tourButton = screen.getByRole("button", { name: /take a tour/i });
      const accountButton = screen.getByRole("button", { name: "Account" });
      expect(tourButton.compareDocumentPosition(agentButton) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
      expect(agentButton.compareDocumentPosition(accountButton) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
      expect(agentButton).toHaveAttribute("aria-expanded", "false");
      expect(screen.queryByRole("complementary", { name: "Agent conversation" })).not.toBeInTheDocument();
      await screen.findByText("CoPyRIT 1.0.0");
    });

    it("should dock at an app width of 751px and focus the message box", async () => {
      const user = userEvent.setup();
      mockAppWidth(751);
      renderLayout();

      await user.click(screen.getByRole("button", { name: "Agent" }));

      expect(screen.getByRole("complementary", { name: "Agent conversation" })).toBeInTheDocument();
      expect(screen.queryByRole("dialog", { name: "Agent conversation" })).not.toBeInTheDocument();
      expect(screen.getByRole("button", { name: "Agent" })).toHaveAttribute("aria-expanded", "true");
      await waitFor(() => expect(screen.getByRole("textbox", { name: "Message the agent" })).toHaveFocus());
    });

    it("should overlay at an app width of 750px, close on Escape, and return focus to the Agent button", async () => {
      const user = userEvent.setup();
      mockAppWidth(750);
      renderLayout();
      const agentButton = screen.getByRole("button", { name: "Agent" });

      await user.click(agentButton);
      expect(await screen.findByRole("dialog", { name: "Agent conversation" })).toBeInTheDocument();
      await waitFor(() => expect(screen.getByRole("textbox", { name: "Message the agent" })).toHaveFocus());

      await user.keyboard("{Escape}");
      await waitFor(() => {
        expect(screen.queryByRole("dialog", { name: "Agent conversation" })).not.toBeInTheDocument();
      });
      expect(agentButton).toHaveAttribute("aria-expanded", "false");
      expect(agentButton).toHaveFocus();
    });

    it("should mount the overlay in the replacement workspace without losing the draft", async () => {
      const user = userEvent.setup();
      mockAppWidth(750);
      const layout = (key: string) => (
        <MemoryRouter>
          <MainLayout key={key} {...defaultProps} agentPane={<PaneWithStatus registry={NO_REGISTRY} />}>
            <div>Page</div>
          </MainLayout>
        </MemoryRouter>
      );
      const { rerender } = render(layout("initial"), { wrapper: AgentPaneProviders });
      await user.click(screen.getByRole("button", { name: "Agent" }));
      await user.type(await screen.findByRole("textbox", { name: "Message the agent" }), "Unsent");

      rerender(layout("replacement"));

      expect(await screen.findByRole("dialog", { name: "Agent conversation" })).toBeInTheDocument();
      expect(screen.getByRole("textbox", { name: "Message the agent" })).toHaveValue("Unsent");
    });

    it("should return focus to the Agent button when the pane collapses itself", async () => {
      const user = userEvent.setup();
      renderLayout();

      await user.click(screen.getByRole("button", { name: "Agent" }));
      await user.click(screen.getByRole("button", { name: "Collapse agent pane" }));

      expect(screen.queryByRole("complementary", { name: "Agent conversation" })).not.toBeInTheDocument();
      await waitFor(() => expect(screen.getByRole("button", { name: "Agent" })).toHaveFocus());
    });

    it("should keep the draft while collapsed and reopen after a refresh without the draft or a focus jump", async () => {
      const user = userEvent.setup();
      const first = renderLayout();
      await user.click(screen.getByRole("button", { name: "Agent" }));
      await user.type(screen.getByRole("textbox", { name: "Message the agent" }), "Unsent question");
      await user.click(screen.getByRole("button", { name: "Collapse agent pane" }));
      await user.click(screen.getByRole("button", { name: "Agent" }));
      expect(screen.getByRole("textbox", { name: "Message the agent" })).toHaveValue("Unsent question");
      first.unmount();

      renderLayout();

      expect(screen.getByRole("complementary", { name: "Agent conversation" })).toBeInTheDocument();
      expect(screen.getByRole("textbox", { name: "Message the agent" })).toHaveValue("");
      expect(screen.getByRole("textbox", { name: "Message the agent" })).not.toHaveFocus();
      await screen.findByText("CoPyRIT 1.0.0");
    });

    it("should fit the docked pane to the workspace beside it", async () => {
      const user = userEvent.setup();
      mockAppWidth(751);
      mockElementWidth(527);
      renderLayout();

      await user.click(screen.getByRole("button", { name: "Agent" }));

      expect(screen.getByRole("complementary", { name: "Agent conversation" })).toHaveStyle({ width: "240px" });
    });

    it("should resize the pane from its edge and save the width", async () => {
      const user = userEvent.setup();
      renderLayout();
      await user.click(screen.getByRole("button", { name: "Agent" }));

      screen.getByRole("separator", { name: "Agent pane width" }).focus();
      await user.keyboard("{ArrowLeft}");

      expect(screen.getByRole("complementary", { name: "Agent conversation" })).toHaveStyle({ width: "406px" });
      await waitFor(() => expect(readUserPreferences("local").agentPane?.width).toBe(406));
    });

    it("should close the docked pane in this tab only when the app narrows, bring it back when it widens, and overlay it with one press of Agent once narrowed again", async () => {
      const user = userEvent.setup();
      const setAppWidth = mockAppWidth(1280);
      renderLayout();
      const agentButton = screen.getByRole("button", { name: "Agent" });
      await user.click(agentButton);

      setAppWidth(750);

      await waitFor(() => {
        expect(screen.queryByRole("complementary", { name: "Agent conversation" })).not.toBeInTheDocument();
      });
      expect(screen.queryByRole("dialog", { name: "Agent conversation" })).not.toBeInTheDocument();
      expect(agentButton).toHaveAttribute("aria-expanded", "false");
      expect(readUserPreferences("local").agentPane?.open).toBe(true);

      setAppWidth(1280);

      expect(await screen.findByRole("complementary", { name: "Agent conversation" })).toBeInTheDocument();

      setAppWidth(750);
      await waitFor(() => {
        expect(screen.queryByRole("complementary", { name: "Agent conversation" })).not.toBeInTheDocument();
      });
      await user.click(agentButton);

      expect(await screen.findByRole("dialog", { name: "Agent conversation" })).toBeInTheDocument();
    });

    it("should restore an open overlay into the measured workspace, mounting the pane once", async () => {
      mockAppWidth(750);
      saveAgentPane({ open: true });
      let mounts = 0;
      function CountedPane() {
        useEffect(() => { mounts += 1; }, []);
        return <p>Pane contents</p>;
      }

      renderLayout(<CountedPane />);

      expect(await screen.findByRole("dialog", { name: "Agent conversation" })).toBeInTheDocument();
      expect(mounts).toBe(1);
      await screen.findByText("CoPyRIT 1.0.0");
    });

    it("should not move focus when another tab opens the pane", async () => {
      renderLayout();
      const tourButton = screen.getByRole("button", { name: /take a tour/i });
      tourButton.focus();

      saveAgentPane({ open: true });
      act(() => { window.dispatchEvent(new StorageEvent("storage", { key: null, storageArea: window.localStorage })); });

      expect(await screen.findByRole("complementary", { name: "Agent conversation" })).toBeInTheDocument();
      expect(tourButton).toHaveFocus();
    });

    it("should show a failing pane's error in the pane and keep the rest of the app", async () => {
      jest.spyOn(console, "error").mockImplementation(() => {});
      function FailingPane(): React.ReactNode {
        throw new Error("Pane crash");
      }
      saveAgentPane({ open: true });

      renderLayout(<FailingPane />);

      expect(screen.getByText(/Something went wrong: Pane crash/)).toBeInTheDocument();
      expect(screen.getByRole("button", { name: "Agent" })).toBeInTheDocument();
      expect(screen.getByText("Page")).toBeInTheDocument();
      await screen.findByText("CoPyRIT 1.0.0");
    });
  });
});
