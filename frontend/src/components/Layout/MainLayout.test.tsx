/**
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { FluentProvider, webLightTheme } from "@fluentui/react-components";
import { ThemeProvider, useTheme } from "@/hooks/useTheme";
import { UserPreferencesProvider } from "@/hooks/useUserPreferences";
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
}));

import { versionApi } from "../../services/api";

const mockedVersionApi = versionApi as jest.Mocked<typeof versionApi>;

const renderWithProvider = (ui: React.ReactElement) => {
  return render(
    <UserPreferencesProvider accountKey="local">
      <FluentProvider theme={webLightTheme}>{ui}</FluentProvider>
    </UserPreferencesProvider>,
  );
};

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
    expect(await screen.findByText("Co-PyRIT 1.0.0")).toBeInTheDocument();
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

    expect(await screen.findByText("Co-PyRIT 1.0.0")).toBeInTheDocument();
    expect(document.title).toBe("Co-PyRIT 1.0.0");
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

    const logo = screen.getByAltText("Co-PyRIT Logo");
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

    await user.hover(screen.getByAltText("Co-PyRIT Logo"));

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

    await user.hover(screen.getByAltText("Co-PyRIT Logo"));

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

    expect(await screen.findByText("Co-PyRIT")).toBeInTheDocument();
    expect(document.title).toBe("Co-PyRIT");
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

    render(<UserPreferencesProvider accountKey="local"><ThemeProvider><Workspace /></ThemeProvider></UserPreferencesProvider>);
    await screen.findByText("Co-PyRIT 1.0.0");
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
});
