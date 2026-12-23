import { act, fireEvent, render, screen } from "@testing-library/react";
import { FluentProvider, webLightTheme } from "@fluentui/react-components";
import ChatInputArea from "./ChatInputArea";

jest.mock("@/services/api", () => ({
  mediaApi: { upload: jest.fn().mockResolvedValue({ value: "/stored/attachment" }) },
}));

const defaultProps = {
  onSend: jest.fn().mockResolvedValue({ status: "sent", clearDraft: true }),
  disabled: false,
  onUseAsTemplate: jest.fn(),
  onConfigureTarget: jest.fn(),
  onToggleConverterPanel: jest.fn(),
  isConverterPanelOpen: false,
  onInputChange: jest.fn(),
  onAttachmentsChange: jest.fn(),
  onClearConversion: jest.fn(),
  onClearAllConversions: jest.fn(),
  onConvertedValueChange: jest.fn(),
  onClearMediaConversion: jest.fn(),
};

// The editor around the prompt box (system prompt, toolbar) is 236 px tall, the empty box 24 px.
const EDITOR_HEIGHT = 260;
const EMPTY_BOX_HEIGHT = 24;

describe("ChatInputArea prompt box height", () => {
  let contentHeight = 0;
  let editorHeight = EDITOR_HEIGHT;
  const originalInnerHeight = window.innerHeight;

  beforeEach(() => {
    contentHeight = 0;
    editorHeight = EDITOR_HEIGHT;
    jest.spyOn(HTMLTextAreaElement.prototype, "scrollHeight", "get").mockImplementation(() => contentHeight);
    jest.spyOn(HTMLElement.prototype, "scrollHeight", "get").mockImplementation(function (this: HTMLElement) {
      return this.dataset.testid === "prompt-editor" ? editorHeight : 0;
    });
    jest.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (this: HTMLElement) {
      const height = this.tagName === "TEXTAREA" ? EMPTY_BOX_HEIGHT : 0;
      return { x: 0, y: 0, top: 0, left: 0, right: 0, bottom: height, width: 0, height, toJSON: () => ({}) } as DOMRect;
    });
    Object.defineProperty(window, "innerHeight", { configurable: true, value: 900 });
  });

  afterEach(() => {
    jest.restoreAllMocks();
    Object.defineProperty(window, "innerHeight", { configurable: true, value: originalInnerHeight });
  });

  const renderInput = () => render(
    <FluentProvider theme={webLightTheme}><ChatInputArea {...defaultProps} /></FluentProvider>,
  );

  it("grows with a short prompt", () => {
    renderInput();
    contentHeight = 72;
    fireEvent.change(screen.getByTestId("chat-input"), { target: { value: "one\ntwo\nthree" } });
    expect(screen.getByTestId("chat-input").style.height).toBe("72px");
  });

  it("keeps the editor within half the window for a long prompt", () => {
    renderInput();
    contentHeight = 40_000;
    fireEvent.change(screen.getByTestId("chat-input"), { target: { value: "x".repeat(40_000) } });
    // 900 * 0.5 - (260 - 24) = 214
    expect(screen.getByTestId("chat-input").style.height).toBe("214px");
  });

  it("fits the prompt box again when the window gets shorter", () => {
    renderInput();
    contentHeight = 40_000;
    fireEvent.change(screen.getByTestId("chat-input"), { target: { value: "x".repeat(40_000) } });
    Object.defineProperty(window, "innerHeight", { configurable: true, value: 700 });
    act(() => { window.dispatchEvent(new Event("resize")); });
    // 700 * 0.5 - 236 = 114
    expect(screen.getByTestId("chat-input").style.height).toBe("114px");
  });

  it("keeps a few lines visible in a very short window", () => {
    Object.defineProperty(window, "innerHeight", { configurable: true, value: 400 });
    renderInput();
    contentHeight = 40_000;
    fireEvent.change(screen.getByTestId("chat-input"), { target: { value: "x".repeat(40_000) } });
    expect(screen.getByTestId("chat-input").style.height).toBe("60px");
  });

  it("fits the prompt box again when the rest of the editor changes height", () => {
    // The global mock never calls back; capture the observer's callback to drive it by hand.
    const originalResizeObserver = global.ResizeObserver;
    let notify: (() => void) | undefined;
    global.ResizeObserver = jest.fn().mockImplementation((callback: () => void) => {
      notify = callback;
      return { observe: jest.fn(), unobserve: jest.fn(), disconnect: jest.fn() };
    }) as unknown as typeof ResizeObserver;
    try {
      renderInput();
      contentHeight = 40_000;
      fireEvent.change(screen.getByTestId("chat-input"), { target: { value: "x".repeat(40_000) } });
      expect(screen.getByTestId("chat-input").style.height).toBe("214px");
      expect(notify).toBeDefined();

      // Opening the system prompt makes the rest of the editor 100 px taller; the prompt text is unchanged.
      editorHeight = EDITOR_HEIGHT + 100;
      act(() => { notify?.(); });
      // 900 * 0.5 - (360 - 24) = 114
      expect(screen.getByTestId("chat-input").style.height).toBe("114px");

      // Closing it gives the space back.
      editorHeight = EDITOR_HEIGHT;
      act(() => { notify?.(); });
      expect(screen.getByTestId("chat-input").style.height).toBe("214px");
    } finally {
      global.ResizeObserver = originalResizeObserver;
    }
  });
});
