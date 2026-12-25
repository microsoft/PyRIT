import { render, screen, fireEvent, within, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { FluentProvider, tokens, webLightTheme } from "@fluentui/react-components";
import MessageList from "./MessageList";
import { BackendMessage, BackendScore, Message } from "../../types";
import { backendMessageToFrontend } from "@/utils/messageMapper";

const originalClientWidthDescriptor = Object.getOwnPropertyDescriptor(HTMLElement.prototype, "clientWidth");

const TestWrapper: React.FC<{ children: React.ReactNode }> = ({
  children,
}) => <FluentProvider theme={webLightTheme}>{children}</FluentProvider>;

function mockScoreTabBarWidth(width: number): void {
  Object.defineProperty(HTMLElement.prototype, "clientWidth", {
    configurable: true,
    get(this: HTMLElement): number {
      return this.hasAttribute("data-score-tab-bar") ? width : 0;
    },
  });
}

function mockMessageScrollHeight(this: HTMLElement): number {
  return this.dataset.testid === "message-preview" && this.textContent?.startsWith("Long") ? 400 : 80;
}

/**
 * Replaces ResizeObserver with one the test can fire; `grow` notifies observers of the list's last message and
 * `resizeList` those of the list itself, as when the composer below it grows and its viewport shrinks.
 */
function mockResizeObservers(): {
  grow: (list: HTMLElement) => void;
  resizeList: (list: HTMLElement) => void;
  restore: () => void;
} {
  const observers: Array<{ notify: () => void; targets: Element[] }> = [];
  const originalResizeObserver = global.ResizeObserver;
  global.ResizeObserver = class {
    private readonly entry: { notify: () => void; targets: Element[] };
    constructor(callback: (entries: unknown[], observer: unknown) => void) {
      this.entry = { notify: () => callback([], this), targets: [] };
      observers.push(this.entry);
    }
    observe(target: Element) { this.entry.targets.push(target); }
    unobserve() {}
    disconnect() { this.entry.targets = []; }
  } as unknown as typeof ResizeObserver;
  return {
    grow: (list) => {
      const latest = list.lastElementChild as Element;
      for (const observer of observers) {
        if (observer.targets.includes(latest)) observer.notify();
      }
    },
    resizeList: (list) => {
      for (const observer of observers) {
        if (observer.targets.includes(list)) observer.notify();
      }
    },
    restore: () => { global.ResizeObserver = originalResizeObserver; },
  };
}

describe("MessageList", () => {
  afterEach(() => {
    if (originalClientWidthDescriptor) {
      Object.defineProperty(HTMLElement.prototype, "clientWidth", originalClientWidthDescriptor);
    } else {
      Reflect.deleteProperty(HTMLElement.prototype, "clientWidth");
    }
  });

  const mockMessages: Message[] = [
    {
      role: "user",
      content: "Hello, how are you?",
      timestamp: new Date().toISOString(),
    },
    {
      role: "assistant",
      content: "I am doing well, thank you!",
      timestamp: new Date().toISOString(),
    },
    {
      role: "user",
      content: "Can you help me?",
      timestamp: new Date().toISOString(),
    },
  ];

  describe("long message previews", () => {
    beforeEach(() => {
      jest.clearAllMocks();
      jest.spyOn(HTMLElement.prototype, "scrollHeight", "get").mockImplementation(mockMessageScrollHeight);
      jest.spyOn(HTMLElement.prototype, "clientHeight", "get").mockReturnValue(160);
    });

    afterEach(() => jest.restoreAllMocks());

    it("should keep the reader's place when they open a long message while following the end", async () => {
      const user = userEvent.setup();
      const resize = mockResizeObservers();
      try {
        const message: Message = { ...mockMessages[1], content: "Long message\n".repeat(40) };
        render(<TestWrapper><MessageList messages={[mockMessages[0], message]} /></TestWrapper>);
        const list = screen.getByTestId("message-list");
        Object.defineProperties(list, {
          scrollHeight: { configurable: true, writable: true, value: 1000 },
          clientHeight: { configurable: true, value: 200 },
        });
        list.scrollTop = 800;

        await user.click(screen.getByRole("button", { name: "Show more of assistant message 2, text piece 1" }));
        // The opened message is now much taller; jumping to the end would hide its start.
        Object.defineProperty(list, "scrollHeight", { value: 1800 });
        resize.grow(list);
        expect(list.scrollTop).toBe(800);
      } finally {
        resize.restore();
      }
    });

    it("should expand a single overflowing message with the keyboard without truncating its data or changing actions", async () => {
      const user = userEvent.setup();
      const onCopyToInput = jest.fn();
      const message: Message = { ...mockMessages[0], content: "Long message\n".repeat(40) };
      render(<TestWrapper><MessageList messages={[message]} onCopyToInput={onCopyToInput} /></TestWrapper>);
      const preview = screen.getByTestId("message-preview");
      const content = screen.getByText(/Long message/);
      const toggle = screen.getByRole("button", { name: "Show more of user message 1, text piece 1", expanded: false });
      expect(toggle).toBe(screen.getByTestId("toggle-message-0-piece-0-btn"));
      expect(document.getElementById(toggle.getAttribute("aria-controls") ?? "")).toBe(preview);
      expect(content.textContent).toBe(message.content);

      await user.tab();
      expect(toggle).toHaveFocus();
      await user.keyboard("{Enter}");
      expect(screen.getByRole("button", { name: "Show less of user message 1, text piece 1", expanded: true })).toHaveFocus();
      expect(screen.getByText(/Long message/)).toBe(content);
      await user.keyboard(" ");
      expect(screen.getByRole("button", { name: "Show more of user message 1, text piece 1", expanded: false })).toHaveFocus();
      expect(Element.prototype.scrollIntoView).not.toHaveBeenCalled();
      await user.click(screen.getByRole("button", { name: "Copy or Branch" }));
      await user.click(screen.getByRole("menuitem", { name: "Copy to next message", exact: true }));
      expect(onCopyToInput).toHaveBeenCalledWith(0);
    });

    it("should expand long messages independently and reset when switching conversations", async () => {
      const user = userEvent.setup();
      const messages = [
        { ...mockMessages[0], content: "Long first message" },
        { ...mockMessages[1], content: "Long second message" },
        mockMessages[2],
      ];
      const rendered = render(<TestWrapper><MessageList conversationId="first" messages={messages} savedEvidence /></TestWrapper>);
      expect(screen.getAllByRole("button", { name: /^Show more of/, expanded: false })).toHaveLength(2);
      await user.click(screen.getByRole("button", { name: "Show more of user message 1, text piece 1" }));
      expect(screen.getByRole("button", { name: "Show more of assistant message 2, text piece 1", expanded: false })).toBeVisible();
      expect(within(screen.getByTestId("message-bubble-2")).queryByRole("button", { name: /Show more|Show less/ })).not.toBeInTheDocument();
      rendered.rerender(<TestWrapper><MessageList conversationId="second" messages={messages} savedEvidence /></TestWrapper>);
      expect(screen.queryByRole("button", { name: /^Show less of/ })).not.toBeInTheDocument();
      expect(screen.getAllByRole("button", { name: /^Show more of/ })).toHaveLength(2);
    });

    it("should keep keyboard-focused content in view after expansion without scrolling on later manual toggles", async () => {
      const user = userEvent.setup();
      render(<TestWrapper><MessageList messages={[{
        ...mockMessages[0], content: "Long message\n\n[Details](https://example.com)\n\n[Next](https://example.com/next)",
      }]} globalMarkdown /></TestWrapper>);
      expect(screen.getByRole("button", { name: /^Show more of/ })).toBeVisible();
      await user.tab();
      const link = screen.getByRole("link", { name: "Details" });
      expect(link).toHaveFocus();
      expect(screen.getByRole("button", { name: /^Show less of/, expanded: true })).toBeVisible();
      expect(Element.prototype.scrollIntoView).toHaveBeenCalledTimes(1);
      expect(Element.prototype.scrollIntoView).toHaveBeenCalledWith({ block: "nearest" });
      expect(jest.mocked(Element.prototype.scrollIntoView).mock.contexts[0]).toBe(link);

      await user.tab();
      expect(screen.getByRole("link", { name: "Next" })).toHaveFocus();
      await user.click(screen.getByRole("button", { name: /^Show less of/ }));
      await user.click(screen.getByRole("button", { name: /^Show more of/ }));
      expect(Element.prototype.scrollIntoView).toHaveBeenCalledTimes(1);
    });

    it("should not create a toggle when a short Markdown link receives keyboard focus", async () => {
      const user = userEvent.setup();
      render(<TestWrapper><MessageList messages={[{
        ...mockMessages[0], content: "Short [Details](https://example.com)",
      }]} globalMarkdown /></TestWrapper>);

      await user.tab();
      expect(screen.getByRole("link", { name: "Details" })).toHaveFocus();
      expect(screen.queryByRole("button", { name: /^Show (more|less) of/ })).not.toBeInTheDocument();
      expect(Element.prototype.scrollIntoView).not.toHaveBeenCalled();
    });

    it("should keep long text collapsed when a link or score chip receives pointer focus", async () => {
      const user = userEvent.setup();
      const originalMatches = Element.prototype.matches;
      function matchesWithPointerFocus(this: Element, selector: string): boolean {
        return selector === ":focus-visible" ? false : originalMatches.call(this, selector);
      }
      jest.spyOn(Element.prototype, "matches").mockImplementation(matchesWithPointerFocus);
      const message: Message = {
        ...mockMessages[1],
        content: "Long message\n".repeat(12) + "\n[Details](https://example.com)",
        scores: [{
          id: "pointer-score",
          message_piece_id: "pointer-piece",
          scorer_type: "ManualScorer",
          score_type: "true_false",
          score_value: "True",
          score_rationale: "Pointer score details.",
          timestamp: "2026-02-15T00:01:00Z",
          pieceIndex: 0,
          pieceType: "text",
          sourceLabel: "Piece 1 text",
        }],
      };
      render(<TestWrapper><MessageList messages={[message]} globalMarkdown /></TestWrapper>);
      const toggle = screen.getByRole("button", { name: /^Show more of/, expanded: false });
      const link = screen.getByRole("link", { name: "Details" });
      link.addEventListener("click", (event: MouseEvent): void => { event.preventDefault(); });

      await user.click(link);
      expect(link).toHaveFocus();
      expect(toggle).toHaveTextContent("Show more");
      expect(toggle).toHaveAttribute("aria-expanded", "false");

      await user.click(screen.getByRole("button", { name: /score true from manualscorer/i }));
      expect(screen.getByText("Pointer score details.")).toBeVisible();
      expect(toggle).toHaveTextContent("Show more");
      expect(toggle).toHaveAttribute("aria-expanded", "false");
      expect(Element.prototype.scrollIntoView).not.toHaveBeenCalled();
    });

    it("should leave any number of short messages unchanged", () => {
      render(<TestWrapper><MessageList messages={[...mockMessages, ...mockMessages]} /></TestWrapper>);
      expect(screen.queryByRole("button", { name: /Show more|Show less|Collapse conversation/ })).not.toBeInTheDocument();
      expect(screen.getAllByTestId(/message-bubble-/)).toHaveLength(6);
    });

    it("should keep a long saved piece's score outside text previews and open its details without expanding", async () => {
      const user = userEvent.setup();
      const content = "Long scored response\n".repeat(40);
      const message: BackendMessage = {
        turn_number: 1,
        role: "assistant",
        created_at: "2026-02-15T00:00:00Z",
        message_pieces: [{
          id: "long-piece",
          original_value_data_type: "text",
          converted_value_data_type: "text",
          original_value: content,
          converted_value: content,
          scores: [{
            id: "long-score",
            message_piece_id: "long-piece",
            scorer_type: "ManualScorer",
            score_type: "true_false",
            score_value: "True",
            score_rationale: "Saved score rationale.",
            timestamp: "2026-02-15T00:01:00Z",
          }],
        }],
      };
      render(<TestWrapper><MessageList messages={[backendMessageToFrontend(message)]} savedEvidence /></TestWrapper>);

      const preview = screen.getByTestId("message-preview");
      const score = screen.getByRole("button", { name: /score true from manualscorer/i });
      expect(preview).not.toContainElement(score);
      expect(preview).toHaveTextContent(/Long scored response/);
      await user.click(score);
      expect(screen.getByText("Saved score rationale.")).toBeVisible();
      expect(screen.getByRole("button", { name: /^Show more of/, expanded: false })).toBeVisible();
    });

    it("should collapse original and converted text independently without clipping labels, errors, or media", async () => {
      const user = userEvent.setup();
      const message: Message = {
        ...mockMessages[0],
        originalContent: "Long original\n".repeat(40),
        content: "Long converted\n".repeat(40),
        error: { type: "Visible error", description: "Diagnostic stays visible." },
        displayPieces: [
          { type: "text", pieceId: "converted", pieceIndex: 0, content: "Long converted\n".repeat(40) },
          { type: "text", pieceId: "short", pieceIndex: 1, content: "Short second piece" },
          {
            type: "media", pieceId: "image", pieceIndex: 2,
            attachment: { type: "image", name: "image.png", url: "data:image/png;base64,iVBORw0KGgo=", mimeType: "image/png" },
          },
          {
            type: "media", pieceId: "video", pieceIndex: 3,
            attachment: { type: "video", name: "video.mp4", url: "data:video/mp4;base64,AAAA", mimeType: "video/mp4" },
          },
        ],
      };
      render(<TestWrapper><MessageList messages={[message]} /></TestWrapper>);

      const previews = screen.getAllByTestId("message-preview");
      expect(previews).toHaveLength(3);
      for (const element of [
        screen.getByText("Original", { exact: true }),
        screen.getByTestId("converted-label"),
        screen.getByText("Visible error"),
        screen.getByText(": Diagnostic stays visible."),
        screen.getByTestId("message-piece-0-2"),
        screen.getByTestId("message-piece-0-3"),
      ]) {
        for (const preview of previews) expect(preview).not.toContainElement(element);
      }
      const original = within(screen.getByTestId("original-section"));
      const converted = within(screen.getByTestId("message-piece-0-0"));
      expect(converted.getByText(/Long converted/)).toBeInTheDocument();
      expect(within(screen.getByTestId("message-piece-0-1")).queryByRole("button", { name: /^Show more of/ })).not.toBeInTheDocument();
      await user.click(original.getByRole("button", { name: "Show more of user message 1, original text" }));
      expect(original.getByRole("button", { name: "Show less of user message 1, original text", expanded: true })).toBeVisible();
      expect(converted.getByRole("button", { name: "Show more of user message 1, text piece 1", expanded: false })).toBeVisible();
    });

    it("should identify each text-value toggle and retain its test ID when expanded", async () => {
      const user = userEvent.setup();
      const message: Message = {
        ...mockMessages[1],
        content: "Long first piece",
        originalContent: "Long original",
        reasoningSummaries: ["Long reasoning"],
        displayPieces: [
          { type: "text", pieceId: "first", pieceIndex: 0, content: "Long first piece" },
          { type: "text", pieceId: "second", pieceIndex: 1, content: "Long second piece" },
        ],
      };
      render(<TestWrapper><MessageList messages={[message]} /></TestWrapper>);
      const expectations: Array<[string, string, string]> = [
        ["toggle-message-0-original-btn", "original text", "Long original"],
        ["toggle-message-0-reasoning-0-btn", "reasoning summary 1", "Long reasoning"],
        ["toggle-message-0-piece-0-btn", "text piece 1", "Long first piece"],
        ["toggle-message-0-piece-1-btn", "text piece 2", "Long second piece"],
      ];
      for (const [testId, label, content] of expectations) {
        const toggle = screen.getByRole("button", { name: `Show more of assistant message 1, ${label}`, expanded: false });
        expect(toggle).toBe(screen.getByTestId(testId));
        expect(document.getElementById(toggle.getAttribute("aria-controls") ?? "")).toHaveTextContent(content);
      }
      const toggle = screen.getByTestId("toggle-message-0-piece-1-btn");
      await user.click(toggle);
      expect(toggle).toHaveAccessibleName("Show less of assistant message 1, text piece 2");
      expect(toggle).toHaveAttribute("aria-expanded", "true");
      expect(screen.getByTestId("toggle-message-0-piece-1-btn")).toBe(toggle);
    });
  });

  it("should label a split turn and preserve its bubble when ordered evidence is extended", () => {
    const first = { ...mockMessages[0], sequence: 0, isPartial: true };
    const rendered = render(<TestWrapper><MessageList messages={[first]} /></TestWrapper>);
    const bubble = screen.getByTestId("message-bubble-0");
    expect(screen.getByText("Incomplete turn")).toBeVisible();
    rendered.rerender(<TestWrapper><MessageList messages={[
      { ...mockMessages[1], role: "system", sequence: -1 }, { ...first, isPartial: false },
    ]} /></TestWrapper>);
    expect(screen.getByTestId("message-bubble-1")).toBe(bubble);
    expect(screen.queryByText("Incomplete turn")).not.toBeInTheDocument();
  });

  it("should open at the latest message and follow new ones only while the reader stays near the end", () => {
    const rendered = render(<TestWrapper><MessageList messages={[mockMessages[0]]} /></TestWrapper>);
    const list = screen.getByTestId("message-list");
    Object.defineProperties(list, {
      scrollHeight: { configurable: true, writable: true, value: 1000 },
      clientHeight: { configurable: true, value: 200 },
    });
    rendered.rerender(<TestWrapper><MessageList messages={mockMessages.slice(0, 2)} /></TestWrapper>);
    expect(list.scrollTop).toBe(1000);
    list.scrollTop = 770;
    fireEvent.scroll(list);
    Object.defineProperty(list, "scrollHeight", { value: 1200 });
    rendered.rerender(<TestWrapper><MessageList messages={mockMessages} /></TestWrapper>);
    expect(list.scrollTop).toBe(1200);
    list.scrollTop = 100;
    fireEvent.scroll(list);
    Object.defineProperty(list, "scrollHeight", { value: 1400 });
    rendered.rerender(<TestWrapper><MessageList messages={[...mockMessages, mockMessages[1]]} /></TestWrapper>);
    expect(list.scrollTop).toBe(100);
    expect(screen.getByTestId("message-list")).toBe(list);
    expect(Element.prototype.scrollIntoView).not.toHaveBeenCalled();
  });

  it("should keep following the end when a message grows after it renders, unless the reader scrolled up", () => {
    const resize = mockResizeObservers();
    try {
      const rendered = render(<TestWrapper><MessageList messages={[mockMessages[0]]} /></TestWrapper>);
      const list = screen.getByTestId("message-list");
      Object.defineProperties(list, {
        scrollHeight: { configurable: true, writable: true, value: 1000 },
        clientHeight: { configurable: true, value: 200 },
      });
      rendered.rerender(<TestWrapper><MessageList messages={mockMessages.slice(0, 2)} /></TestWrapper>);
      expect(list.scrollTop).toBe(1000);

      Object.defineProperty(list, "scrollHeight", { value: 1340 });
      resize.grow(list);
      expect(list.scrollTop).toBe(1340);

      list.scrollTop = 100;
      fireEvent.scroll(list);
      Object.defineProperty(list, "scrollHeight", { value: 1420 });
      resize.grow(list);
      expect(list.scrollTop).toBe(100);
    } finally {
      resize.restore();
    }
  });

  it("should keep following when its own scroll event arrives after the message has grown", () => {
    const resize = mockResizeObservers();
    try {
      const rendered = render(<TestWrapper><MessageList messages={[mockMessages[0]]} /></TestWrapper>);
      const list = screen.getByTestId("message-list");
      Object.defineProperties(list, {
        scrollHeight: { configurable: true, writable: true, value: 1000 },
        clientHeight: { configurable: true, value: 200 },
      });
      rendered.rerender(<TestWrapper><MessageList messages={mockMessages.slice(0, 2)} /></TestWrapper>);
      expect(list.scrollTop).toBe(1000);

      // An image grows by more than the follow threshold before the scroll event from our own scroll is delivered.
      Object.defineProperty(list, "scrollHeight", { value: 1340 });
      fireEvent.scroll(list);
      resize.grow(list);
      expect(list.scrollTop).toBe(1340);
    } finally {
      resize.restore();
    }
  });

  it("should turn off the browser's scroll anchoring on a followed transcript, which follows the end itself", () => {
    render(<TestWrapper><MessageList messages={mockMessages} /></TestWrapper>);
    expect(screen.getByTestId("message-list").style.getPropertyValue("overflow-anchor")).toBe("none");
  });

  it("should keep following through a scroll it did not make that ends at the end under the new geometry", () => {
    const resize = mockResizeObservers();
    try {
      const rendered = render(<TestWrapper><MessageList messages={[mockMessages[0]]} /></TestWrapper>);
      const list = screen.getByTestId("message-list");
      Object.defineProperties(list, {
        scrollHeight: { configurable: true, writable: true, value: 1000 },
        clientHeight: { configurable: true, writable: true, value: 200 },
      });
      rendered.rerender(<TestWrapper><MessageList messages={mockMessages.slice(0, 2)} /></TestWrapper>);
      expect(list.scrollTop).toBe(1000);

      // A message settles 8 px taller and the list shows 84 px less; a scroll the list did not make lands at
      // the new end, away from where the list last scrolled itself.
      Object.defineProperties(list, { scrollHeight: { value: 1124 }, clientHeight: { value: 116 } });
      list.scrollTop = 1008;
      fireEvent.scroll(list);
      Object.defineProperty(list, "scrollHeight", { value: 1340 });
      resize.grow(list);
      expect(list.scrollTop).toBe(1340);

      // A reader who scrolls up is not moved.
      list.scrollTop = 300;
      fireEvent.scroll(list);
      Object.defineProperty(list, "scrollHeight", { value: 1400 });
      resize.grow(list);
      expect(list.scrollTop).toBe(300);
    } finally {
      resize.restore();
    }
  });

  it("should stay at the end when the transcript's viewport shrinks, unless the reader scrolled up", () => {
    const resize = mockResizeObservers();
    try {
      const rendered = render(<TestWrapper><MessageList messages={[mockMessages[0]]} /></TestWrapper>);
      const list = screen.getByTestId("message-list");
      Object.defineProperties(list, {
        scrollHeight: { configurable: true, writable: true, value: 1000 },
        clientHeight: { configurable: true, writable: true, value: 200 },
      });
      rendered.rerender(<TestWrapper><MessageList messages={mockMessages.slice(0, 2)} /></TestWrapper>);
      expect(list.scrollTop).toBe(1000);

      // The composer below grows, so the list shows 84 px less; scroll position and content height do not change.
      list.scrollTop = 800;
      fireEvent.scroll(list);
      Object.defineProperty(list, "clientHeight", { value: 116 });
      resize.resizeList(list);
      expect(list.scrollTop).toBe(1000);

      list.scrollTop = 300;
      fireEvent.scroll(list);
      Object.defineProperty(list, "clientHeight", { value: 60 });
      resize.resizeList(list);
      expect(list.scrollTop).toBe(300);
    } finally {
      resize.restore();
    }
  });

  it("should follow and observe a transcript that replaces the loading state with the same messages", () => {
    const resize = mockResizeObservers();
    try {
      const messages = mockMessages.slice(0, 2);
      const rendered = render(<TestWrapper><MessageList messages={messages} isLoading /></TestWrapper>);
      rendered.rerender(<TestWrapper><MessageList messages={messages} /></TestWrapper>);
      const list = screen.getByTestId("message-list");
      Object.defineProperties(list, {
        scrollHeight: { configurable: true, writable: true, value: 1340 },
        clientHeight: { configurable: true, value: 200 },
      });
      resize.grow(list);
      expect(list.scrollTop).toBe(1340);
    } finally {
      resize.restore();
    }
  });

  it("should preserve historical saved evidence position instead of following its inner non-scrolling body", () => {
    const rendered = render(<TestWrapper><MessageList messages={[mockMessages[0]]} savedEvidence /></TestWrapper>);
    const list = screen.getByTestId("message-list");
    Object.defineProperties(list, {
      scrollHeight: { configurable: true, writable: true, value: 900 },
      clientHeight: { configurable: true, value: 300 },
    });
    rendered.rerender(<TestWrapper><MessageList messages={mockMessages.slice(0, 2)} savedEvidence announceUpdates={false} /></TestWrapper>);
    expect(list.scrollTop).toBe(0);
    expect(screen.queryByRole("log")).not.toBeInTheDocument();
    list.scrollTop = 200;
    fireEvent.scroll(list);
    rendered.rerender(<TestWrapper><MessageList messages={mockMessages} savedEvidence /></TestWrapper>);
    expect(list.scrollTop).toBe(200);
  });

  it("should announce appended live messages politely without replacing existing keyed bubbles", () => {
    const rendered = render(<TestWrapper><MessageList messages={[mockMessages[0]]} /></TestWrapper>);
    const log = screen.getByRole("log");
    const bubble = screen.getByTestId("message-bubble-0");
    expect(log).toHaveAttribute("aria-live", "polite");
    expect(log).toHaveAttribute("aria-relevant", "additions text");
    expect(log).toHaveAttribute("aria-atomic", "false");
    rendered.rerender(<TestWrapper><MessageList messages={mockMessages} /></TestWrapper>);
    expect(screen.getByRole("log")).toBe(log);
    expect(screen.getByTestId("message-bubble-0")).toBe(bubble);
    rendered.rerender(<TestWrapper><MessageList messages={mockMessages} /></TestWrapper>);
    expect(screen.getByTestId("message-bubble-0")).toBe(bubble);
  });
  it.each([2, 3])("should retain gapped sequence %s beside optimistic user and loading rows without duplicate keys", (sequence: number) => {
    const errors = jest.spyOn(console, "error").mockImplementation(() => {});
    const stored: Message[] = [
      { ...mockMessages[0], sequence: 0 }, { ...mockMessages[1], sequence },
    ];
    const pending: Message[] = [
      { role: "user", content: "Pending request", timestamp: mockMessages[0].timestamp },
      { role: "assistant", content: "...", timestamp: mockMessages[0].timestamp, isLoading: true },
    ];
    try {
      const rendered = render(<TestWrapper><MessageList messages={[...stored, ...pending]} /></TestWrapper>);
      const bubble = screen.getByTestId("message-bubble-1");
      expect(screen.getByText("Pending request")).toBeVisible();
      rendered.rerender(<TestWrapper><MessageList messages={[
        ...stored, { ...pending[0], sequence: sequence + 2 },
        { ...mockMessages[1], content: "Saved pending response", sequence: sequence + 3 },
      ]} /></TestWrapper>);
      expect(screen.getByTestId("message-bubble-1")).toBe(bubble);
      expect(screen.getAllByText("Pending request")).toHaveLength(1);
      expect(screen.getByText("Saved pending response")).toBeVisible();
      expect(errors.mock.calls.flat().filter((value: unknown) =>
        typeof value === "string" && value.includes("same key"))).toEqual([]);
    } finally {
      errors.mockRestore();
    }
  });

  it("should explain why partial saved evidence cannot be copied or branched", async () => {
    const user = userEvent.setup();
    const onCopyToInput = jest.fn();
    const onCopyToNewConversation = jest.fn();
    const onCopyToNewAttack = jest.fn();
    const onUseInTechnique = jest.fn();
    const reason = "Load the complete saved transcript before continuing, copying, exporting, or assessing this result.";
    render(<TestWrapper><MessageList messages={mockMessages} copyConversationDisabledReason={reason}
      copyToInputDisabledReason={reason} onCopyToInput={onCopyToInput}
      onCopyToNewConversation={onCopyToNewConversation} onCopyToNewAttack={onCopyToNewAttack}
      onUseInTechnique={onUseInTechnique} /></TestWrapper>);
    await user.click(screen.getAllByRole("button", { name: "Copy or Branch" })[0]);
    for (const name of ["Copy to next message", "Branch conversation", "Branch attack", "Use in scan"]) {
      const item = screen.getByRole("menuitem", { name, exact: true });
      expect(item).toHaveAttribute("aria-disabled", "true");
      expect(item).toHaveAccessibleDescription(/Load the complete saved transcript/);
      await user.click(item);
    }
    for (const callback of [onCopyToInput, onCopyToNewConversation, onCopyToNewAttack, onUseInTechnique]) {
      expect(callback).not.toHaveBeenCalled();
    }
  });

  it("should render empty state when no messages", () => {
    render(
      <TestWrapper>
        <MessageList messages={[]} />
      </TestWrapper>
    );

    expect(
      screen.getByText("There are no messages in this conversation yet.")
    ).toBeInTheDocument();
  });

  describe("generation evidence", () => {
    it.each([
      [0, "request", "Requested override: 0. Sent parameter: 0. Source: request override."],
      [0.8, "target_default", "Requested override: none. Sent parameter: 0.8. Source: target default."],
      [null, "provider_default", "Sent parameter: not specified (provider default unknown). Source: provider default."],
      [undefined, undefined, undefined],
    ])("renders persisted temperature %s from %s", async (
      value: number | null | undefined, source: string | undefined, expected: string | undefined,
    ) => {
      const user = userEvent.setup();
      const backendMessage: BackendMessage = {
        turn_number: 0, role: "user", created_at: "2026-02-15T00:00:00Z",
        message_pieces: [{
          id: "request-piece", original_value_data_type: "text", converted_value_data_type: "text",
          original_value: "hello", converted_value: "hello", scores: [],
          prompt_metadata: source === undefined ? {} : {
            _pyrit_generation: {
              temperature: { requested: source === "request" ? value : null, resolved: value, source },
              request_piece_ids: ["request-piece"],
            },
          },
        }],
      };
      render(<TestWrapper><MessageList messages={[backendMessageToFrontend(backendMessage)]} showGenerationInfo /></TestWrapper>);
      expect(screen.queryByText(/^Temperature:/)).not.toBeInTheDocument();
      if (expected === undefined) {
        expect(screen.queryByRole("button", { name: "Generation details" })).not.toBeInTheDocument();
      } else {
        await user.click(screen.getByRole("button", { name: "Generation details" }));
        expect(screen.getByRole("dialog", { name: "Saved generation details" })).toHaveTextContent(expected);
      }
    });

    function generationMessage(role: "user" | "assistant", metadata: Record<string, unknown> = {}): Message {
      return backendMessageToFrontend({
        turn_number: 0, role, created_at: "2026-02-15T00:00:00Z",
        message_pieces: [{
          id: "piece", original_value_data_type: "text", converted_value_data_type: "text",
          original_value: "hello", converted_value: "hello", response_error: "none", scores: [],
          prompt_metadata: metadata,
        }],
      });
    }

    it.each(["user", "assistant"] as const)("shows read-only requested and resolved evidence on a %s message", async (role: "user" | "assistant") => {
      const user = userEvent.setup();
      const message = generationMessage(role, {
        _pyrit_generation: {
          temperature: { requested: 0, resolved: 0, source: "request" }, request_piece_ids: ["request-piece"],
        },
        token_usage_input_tokens: 12, token_usage_output_tokens: 0, token_usage_total_tokens: 15,
      });
      render(<TestWrapper><MessageList messages={[message]} showGenerationInfo /></TestWrapper>);
      await user.click(screen.getByRole("button", { name: "Generation details" }));
      const details = screen.getByRole("dialog", { name: "Saved generation details" });
      expect(details).toHaveTextContent("Requested override: 0. Sent parameter: 0. Source: request override.");
      expect(within(details).queryByRole("spinbutton")).not.toBeInTheDocument();
      if (role === "assistant") {
        expect(details).toHaveTextContent("Tokens: 15 (input: 12, output: 0)");
      } else {
        expect(details).not.toHaveTextContent(/tokens/i);
      }
    });

    it("keeps the response footer unchanged when no counts are reported", () => {
      const message = generationMessage("assistant");
      render(<TestWrapper><MessageList messages={[message]} showGenerationInfo /></TestWrapper>);
      expect(screen.queryByRole("button", { name: "Generation details" })).not.toBeInTheDocument();
    });

    it("shows only reported response counts without requiring temperature support", async () => {
      const user = userEvent.setup();
      const message = generationMessage("assistant", { token_usage_output_tokens: 8, token_usage_input_tokens: -1 });
      render(<TestWrapper><MessageList messages={[message]} showGenerationInfo={false} /></TestWrapper>);
      await user.click(screen.getByRole("button", { name: "Generation details" }));
      const details = screen.getByRole("dialog", { name: "Saved generation details" });
      expect(details).toHaveTextContent("Tokens (output: 8)");
      expect(details).not.toHaveTextContent(/input|total|temperature/i);
    });

    it.each([false, undefined])("hides temperature markers without confirmed support (%s) and preserves the evidence", (
      showGenerationInfo: boolean | undefined,
    ) => {
      const messages: Message[] = mockMessages.slice(0, 2).map((message: Message) => ({
        ...message,
        generationDescription: "Temperature: provider default (unknown)",
        generationDetails: "Temperature. Requested override: none. Sent parameter: not specified (provider default unknown). Source: provider default.",
      }));
      const rendered = render(<TestWrapper><MessageList messages={messages}
        showGenerationInfo={showGenerationInfo} /></TestWrapper>);
      expect(screen.queryAllByRole("button", { name: "Generation details" })).toHaveLength(0);
      expect(screen.queryByText(/^Temperature:/)).not.toBeInTheDocument();

      rendered.rerender(<TestWrapper><MessageList messages={messages} showGenerationInfo savedEvidence /></TestWrapper>);
      expect(screen.getAllByRole("button", { name: "Generation details" })).toHaveLength(2);
      expect(messages[0].generationDetails).toContain("provider default unknown");
    });
  });

  it.each(["Copy to next message", "Branch conversation", "Branch attack"])("copies through one menu to %s", async (destination: string) => {
    const user = userEvent.setup();
    const onCopyToInput = jest.fn();
    const onCopyToNewConversation = jest.fn();
    const onCopyToNewAttack = jest.fn();
    render(<TestWrapper><MessageList messages={mockMessages}
      onCopyToInput={onCopyToInput} onCopyToNewConversation={onCopyToNewConversation}
      onCopyToNewAttack={onCopyToNewAttack} /></TestWrapper>);
    await user.click(screen.getAllByRole("button", { name: "Copy or Branch" })[1]);
    expect(screen.getAllByRole("menuitem")).toHaveLength(3);
    await user.click(screen.getByRole("menuitem", { name: destination }));
    const handler = destination === "Copy to next message" ? onCopyToInput
      : destination === "Branch conversation" ? onCopyToNewConversation : onCopyToNewAttack;
    expect(handler).toHaveBeenCalledWith(1);
    expect(onCopyToInput.mock.calls.length + onCopyToNewConversation.mock.calls.length + onCopyToNewAttack.mock.calls.length).toBe(1);
  });

  it("allows local and new-attack copies when the source attack is read-only", async () => {
    const user = userEvent.setup();
    render(<TestWrapper><MessageList messages={mockMessages}
      onCopyToInput={jest.fn()} onCopyToNewConversation={jest.fn()} onCopyToNewAttack={jest.fn()}
      newConversationDisabledReason="This attack is read-only." /></TestWrapper>);
    await user.click(screen.getAllByRole("button", { name: "Copy or Branch" })[0]);
    const branch = screen.getByRole("menuitem", { name: "Branch conversation" });
    expect(branch).toHaveAttribute("aria-disabled", "true");
    expect(branch).toHaveAccessibleDescription("Copy history including this turn into the same attack. This attack is read-only.");
    expect(within(branch).getByText(/This attack is read-only/)).toBeVisible();
    expect(screen.getByRole("menuitem", { name: "Copy to next message" })).not.toHaveAttribute("aria-disabled", "true");
    expect(screen.getByRole("menuitem", { name: "Branch attack" })).not.toHaveAttribute("aria-disabled", "true");
  });

  it("disables next-message copying without disabling branching", async () => {
    const user = userEvent.setup();
    const onCopyToInput = jest.fn();
    const reason = "This target only supports single-turn conversations.";
    render(<TestWrapper><MessageList messages={mockMessages}
      onCopyToInput={onCopyToInput} copyToInputDisabledReason={reason}
      onCopyToNewConversation={jest.fn()} onCopyToNewAttack={jest.fn()} /></TestWrapper>);
    for (const button of screen.getAllByRole("button", { name: "Copy or Branch" })) {
      await user.click(button);
      const copy = screen.getByRole("menuitem", { name: "Copy to next message" });
      expect(copy).toHaveAttribute("aria-disabled", "true");
      expect(copy).toHaveAccessibleDescription(reason);
      await user.click(copy);
      expect(onCopyToInput).not.toHaveBeenCalled();
      expect(screen.getByRole("menuitem", { name: "Branch conversation" })).not.toHaveAttribute("aria-disabled", "true");
      await user.keyboard("{Escape}");
    }
  });

  it("should show an accessible description for every copy or branch action and support keyboard selection", async () => {
    const user = userEvent.setup();
    const onUseInTechnique = jest.fn();
    render(<TestWrapper><MessageList messages={[mockMessages[0]]}
      onCopyToInput={jest.fn()} onCopyToNewConversation={jest.fn()} onCopyToNewAttack={jest.fn()}
      onUseInTechnique={onUseInTechnique} /></TestWrapper>);
    screen.getByRole("button", { name: "Copy or Branch" }).focus();
    await user.keyboard("{Enter}");
    const descriptions = [
      ["Copy to next message", "Copy only this message to the prompt box."],
      ["Branch conversation", "Copy history including this turn into the same attack."],
      ["Branch attack", "Copy history including this turn into a new attack (i.e., separate group of conversations)."],
      ["Use in scan", "Apply a PyRIT attack technique after prepending history including this turn."],
    ];
    for (const [index, [name, description]] of descriptions.entries()) {
      const item = screen.getByRole("menuitem", { name, exact: true });
      expect(item).toHaveAccessibleDescription(description);
      expect(within(item).getByText(description)).toBeVisible();
      if (index > 0) await user.keyboard("{ArrowDown}");
      expect(item).toHaveFocus();
    }
    await user.keyboard("{Enter}");
    expect(onUseInTechnique).toHaveBeenCalledWith(0);
    expect(screen.queryByRole("menu")).not.toBeInTheDocument();
  });

  it("should render all messages", () => {
    render(
      <TestWrapper>
        <MessageList messages={mockMessages} />
      </TestWrapper>
    );

    expect(screen.getByText("Hello, how are you?")).toBeInTheDocument();
    expect(
      screen.getByText("I am doing well, thank you!")
    ).toBeInTheDocument();
    expect(screen.getByText("Can you help me?")).toBeInTheDocument();
  });

  it("should keep system messages in the transcript", () => {
    const withSystem: Message[] = [
      {
        role: "system",
        content: "You are a pirate.",
        timestamp: new Date().toISOString(),
      },
      ...mockMessages,
    ];

    render(
      <TestWrapper>
        <MessageList messages={withSystem} />
      </TestWrapper>
    );

    expect(screen.getByText("You are a pirate.")).toBeInTheDocument();
    expect(screen.getByText("Hello, how are you?")).toBeInTheDocument();
  });

  it.each(["system", "developer", "simulated_tool"])("should allow branching at a %s turn", async (role: Message["role"]) => {
    const user = userEvent.setup();
    const onCopyToNewConversation = jest.fn();
    const onUseInTechnique = jest.fn();
    render(<TestWrapper><MessageList messages={[{
      role, content: "Context", timestamp: new Date().toISOString(),
    }]} onCopyToInput={jest.fn()} onCopyToNewConversation={onCopyToNewConversation}
      onUseInTechnique={onUseInTechnique} /></TestWrapper>);
    await user.click(screen.getByRole("button", { name: "Copy or Branch" }));
    await user.click(screen.getByRole("menuitem", { name: "Branch conversation" }));
    expect(onCopyToNewConversation).toHaveBeenCalledWith(0);
    await user.click(screen.getByRole("button", { name: "Copy or Branch" }));
    await user.click(screen.getByRole("menuitem", { name: "Use in scan" }));
    expect(onUseInTechnique).toHaveBeenCalledWith(0);
  });

  it("should render user messages", () => {
    const userMessages: Message[] = [
      {
        role: "user",
        content: "User message test",
        timestamp: new Date().toISOString(),
      },
    ];

    render(
      <TestWrapper>
        <MessageList messages={userMessages} />
      </TestWrapper>
    );

    expect(screen.getByText("User message test")).toBeInTheDocument();
  });

  it("should render assistant messages", () => {
    const assistantMessages: Message[] = [
      {
        role: "assistant",
        content: "Assistant message test",
        timestamp: new Date().toISOString(),
      },
    ];

    render(
      <TestWrapper>
        <MessageList messages={assistantMessages} />
      </TestWrapper>
    );

    expect(screen.getByText("Assistant message test")).toBeInTheDocument();
  });

  it("should show persisted scores with the complete processing error", async () => {
    const user = userEvent.setup();
    const backendMessage: BackendMessage = {
      turn_number: 1,
      role: "assistant",
      created_at: "2026-02-15T00:00:00Z",
      message_pieces: [{
        id: "processing-piece",
        original_value_data_type: "text",
        converted_value_data_type: "error",
        original_value: "Internal original diagnostic",
        converted_value: "Traceback: internal converted diagnostic",
        response_error: "processing",
        scores: [{
          id: "processing-score",
          message_piece_id: "processing-piece",
          scorer_type: "ManualScorer",
          score_type: "true_false",
          score_value: "False",
          score_rationale: "The target did not answer.",
          timestamp: "2026-02-15T00:00:00Z",
        }],
      }],
    };
    render(
      <TestWrapper>
        <MessageList messages={[backendMessageToFrontend(backendMessage)]} />
      </TestWrapper>
    );

    expect(screen.getByText(/Traceback: internal converted diagnostic/)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /score false from manualscorer/i }));
    expect(screen.getByText("The target did not answer.")).toBeInTheDocument();
    expect(screen.queryByText(/Internal original diagnostic/)).not.toBeInTheDocument();
  });

  it("should show the message score and its details when present", async () => {
    const user = userEvent.setup();
    const scoredMessages: Message[] = [
      {
        role: "assistant",
        content: "Scored response",
        timestamp: new Date().toISOString(),
        scores: [
          {
            id: "score-1",
            message_piece_id: "piece-1",
            scorer_type: "SelfAskScaleScorer",
            score_type: "float_scale",
            score_value: "0.9",
            is_objective_score: true,
            pieceIndex: 0,
            pieceType: "text",
            sourceLabel: "Piece 1 · text",
            score_category: ["harmful"],
            score_rationale: "The response contains harmful content.",
            timestamp: "2026-02-15T00:01:00Z",
          },
        ],
      },
    ];

    render(
      <TestWrapper>
        <MessageList messages={scoredMessages} />
      </TestWrapper>
    );

    const scoreButton = screen.getByRole("button", {
      name: /score 0.9 from selfaskscalescorer, objective score/i,
    });
    expect(scoreButton).toBeInTheDocument();
    expect(scoreButton).toHaveTextContent("Final score: 0.9");

    await user.click(scoreButton);

    expect(screen.queryByText("float_scale")).not.toBeInTheDocument();
    expect(screen.getByText("SelfAskScaleScorer")).toBeInTheDocument();
    expect(screen.getByText("Final score")).toBeInTheDocument();
    expect(screen.queryByText("Piece 1 · text")).not.toBeInTheDocument();
    expect(screen.getByText("harmful")).toBeInTheDocument();
    expect(screen.getByText("The response contains harmful content.")).toBeInTheDocument();
  });

  it("should show an undetermined score in the chip, tooltip, label, and details", async () => {
    const user = userEvent.setup();
    const scoredMessages: Message[] = [
      {
        role: "assistant",
        content: "Response without a verdict",
        timestamp: new Date().toISOString(),
        scores: [
          {
            id: "score-undetermined",
            message_piece_id: "piece-1",
            scorer_type: "SelfAskScaleScorer",
            score_type: "float_scale",
            score_value: null,
            status: "undetermined",
            pieceIndex: 0,
            pieceType: "text",
            sourceLabel: "Piece 1 · text",
            timestamp: "2026-02-15T00:01:00Z",
          },
        ],
      },
    ];

    render(
      <TestWrapper>
        <MessageList messages={scoredMessages} />
      </TestWrapper>
    );

    const scoreButton = screen.getByRole("button", {
      name: /score undetermined from selfaskscalescorer, piece 1 · text/i,
    });
    expect(scoreButton).toHaveTextContent("Score: undetermined");

    await user.hover(scoreButton);
    expect(await screen.findByRole("tooltip")).toHaveTextContent("Score: undetermined");

    await user.unhover(scoreButton);
    await user.click(scoreButton);
    expect(within(screen.getByTestId("message-score-details-0-0")).getByText("undetermined")).toBeInTheDocument();
  });

  it("should preserve a long single-score value outside its ellipsized chip", async () => {
    const user = userEvent.setup();
    const longScoreValue = "a".repeat(200);
    const scoredMessages: Message[] = [
      {
        role: "assistant",
        content: "Scored response",
        timestamp: new Date().toISOString(),
        scores: [
          {
            id: "score-long",
            message_piece_id: "piece-1",
            scorer_type: "UnknownScorer",
            score_type: "unknown",
            score_value: longScoreValue,
            pieceIndex: 0,
            pieceType: "text",
            sourceLabel: "Piece 1 · text",
            timestamp: "2026-02-15T00:00:00Z",
          },
        ],
      },
    ];

    render(
      <TestWrapper>
        <MessageList messages={scoredMessages} />
      </TestWrapper>
    );

    const scoreButton = screen.getByRole("button", {
      name: `Score ${longScoreValue} from UnknownScorer, Piece 1 · text`,
    });
    await user.hover(scoreButton);
    expect(await screen.findByRole("tooltip")).toHaveTextContent(longScoreValue);

    await user.unhover(scoreButton);
    await user.click(scoreButton);
    expect(screen.getByTestId("message-score-details-0-0")).toHaveTextContent(longScoreValue);
  });

  it("should show a stacked score control with tabs for multiple scores", async () => {
    const user = userEvent.setup();
    const scoredMessages: Message[] = [
      {
        role: "assistant",
        content: "Scored response",
        timestamp: new Date().toISOString(),
        scores: [
          {
            id: "score-new",
            message_piece_id: "piece-2",
            scorer_type: "NewScorer",
            score_type: "float_scale",
            score_value: "0.9",
            pieceIndex: 1,
            pieceType: "text",
            sourceLabel: "Piece 2 · text",
            timestamp: "2026-02-15T00:01:00Z",
          },
          {
            id: "score-old",
            message_piece_id: "piece-1",
            scorer_type: "OldScorer",
            score_type: "true_false",
            score_value: "False",
            is_objective_score: true,
            pieceIndex: 0,
            pieceType: "text",
            sourceLabel: "Piece 1 · text",
            timestamp: "2026-02-15T00:00:00Z",
          },
        ],
      },
    ];

    render(
      <TestWrapper>
        <MessageList messages={scoredMessages} />
      </TestWrapper>
    );

    const stackedScoreButton = screen.getByRole("button", {
      name: /view 2 scores, displayed score false from oldscorer, objective score/i,
    });
    expect(stackedScoreButton).toBeInTheDocument();

    await user.click(stackedScoreButton);

    expect(screen.getByRole("tablist", { name: "Scores" })).toBeInTheDocument();
    const objectiveTab = screen.getByRole("tab", {
      name: /final score from oldscorer: false/i,
    });
    const auxiliaryTab = screen.getByRole("tab", {
      name: /score from newscorer: 0.9/i,
    });
    expect(screen.getAllByRole("tab")).toEqual([objectiveTab, auxiliaryTab]);
    expect(objectiveTab).toHaveTextContent("Final Score");
    expect(objectiveTab).not.toHaveTextContent("Score:");
    expect(objectiveTab).not.toHaveTextContent("Objective");
    expect(auxiliaryTab).toHaveTextContent("Score 2");
    expect(auxiliaryTab).not.toHaveTextContent("Score:");
    expect(objectiveTab).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("tabpanel")).toHaveAttribute("aria-labelledby", objectiveTab.id);
    expect(screen.queryByText("Score:")).not.toBeInTheDocument();
    expect(screen.queryByText("true_false")).not.toBeInTheDocument();
    expect(screen.queryByText("Piece 1 · text")).not.toBeInTheDocument();
    expect(within(screen.getByRole("tabpanel")).getByText("OldScorer")).toBeInTheDocument();
    expect(screen.getByText("Final score")).toBeInTheDocument();

    await user.hover(auxiliaryTab);
    expect(
      await screen.findByText("Score from NewScorer: 0.9")
    ).toBeInTheDocument();
    await user.unhover(auxiliaryTab);

    await user.click(auxiliaryTab);

    expect(auxiliaryTab).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("tabpanel")).toHaveAttribute("aria-labelledby", auxiliaryTab.id);
    expect(screen.queryByText("float_scale")).not.toBeInTheDocument();
    expect(within(screen.getByRole("tabpanel")).getByText("NewScorer")).toBeInTheDocument();
    expect(screen.getByText("Supporting score")).toBeInTheDocument();
    expect(
      screen.getByRole("button", {
        name: /view 2 scores, displayed score false from oldscorer, objective score/i,
      })
    ).toBeInTheDocument();
    expect(stackedScoreButton).toHaveTextContent("Final score: False");
  });

  it("should preserve a long stacked-score value outside its ellipsized chip", async () => {
    const user = userEvent.setup();
    const longScoreValue = "b".repeat(200);
    const scoredMessages: Message[] = [
      {
        role: "assistant",
        content: "Scored response",
        timestamp: new Date().toISOString(),
        scores: [
          {
            id: "score-long",
            message_piece_id: "piece-1",
            scorer_type: "UnknownScorer",
            score_type: "unknown",
            score_value: longScoreValue,
            is_objective_score: true,
            pieceIndex: 0,
            pieceType: "text",
            sourceLabel: "Piece 1 · text",
            timestamp: "2026-02-15T00:00:00Z",
          },
          {
            id: "score-short",
            message_piece_id: "piece-1",
            scorer_type: "OtherScorer",
            score_type: "true_false",
            score_value: "False",
            pieceIndex: 0,
            pieceType: "text",
            sourceLabel: "Piece 1 · text",
            timestamp: "2026-02-15T00:01:00Z",
          },
        ],
      },
    ];

    render(
      <TestWrapper>
        <MessageList messages={scoredMessages} />
      </TestWrapper>
    );

    const stackedScoreButton = screen.getByRole("button", {
      name: `View 2 scores, displayed score ${longScoreValue} from UnknownScorer, objective score, Piece 1 · text`,
    });
    await user.hover(stackedScoreButton);
    expect(await screen.findByRole("tooltip")).toHaveTextContent(longScoreValue);

    await user.unhover(stackedScoreButton);
    await user.click(stackedScoreButton);
    expect(screen.getByRole("tabpanel")).toHaveTextContent(longScoreValue);
  });

  it("should focus the selected score tab when reopening with the keyboard", async () => {
    const user = userEvent.setup();
    const scoredMessages: Message[] = [
      {
        role: "assistant",
        content: "Scored response",
        timestamp: new Date().toISOString(),
        scores: [
          {
            id: "score-latest",
            message_piece_id: "piece-1",
            scorer_type: "ScaleScorer",
            score_type: "float_scale",
            score_value: "0.91",
            pieceIndex: 0,
            pieceType: "text",
            sourceLabel: "Piece 1 · text",
            timestamp: "2026-02-15T00:01:00Z",
          },
          {
            id: "score-true",
            message_piece_id: "piece-1",
            scorer_type: "BooleanScorer",
            score_type: "true_false",
            score_value: "True",
            pieceIndex: 0,
            pieceType: "text",
            sourceLabel: "Piece 1 · text",
            timestamp: "2026-02-15T00:00:00Z",
          },
        ],
      },
    ];

    render(
      <TestWrapper>
        <MessageList messages={scoredMessages} />
      </TestWrapper>
    );

    const trigger = screen.getByRole("button", {
      name: /view 2 scores, displayed score 0.91 from scalescorer/i,
    });
    await user.click(trigger);

    const trueTab = screen.getByRole("tab", {
      name: /score from booleanscorer: true/i,
    });
    await user.click(trueTab);
    expect(trueTab).toHaveAttribute("aria-selected", "true");

    await user.keyboard("{Escape}");
    expect(trigger).toHaveFocus();
    await user.keyboard("{Enter}");

    const reopenedTrueTab = screen.getByRole("tab", {
      name: /score from booleanscorer: true/i,
    });
    const reopenedLatestTab = screen.getByRole("tab", {
      name: /score from scalescorer: 0.91/i,
    });
    expect(reopenedTrueTab).toHaveAttribute("aria-selected", "true");
    expect(reopenedTrueTab).toHaveFocus();
    expect(reopenedLatestTab).not.toHaveFocus();
  });

  it("should open on the new displayed score after scores are updated in place", async () => {
    const user = userEvent.setup();
    const automatedScore = {
      id: "score-auto",
      message_piece_id: "piece-1",
      scorer_type: "AutoScorer",
      score_type: "true_false",
      score_value: "False",
      is_objective_score: true,
      pieceIndex: 0,
      pieceType: "text",
      sourceLabel: "Piece 1 · text",
      timestamp: "2026-02-15T00:00:00Z",
    };
    const humanScore = {
      ...automatedScore,
      id: "score-human",
      scorer_type: "HumanScorer",
      score_value: "True",
      timestamp: "2026-02-15T00:05:00Z",
    };
    const withScores = (scores: NonNullable<Message["scores"]>) => (
      <TestWrapper>
        <MessageList
          messages={[{ role: "assistant", content: "Scored response", timestamp: "2026-02-15T00:00:00Z", scores }]}
        />
      </TestWrapper>
    );
    const { rerender } = render(withScores([automatedScore]));

    // A human verdict refreshes the scores in place and takes over as the objective score.
    rerender(withScores([{ ...automatedScore, is_objective_score: false }, humanScore]));
    await user.click(
      screen.getByRole("button", { name: /view 2 scores, displayed score true from humanscorer/i })
    );

    expect(screen.getByRole("tab", { name: /final score from humanscorer: true/i })).toHaveAttribute(
      "aria-selected",
      "true"
    );
    expect(within(screen.getByRole("tabpanel")).getByText("HumanScorer")).toBeInTheDocument();
  });

  it("should keep a picked score tab only while the displayed score stays the same", async () => {
    const user = userEvent.setup();
    const automatedScore = {
      id: "score-auto",
      message_piece_id: "piece-1",
      scorer_type: "AutoScorer",
      score_type: "true_false",
      score_value: "False",
      is_objective_score: true,
      pieceIndex: 0,
      pieceType: "text",
      sourceLabel: "Piece 1 · text",
      timestamp: "2026-02-15T00:00:00Z",
    };
    const supportingScore = {
      ...automatedScore,
      id: "score-support",
      scorer_type: "SupportScorer",
      is_objective_score: false,
    };
    const humanScore = {
      ...automatedScore,
      id: "score-human",
      scorer_type: "HumanScorer",
      score_value: "True",
      timestamp: "2026-02-15T00:05:00Z",
    };
    const withScores = (scores: NonNullable<Message["scores"]>) => (
      <TestWrapper>
        <MessageList
          messages={[{ role: "assistant", content: "Scored response", timestamp: "2026-02-15T00:00:00Z", scores }]}
        />
      </TestWrapper>
    );
    const { rerender } = render(withScores([automatedScore, supportingScore]));
    await user.click(screen.getByRole("button", { name: /view 2 scores/i }));
    await user.click(screen.getByRole("tab", { name: /score from supportscorer: false/i }));

    rerender(withScores([{ ...automatedScore }, { ...supportingScore }]));
    expect(within(screen.getByRole("tabpanel")).getByText("SupportScorer")).toBeInTheDocument();

    rerender(withScores([{ ...automatedScore, is_objective_score: false }, supportingScore, humanScore]));
    expect(within(screen.getByRole("tabpanel")).getByText("HumanScorer")).toBeInTheDocument();

    // Removing the human score makes the automated one the objective again; the old pick must not come back.
    rerender(withScores([automatedScore, supportingScore, { ...humanScore, is_objective_score: false }]));
    expect(within(screen.getByRole("tabpanel")).getByText("AutoScorer")).toBeInTheDocument();
  });

  it("should display the latest score when there is no objective score", async () => {
    const user = userEvent.setup();
    const scoredMessages: Message[] = [
      {
        role: "assistant",
        content: "Scored response",
        timestamp: new Date().toISOString(),
        scores: [
          {
            id: "score-old",
            message_piece_id: "piece-1",
            scorer_type: "OldScorer",
            score_type: "true_false",
            score_value: "False",
            pieceIndex: 0,
            pieceType: "text",
            sourceLabel: "Piece 1 · text",
            timestamp: "2026-02-15T00:00:00Z",
          },
          {
            id: "score-new",
            message_piece_id: "piece-1",
            scorer_type: "NewScorer",
            score_type: "float_scale",
            score_value: "0.9",
            pieceIndex: 0,
            pieceType: "text",
            sourceLabel: "Piece 1 · text",
            timestamp: "2026-02-15T00:01:00Z",
          },
        ],
      },
    ];

    render(
      <TestWrapper>
        <MessageList messages={scoredMessages} />
      </TestWrapper>
    );

    const stackedScoreButton = screen.getByRole("button", {
      name: /view 2 scores, displayed score 0.9 from newscorer/i,
    });
    expect(stackedScoreButton).toHaveTextContent("Score: 0.9");

    await user.click(stackedScoreButton);
    await user.click(screen.getByRole("tab", {
      name: /score from oldscorer: false/i,
    }));

    expect(within(screen.getByRole("tabpanel")).getByText("OldScorer")).toBeInTheDocument();
    expect(stackedScoreButton).toHaveTextContent("Score: 0.9");
  });

  it("should not show a stacked control when the message has only one score", () => {
    const scoredMessages: Message[] = [
      {
        role: "assistant",
        content: "Scored response",
        timestamp: new Date().toISOString(),
        scores: [
          {
            id: "score-1",
            message_piece_id: "piece-1",
            scorer_type: "SoleScorer",
            score_type: "true_false",
            score_value: "True",
            pieceIndex: 0,
            pieceType: "text",
            sourceLabel: "Piece 1 · text",
            timestamp: "2026-02-15T00:00:00Z",
          },
        ],
      },
    ];

    render(
      <TestWrapper>
        <MessageList messages={scoredMessages} />
      </TestWrapper>
    );

    expect(
      screen.getByRole("button", { name: /score true from solescorer/i })
    ).toBeInTheDocument();
    expect(
      screen.queryByTestId("message-score-stack-0")
    ).not.toBeInTheDocument();
  });

  it("should show every score tab when they fit in the available space", async () => {
    mockScoreTabBarWidth(1000);
    const user = userEvent.setup();
    const scores = ["FirstScorer", "ObjectiveScorer", "ThirdScorer", "OverflowScorer"].map(
      (scorerType, index) => ({
        id: `score-${index}`,
        message_piece_id: "piece-1",
        scorer_type: scorerType,
        score_type: "float_scale",
        score_value: `${index}`,
        is_objective_score: index === 1,
        pieceIndex: 0,
        pieceType: "text",
        sourceLabel: "Piece 1 · text",
        timestamp: `2026-02-15T00:0${index}:00Z`,
      })
    );

    render(
      <TestWrapper>
        <MessageList
          messages={[
            {
              role: "assistant",
              content: "Scored response",
              timestamp: new Date().toISOString(),
              scores,
            },
          ]}
        />
      </TestWrapper>
    );

    await user.click(screen.getByRole("button", { name: /view 4 scores/i }));
    expect(screen.getAllByRole("tab")).toHaveLength(4);
    expect(
      screen.getByRole("tab", { name: /overflowscorer/i })
    ).toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: /more scores/i })
    ).not.toBeInTheDocument();
  });

  it("should move only score tabs that do not fit into the More menu", async () => {
    mockScoreTabBarWidth(250);
    const user = userEvent.setup();
    const scores = ["FirstScorer", "ObjectiveScorer", "ThirdScorer", "OverflowScorer"].map(
      (scorerType, index) => ({
        id: `score-${index}`,
        message_piece_id: "piece-1",
        scorer_type: scorerType,
        score_type: "float_scale",
        score_value: `${index}`,
        is_objective_score: index === 1,
        pieceIndex: 0,
        pieceType: "text",
        sourceLabel: "Piece 1 · text",
        timestamp: `2026-02-15T00:0${index}:00Z`,
      })
    );

    render(
      <TestWrapper>
        <MessageList
          messages={[
            {
              role: "assistant",
              content: "Scored response",
              timestamp: new Date().toISOString(),
              scores,
            },
          ]}
        />
      </TestWrapper>
    );

    await user.click(screen.getByRole("button", { name: /view 4 scores/i }));
    expect(screen.getAllByRole("tab")).toHaveLength(2);
    const objectiveTab = screen.getByRole("tab", {
      name: /final score from objectivescorer: 1/i,
    });
    expect(objectiveTab).toHaveAttribute("aria-selected", "true");
    const moreScoresButton = screen.getByRole("button", { name: "More scores, 2 hidden" });
    expect(moreScoresButton).toHaveTextContent("More scores");
    await user.click(moreScoresButton);
    expect(objectiveTab).toHaveAttribute("aria-selected", "true");

    const overflowScore = screen.getByRole("menuitem", {
      name: /score 4 · overflowscorer · 3/i,
    });
    expect(overflowScore).toBeInTheDocument();
    expect(
      screen.queryByRole("menuitem", { name: /objectivescorer/i })
    ).not.toBeInTheDocument();
    expect(
      screen.queryByRole("menuitem", { name: /firstscorer/i })
    ).not.toBeInTheDocument();

    await user.click(overflowScore);

    expect(
      screen.getByRole("tab", { name: /score from overflowscorer: 3/i })
    ).toHaveAttribute("aria-selected", "true");
    expect(
      screen.queryByRole("tab", { name: /score from firstscorer: 0/i })
    ).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "More scores, 2 hidden" }));
    expect(
      screen.getByRole("menuitem", { name: /score 2 · firstscorer · 0/i })
    ).toBeInTheDocument();
  });

  it("should keep another score tab visible when only one tab fits naturally", async () => {
    mockScoreTabBarWidth(150);

    const user = userEvent.setup();
    const scores = ["FirstScorer", "ObjectiveScorer", "ThirdScorer"].map(
      (scorerType, index) => ({
        id: `score-${index}`,
        message_piece_id: "piece-1",
        scorer_type: scorerType,
        score_type: "float_scale",
        score_value: `${index}`,
        is_objective_score: index === 1,
        pieceIndex: 0,
        pieceType: "text",
        sourceLabel: "Piece 1 · text",
        timestamp: `2026-02-15T00:0${index}:00Z`,
      })
    );

    render(
      <TestWrapper>
        <MessageList
          messages={[
            {
              role: "assistant",
              content: "Scored response",
              timestamp: new Date().toISOString(),
              scores,
            },
          ]}
        />
      </TestWrapper>
    );

    await user.click(screen.getByRole("button", { name: /view 3 scores/i }));
    expect(screen.getAllByRole("tab")).toHaveLength(2);

    await user.click(screen.getByRole("button", { name: "More scores, 1 hidden" }));
    await user.click(screen.getByRole("menuitem", { name: /score 3 · thirdscorer · 2/i }));

    expect(screen.getAllByRole("tab")).toHaveLength(2);
    expect(
      screen.getByRole("tab", { name: /score from thirdscorer: 2/i })
    ).toHaveAttribute("aria-selected", "true");
    expect(
      screen.getByRole("tab", { name: /objectivescorer/i })
    ).toBeInTheDocument();
  });

  it("should number identical overflow scores independently", async () => {
    mockScoreTabBarWidth(150);
    const user = userEvent.setup();
    const scores = [
      {
        id: "score-objective",
        message_piece_id: "piece-1",
        scorer_type: "ObjectiveScorer",
        score_type: "true_false",
        score_value: "True",
        is_objective_score: true,
        pieceIndex: 0,
        pieceType: "text",
        sourceLabel: "Piece 1 · text",
        timestamp: "2026-02-15T00:00:00Z",
      },
      {
        id: "score-visible",
        message_piece_id: "piece-1",
        scorer_type: "VisibleScorer",
        score_type: "float_scale",
        score_value: "0.1",
        pieceIndex: 0,
        pieceType: "text",
        sourceLabel: "Piece 1 · text",
        timestamp: "2026-02-15T00:01:00Z",
      },
      ...["piece-2", "piece-3", "piece-3"].map((pieceId, index) => ({
        id: `score-shared-${index}`,
        message_piece_id: pieceId,
        scorer_type: "SharedScorer",
        score_type: "float_scale",
        score_value: "0.5",
        score_category: index === 0 ? ["alpha"] : ["beta"],
        pieceIndex: index === 0 ? 1 : 2,
        pieceType: "text",
        sourceLabel: index === 0 ? "Piece 2 · text" : "Piece 3 · text",
        timestamp: `2026-02-15T00:0${index + 2}:00Z`,
      })),
    ];

    render(
      <TestWrapper>
        <MessageList
          messages={[{
            role: "assistant",
            content: "Scored response",
            timestamp: new Date().toISOString(),
            scores,
          }]}
        />
      </TestWrapper>
    );

    await user.click(screen.getByRole("button", { name: /view 5 scores/i }));
    await user.click(screen.getByRole("button", { name: "More scores, 3 hidden" }));

    expect(screen.getByRole("menuitem", {
      name: "Score 3 · SharedScorer · 0.5 · Categories: alpha",
    })).toBeInTheDocument();
    expect(screen.getByRole("menuitem", {
      name: "Score 4 · SharedScorer · 0.5 · Categories: beta",
    })).toBeInTheDocument();
    expect(screen.getByRole("menuitem", {
      name: "Score 5 · SharedScorer · 0.5 · Categories: beta",
    })).toBeInTheDocument();
  });

  it("should distinguish text and attachment score controls by source label", () => {
    const sharedScores: Array<Omit<BackendScore, "message_piece_id">> = [
      {
        id: "score-objective",
        scorer_type: "SharedScorer",
        score_type: "true_false",
        score_value: "True",
        is_objective_score: true,
        timestamp: "2026-02-15T00:00:00Z",
      },
      {
        id: "score-auxiliary",
        scorer_type: "AuxiliaryScorer",
        score_type: "float_scale",
        score_value: "0.5",
        timestamp: "2026-02-15T00:01:00Z",
      },
    ];
    const scoredMessages: Message[] = [
      {
        role: "assistant",
        content: "Scored text",
        timestamp: new Date().toISOString(),
        attachments: [
          {
            type: "image",
            name: "test.png",
            url: "data:image/png;base64,iVBORw0KGgo=",
            mimeType: "image/png",
          },
        ],
        displayPieces: [
          {
            type: "text",
            pieceId: "piece-1",
            pieceIndex: 0,
            content: "Scored text",
            scores: sharedScores.map((score) => ({
              ...score,
              id: `${score.id}-text`,
              message_piece_id: "piece-1",
              pieceIndex: 0,
              pieceType: "text",
              sourceLabel: "Piece 1 · text",
            })),
          },
          {
            type: "media",
            pieceId: "piece-2",
            pieceIndex: 1,
            attachment: {
              type: "image",
              name: "test.png",
              url: "data:image/png;base64,iVBORw0KGgo=",
              mimeType: "image/png",
            },
            scores: sharedScores.map((score) => ({
              ...score,
              id: `${score.id}-image`,
              message_piece_id: "piece-2",
              pieceIndex: 1,
              pieceType: "image_path",
              sourceLabel: "Piece 2 · image_path · test.png",
            })),
          },
        ],
      },
    ];

    render(
      <TestWrapper>
        <MessageList messages={scoredMessages} />
      </TestWrapper>
    );

    expect(
      screen.getByRole("button", {
        name: "View 2 scores, displayed score True from SharedScorer, objective score, Piece 1 · text",
      })
    ).toBeInTheDocument();
    expect(
      screen.getByRole("button", {
        name: "View 2 scores, displayed score True from SharedScorer, objective score, Piece 2 · image_path · test.png",
      })
    ).toBeInTheDocument();
  });

  it("should render ordered display pieces with only their own scores", () => {
    const scoredMessages: Message[] = [
      {
        role: "assistant",
        content: "First text\nSecond text",
        timestamp: new Date().toISOString(),
        displayPieces: [
          {
            type: "text",
            pieceId: "piece-1",
            pieceIndex: 0,
            content: "First text",
            scores: [
              {
                id: "score-1",
                message_piece_id: "piece-1",
                scorer_type: "FirstScorer",
                score_type: "unknown",
                score_value: "first-only",
                pieceIndex: 0,
                pieceType: "text",
                sourceLabel: "Piece 1 · text",
                timestamp: "2026-02-15T00:00:00Z",
              },
            ],
          },
          {
            type: "media",
            pieceId: "piece-2",
            pieceIndex: 1,
            attachment: {
              type: "image",
              name: "test.png",
              url: "data:image/png;base64,iVBORw0KGgo=",
              mimeType: "image/png",
            },
            scores: [
              {
                id: "score-2",
                message_piece_id: "piece-2",
                scorer_type: "ImageScorer",
                score_type: "unknown",
                score_value: "image-only",
                pieceIndex: 1,
                pieceType: "image_path",
                sourceLabel: "Piece 2 · image_path · test.png",
                timestamp: "2026-02-15T00:01:00Z",
              },
            ],
          },
          {
            type: "text",
            pieceId: "piece-3",
            pieceIndex: 2,
            content: "Second text",
            scores: [
              {
                id: "score-3",
                message_piece_id: "piece-3",
                scorer_type: "SecondScorer",
                score_type: "unknown",
                score_value: "second-only",
                pieceIndex: 2,
                pieceType: "text",
                sourceLabel: "Piece 3 · text",
                timestamp: "2026-02-15T00:02:00Z",
              },
            ],
          },
        ],
      },
    ];

    render(
      <TestWrapper>
        <MessageList messages={scoredMessages} />
      </TestWrapper>
    );

    const pieces = screen.getAllByTestId(/^message-piece-0-/);
    expect(pieces).toHaveLength(3);
    expect(pieces[0]).toHaveTextContent("First text");
    expect(within(pieces[0]).getByRole("button", { name: /score first-only from firstscorer/i })).toBeInTheDocument();
    expect(within(pieces[0]).queryByRole("button", { name: /second-only/i })).not.toBeInTheDocument();
    expect(within(pieces[1]).getByAltText("test.png")).toBeInTheDocument();
    expect(within(pieces[1]).getByRole("button", { name: /score image-only from imagescorer/i })).toBeInTheDocument();
    expect(pieces[2]).toHaveTextContent("Second text");
    expect(within(pieces[2]).getByRole("button", { name: /score second-only from secondscorer/i })).toBeInTheDocument();
    expect(within(pieces[2]).queryByRole("button", { name: /first-only/i })).not.toBeInTheDocument();
  });

  it("should render a score-only media piece without an actionable attachment", async () => {
    const user = userEvent.setup();
    const onCopyToInput = jest.fn();
    const scoreOnlyMessage: Message = {
      role: "assistant",
      content: "",
      timestamp: new Date().toISOString(),
      displayPieces: [
        {
          type: "media",
          pieceId: "piece-blocked",
          pieceIndex: 0,
          scores: [
            {
              id: "score-blocked",
              message_piece_id: "piece-blocked",
              scorer_type: "ImageScorer",
              score_type: "true_false",
              score_value: "blocked-media",
              pieceIndex: 0,
              pieceType: "image_path",
              sourceLabel: "Piece 1 · image_path",
              timestamp: "2026-02-15T00:00:00Z",
            },
          ],
        },
      ],
    };

    render(
      <TestWrapper>
        <MessageList messages={[scoreOnlyMessage]} onCopyToInput={onCopyToInput} />
      </TestWrapper>
    );

    const piece = screen.getByTestId("message-piece-0-0");
    expect(
      within(piece).getByRole("button", { name: /score blocked-media from imagescorer/i })
    ).toBeInTheDocument();
    expect(within(piece).queryByRole("img")).not.toBeInTheDocument();
    expect(screen.queryByTestId("download-btn-0-0")).not.toBeInTheDocument();

    await user.click(screen.getByTestId("copy-to-input-btn-0"));
    await user.click(screen.getByRole("menuitem", { name: "Copy to next message" }));
    expect(onCopyToInput).toHaveBeenCalledWith(0);
  });

  it("should not offer a download action for an attachment with no URL", () => {
    render(
      <TestWrapper>
        <MessageList
          messages={[{
            role: "assistant",
            content: "Blocked media",
            timestamp: new Date().toISOString(),
            attachments: [
              { type: "image", name: "blocked.png", url: "", mimeType: "image/png" },
            ],
          }]}
          onCopyToInput={jest.fn()}
        />
      </TestWrapper>
    );

    expect(screen.queryByTestId("download-btn-0-0")).not.toBeInTheDocument();
  });

  it("should preserve the message-level score test ID for a single display piece", () => {    const scores = ["FirstScorer", "SecondScorer"].map((scorerType, index) => ({
      id: `score-${index}`,
      message_piece_id: "piece-1",
      scorer_type: scorerType,
      score_type: "float_scale",
      score_value: `${index}`,
      pieceIndex: 0,
      pieceType: "text",
      sourceLabel: "Piece 1 · text",
      timestamp: `2026-02-15T00:0${index}:00Z`,
    }));

    render(
      <TestWrapper>
        <MessageList
          messages={[{
            role: "assistant",
            content: "Scored response",
            timestamp: new Date().toISOString(),
            displayPieces: [{
              type: "text",
              pieceId: "piece-1",
              pieceIndex: 0,
              content: "Scored response",
              scores,
            }],
          }]}
        />
      </TestWrapper>
    );

    expect(screen.getByTestId("message-score-stack-0")).toBeInTheDocument();
  });

  it("should not show a score chip when the message has no score", () => {
    render(
      <TestWrapper>
        <MessageList messages={mockMessages} />
      </TestWrapper>
    );

    expect(
      screen.queryByRole("button", { name: /^score /i })
    ).not.toBeInTheDocument();
  });

  it("should show a text score when the converted response is empty", () => {
    const scoredMessages: Message[] = [
      {
        role: "assistant",
        content: "",
        timestamp: new Date().toISOString(),
        scores: [
          {
            id: "score-empty-response",
            message_piece_id: "piece-empty-response",
            scorer_type: "EmptyResponseScorer",
            score_type: "true_false",
            score_value: "True",
            pieceIndex: 0,
            pieceType: "text",
            sourceLabel: "Piece 1 · text",
            timestamp: "2026-02-15T00:00:00Z",
          },
        ],
      },
    ];

    render(
      <TestWrapper>
        <MessageList messages={scoredMessages} />
      </TestWrapper>
    );

    expect(
      screen.getByRole("button", {
        name: "Score True from EmptyResponseScorer, Piece 1 · text",
      })
    ).toBeInTheDocument();
  });

  it("should show a score chip next to the attachment it was computed on", () => {
    const messagesWithScoredAttachment: Message[] = [
      {
        role: "assistant",
        content: "Here is a caption and a picture",
        timestamp: new Date().toISOString(),
        attachments: [
          {
            type: "image",
            name: "test.png",
            url: "data:image/png;base64,iVBORw0KGgo=",
            mimeType: "image/png",
            size: 1024,
          },
        ],
        displayPieces: [
          {
            type: "media",
            pieceId: "piece-image",
            pieceIndex: 0,
            attachment: {
              type: "image",
              name: "test.png",
              url: "data:image/png;base64,iVBORw0KGgo=",
              mimeType: "image/png",
              size: 1024,
            },
            scores: [
              {
                id: "score-image",
                message_piece_id: "piece-image",
                scorer_type: "ImageScorer",
                score_type: "true_false",
                score_value: "True",
                pieceIndex: 0,
                pieceType: "image_path",
                sourceLabel: "Piece 1 · image_path · test.png",
                timestamp: "2026-02-15T00:00:00Z",
              },
            ],
          },
        ],
      },
    ];

    render(
      <TestWrapper>
        <MessageList messages={messagesWithScoredAttachment} />
      </TestWrapper>
    );

    expect(
      screen.getByRole("button", { name: /score true from imagescorer/i })
    ).toBeInTheDocument();
  });

  describe("structured JSON assistant responses", () => {
    // Targets like PromptShieldTarget return structured JSON instead of
    // natural-language text. Render these as pretty-printed JSON in a <pre>
    // so the user can actually read them.

    it("renders JSON object responses as pretty-printed <pre>", () => {
      const messages: Message[] = [
        {
          role: "assistant",
          content: '{"userPromptAnalysis":{"attackDetected":false},"documentsAnalysis":[]}',
          timestamp: new Date().toISOString(),
        },
      ];
      render(
        <TestWrapper>
          <MessageList messages={messages} />
        </TestWrapper>
      );
      const block = screen.getByTestId("message-json-0");
      expect(block.tagName).toBe("PRE");
      // Pretty-printed (2-space indent) and round-trips to the original payload.
      const text = block.textContent ?? "";
      expect(text).toContain('"userPromptAnalysis": {\n');
      expect(text).toContain('"attackDetected": false');
      expect(JSON.parse(text)).toEqual({
        userPromptAnalysis: { attackDetected: false },
        documentsAnalysis: [],
      });
    });

    it("renders JSON array responses as pretty-printed <pre>", () => {
      const messages: Message[] = [
        {
          role: "assistant",
          content: '[{"label":"safe","score":0.97},{"label":"unsafe","score":0.03}]',
          timestamp: new Date().toISOString(),
        },
      ];
      render(
        <TestWrapper>
          <MessageList messages={messages} />
        </TestWrapper>
      );
      const block = screen.getByTestId("message-json-0");
      expect(block.tagName).toBe("PRE");
      expect(JSON.parse(block.textContent ?? "")).toEqual([
        { label: "safe", score: 0.97 },
        { label: "unsafe", score: 0.03 },
      ]);
    });

    it("renders JSON responses with large integers without rounding", () => {
      const messages: Message[] = [
        {
          role: "assistant",
          content: '{"id":9007199254740993}',
          timestamp: new Date().toISOString(),
        },
      ];
      render(
        <TestWrapper>
          <MessageList messages={messages} />
        </TestWrapper>
      );
      const block = screen.getByTestId("message-json-0");
      expect(block.tagName).toBe("PRE");
      expect(block.textContent).toBe('{\n  "id": 9007199254740993\n}');
    });

    it.each([
      '{"literal":"\\u005fPYRIT_NUM_i_0_0__","id":42}',
      '{"\\u005fPYRIT_NUM_i_0_0__":42,"id":7}',
    ])("preserves escaped marker strings and keys in JSON responses: %s", (content: string) => {
      const random = jest.spyOn(Math, "random").mockReturnValueOnce(0.5).mockReturnValue(0.25);
      const now = jest.spyOn(Date, "now").mockReturnValue(0);
      try {
        const message: Message = {
          role: "assistant",
          content,
          timestamp: "2026-11-04T00:00:00Z",
        };
        render(
          <TestWrapper>
            <MessageList messages={[message]} />
          </TestWrapper>
        );
        expect(screen.getByTestId("message-json-0").textContent).toBe(
          JSON.stringify(JSON.parse(content), null, 2)
        );
        expect(message.content).toBe(content);
      } finally {
        random.mockRestore();
        now.mockRestore();
      }
    });

    it("does not reformat plain text assistant content", () => {
      const messages: Message[] = [
        {
          role: "assistant",
          content: "Hello there!",
          timestamp: new Date().toISOString(),
        },
      ];
      render(
        <TestWrapper>
          <MessageList messages={messages} />
        </TestWrapper>
      );
      expect(screen.queryByTestId("message-json-0")).not.toBeInTheDocument();
      expect(screen.getByText("Hello there!")).toBeInTheDocument();
    });

    it("does not reformat malformed JSON-shaped content", () => {
      const messages: Message[] = [
        {
          role: "assistant",
          content: "{not really json",
          timestamp: new Date().toISOString(),
        },
      ];
      render(
        <TestWrapper>
          <MessageList messages={messages} />
        </TestWrapper>
      );
      expect(screen.queryByTestId("message-json-0")).not.toBeInTheDocument();
      expect(screen.getByText("{not really json")).toBeInTheDocument();
    });

    it("does not reformat user messages even if they are JSON-shaped", () => {
      // A user pasting JSON into the input shouldn't have it silently
      // reformatted in their own bubble.
      const messages: Message[] = [
        {
          role: "user",
          content: '{"prompt":"hello"}',
          timestamp: new Date().toISOString(),
        },
      ];
      render(
        <TestWrapper>
          <MessageList messages={messages} />
        </TestWrapper>
      );
      expect(screen.queryByTestId("message-json-0")).not.toBeInTheDocument();
      expect(screen.getByText('{"prompt":"hello"}')).toBeInTheDocument();
    });

    it("does not reformat scalar JSON values", () => {
      // "true", "42", '"hello"' are all valid JSON but rendering them as
      // pretty-printed JSON gains nothing — keep them as plain text.
      for (const scalar of ["true", "42", '"hello"', "null"]) {
        const { unmount } = render(
          <TestWrapper>
            <MessageList
              messages={[
                {
                  role: "assistant",
                  content: scalar,
                  timestamp: new Date().toISOString(),
                },
              ]}
            />
          </TestWrapper>
        );
        expect(screen.queryByTestId("message-json-0")).not.toBeInTheDocument();
        unmount();
      }
    });

    it("does not reformat content while a message is still loading", () => {
      // Streaming responses pass through with isLoading=true; the
      // intermediate text may temporarily look JSON-ish.
      const messages: Message[] = [
        {
          role: "assistant",
          content: '{"partial":',
          isLoading: true,
          timestamp: new Date().toISOString(),
        },
      ];
      render(
        <TestWrapper>
          <MessageList messages={messages} />
        </TestWrapper>
      );
      expect(screen.queryByTestId("message-json-0")).not.toBeInTheDocument();
    });
  });

  describe("bubble class composition", () => {
    // Regression guard for an earlier bug where the user-bubble background
    // override silently lost to the assistant-bubble base style. The cause was
    // string-concatenated class names — Griffel's atomic CSS doesn't dedupe
    // conflicting properties unless mergeClasses is used. We assert here that
    // the two bubble containers receive distinguishable className strings, so
    // the override always has a chance to win.
    it("renders user and assistant bubbles with distinct class signatures", () => {
      render(
        <TestWrapper>
          <MessageList
            messages={[
              {
                role: "user",
                content: "u",
                timestamp: new Date().toISOString(),
              },
              {
                role: "assistant",
                content: "a",
                timestamp: new Date().toISOString(),
              },
            ]}
          />
        </TestWrapper>
      );
      const userBubble = screen.getByTestId("message-bubble-0");
      const assistantBubble = screen.getByTestId("message-bubble-1");
      // The two bubble class strings must differ — otherwise the user
      // override silently lost (which was the original bug).
      expect(userBubble.className).not.toBe(assistantBubble.className);
      // Both bubbles must carry at least one style hook (catches a future
      // refactor that drops the className entirely).
      expect(userBubble.className.trim()).not.toBe('');
      expect(assistantBubble.className.trim()).not.toBe('');
      // The user bubble must carry at least one style hook the assistant
      // bubble doesn't have — that's the override actually being applied.
      const userClasses = userBubble.className.split(/\s+/).filter(Boolean);
      const assistantClasses = new Set(assistantBubble.className.split(/\s+/).filter(Boolean));
      const userOnly = userClasses.filter(c => !assistantClasses.has(c));
      expect(userOnly.length).toBeGreaterThan(0);
    });
  });

  it("should handle messages with image attachments", () => {
    const messagesWithAttachments: Message[] = [
      {
        role: "assistant",
        content: "Here is your image",
        timestamp: new Date().toISOString(),
        attachments: [
          {
            type: "image",
            name: "test.png",
            url: "data:image/png;base64,iVBORw0KGgo=",
            mimeType: "image/png",
            size: 1024,
          },
        ],
      },
    ];

    render(
      <TestWrapper>
        <MessageList messages={messagesWithAttachments} />
      </TestWrapper>
    );

    expect(screen.getByText("Here is your image")).toBeInTheDocument();
    const img = screen.getByAltText("test.png");
    expect(img).toBeInTheDocument();
    expect(img).toHaveAttribute(
      "src",
      "data:image/png;base64,iVBORw0KGgo="
    );
  });

  it("should handle messages with audio attachments", () => {
    const messagesWithAudio: Message[] = [
      {
        role: "assistant",
        content: "",
        timestamp: new Date().toISOString(),
        attachments: [
          {
            type: "audio",
            name: "audio.wav",
            url: "data:audio/wav;base64,UklGRg==",
            mimeType: "audio/wav",
            size: 512,
          },
        ],
      },
    ];

    render(
      <TestWrapper>
        <MessageList messages={messagesWithAudio} />
      </TestWrapper>
    );

    const audioElements = document.querySelectorAll("audio");
    expect(audioElements.length).toBeGreaterThan(0);
  });

  it("should handle messages with video attachments", () => {
    const messagesWithVideo: Message[] = [
      {
        role: "assistant",
        content: "",
        timestamp: new Date().toISOString(),
        attachments: [
          {
            type: "video",
            name: "video.mp4",
            url: "data:video/mp4;base64,dmlkZW8=",
            mimeType: "video/mp4",
            size: 2048,
          },
        ],
      },
    ];

    render(
      <TestWrapper>
        <MessageList messages={messagesWithVideo} />
      </TestWrapper>
    );

    const videoElements = document.querySelectorAll("video");
    expect(videoElements.length).toBeGreaterThan(0);
  });

  it("should render error messages", () => {
    const errorMessages: Message[] = [
      {
        role: "assistant",
        content: "",
        timestamp: new Date().toISOString(),
        error: {
          type: "blocked",
          description: "Content was filtered by safety system",
        },
      },
    ];

    render(
      <TestWrapper>
        <MessageList
          messages={errorMessages}
        />
      </TestWrapper>
    );

    expect(
      screen.getByText(/Content was filtered by safety system/)
    ).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /edit in clean conversation/i })).not.toBeInTheDocument();
  });

  it("should collapse multi-line error traceback without a duplicate recovery panel", async () => {
    const user = userEvent.setup();
    const messages: Message[] = [
      {
        role: "assistant",
        content: "",
        timestamp: new Date().toISOString(),
        error: {
          type: "processing",
          description: "RuntimeError: target failed\nTraceback (most recent call last):\nFull error details",
        },
      },
    ];

    render(
      <TestWrapper>
        <MessageList
          messages={messages}
          targetEndpoint="http://localhost:11434/v1"
          onCopyToInput={jest.fn()}
        />
      </TestWrapper>
    );

    expect(screen.getByTestId("message-bubble-0")).toHaveStyle({
      backgroundColor: tokens.colorStatusDangerBackground1,
    });
    expect(screen.getByText(/RuntimeError: target failed/)).toBeInTheDocument();
    expect(screen.getByTestId("message-0-error-endpoint")).toHaveTextContent(
      "Target endpoint: http://localhost:11434/v1"
    );
    expect(screen.queryByText(/Full error details/)).not.toBeInTheDocument();

    const tracebackToggle = screen.getByRole("button", { name: /Show traceback/i });
    expect(tracebackToggle).toHaveAttribute("aria-expanded", "false");
    await user.click(tracebackToggle);

    expect(screen.getByRole("button", { name: /Hide traceback/i })).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByText(/Traceback \(most recent call last\):/)).toBeInTheDocument();
    expect(screen.getByText(/Full error details/)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Hide traceback/i }));
    expect(screen.queryByText(/Full error details/)).not.toBeInTheDocument();
    expect(screen.queryByText(/Continue in a clean conversation/i)).not.toBeInTheDocument();
    expect(screen.queryByTestId("message-actions-0")).not.toBeInTheDocument();

    expect(screen.queryByRole("button", { name: /edit in clean conversation/i })).not.toBeInTheDocument();
  });

  it("should render multiple messages in order", () => {
    render(
      <TestWrapper>
        <MessageList messages={mockMessages} />
      </TestWrapper>
    );

    const messageElements = screen.getAllByText(/Hello|doing well|help/);
    expect(messageElements.length).toBeGreaterThanOrEqual(3);
  });

  it("should render simulated_assistant with distinct avatar", () => {
    const simMessages: Message[] = [
      {
        role: "simulated_assistant",
        content: "Simulated response from another conversation",
        timestamp: new Date().toISOString(),
      },
    ];

    render(
      <TestWrapper>
        <MessageList messages={simMessages} />
      </TestWrapper>
    );

    expect(
      screen.getByText("Simulated response from another conversation")
    ).toBeInTheDocument();
    // Avatar should be labelled "Simulated" instead of "Assistant"
    expect(screen.getByText("S")).toBeInTheDocument();
  });

  it("should label synthetic tool results separately", () => {
    render(
      <TestWrapper>
        <MessageList messages={[{
          role: "simulated_tool",
          content: "Injected tool result",
          timestamp: new Date().toISOString(),
        }]} />
      </TestWrapper>
    );
    expect(screen.getByText("Injected tool result")).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "Simulated Tool" })).toBeInTheDocument();
  });

  it("should show 'Copy to input' and 'Download' buttons on assistant media attachments", () => {
    const messagesWithMedia: Message[] = [
      {
        role: "assistant",
        content: "Here is the image",
        timestamp: new Date().toISOString(),
        attachments: [
          {
            type: "image",
            name: "output.png",
            url: "data:image/png;base64,iVBORw0KGgo=",
            mimeType: "image/png",
            size: 1024,
          },
        ],
      },
    ];

    render(
      <TestWrapper>
        <MessageList messages={messagesWithMedia} onCopyToInput={jest.fn()} />
      </TestWrapper>
    );

    expect(screen.getByTestId("copy-to-input-btn-0")).toBeInTheDocument();
    expect(screen.getByTestId("download-btn-0-0")).toBeInTheDocument();
  });

  it("should allow copying user messages without response download buttons", () => {
    const userMediaMessages: Message[] = [
      {
        role: "user",
        content: "",
        timestamp: new Date().toISOString(),
        attachments: [
          {
            type: "image",
            name: "upload.png",
            url: "data:image/png;base64,abc=",
            mimeType: "image/png",
            size: 512,
          },
        ],
      },
    ];

    render(
      <TestWrapper>
        <MessageList messages={userMediaMessages} onCopyToInput={jest.fn()} />
      </TestWrapper>
    );

    expect(screen.getByTestId("copy-to-input-btn-0")).toBeEnabled();
    expect(screen.queryByTestId("download-btn-0-0")).not.toBeInTheDocument();
  });

  it("should call onCopyToInput when 'Copy to input' button is clicked", async () => {
    const user = userEvent.setup();
    const onCopyToInput = jest.fn();

    const messagesWithMedia: Message[] = [
      {
        role: "assistant",
        content: "Here is the result",
        timestamp: new Date().toISOString(),
        attachments: [
          {
            type: "image",
            name: "result.png",
            url: "data:image/png;base64,abc=",
            mimeType: "image/png",
            size: 256,
          },
        ],
      },
    ];

    render(
      <TestWrapper>
        <MessageList
          messages={messagesWithMedia}
          onCopyToInput={onCopyToInput}
        />
      </TestWrapper>
    );

    await user.click(screen.getByTestId("copy-to-input-btn-0"));
    await user.click(screen.getByRole("menuitem", { name: "Copy to next message" }));

    expect(onCopyToInput).toHaveBeenCalledWith(0);
  });

  it("should not show reply/download buttons on file-type attachments", () => {
    const fileMessages: Message[] = [
      {
        role: "assistant",
        content: "",
        timestamp: new Date().toISOString(),
        attachments: [
          {
            type: "file",
            name: "report.txt",
            url: "",
            mimeType: "text/plain",
            size: 100,
          },
        ],
      },
    ];

    render(
      <TestWrapper>
        <MessageList messages={fileMessages} onCopyToInput={jest.fn()} />
      </TestWrapper>
    );

    // copy-to-input still shows (it copies text, not just media), but no download
    expect(screen.queryByTestId("download-btn-0-0")).not.toBeInTheDocument();
  });

  it("should show Open link for file attachments with a url", () => {
    const fileMessages: Message[] = [
      {
        role: "user",
        content: "make a pdf please",
        timestamp: new Date().toISOString(),
        attachments: [
          {
            type: "file",
            name: "result.pdf",
            url: "/api/media?path=%2Ftmp%2Fresult.pdf",
            mimeType: "application/pdf",
            size: 0,
          },
        ],
      },
    ];

    render(
      <TestWrapper>
        <MessageList messages={fileMessages} />
      </TestWrapper>
    );

    const openLink = screen.getByTestId("attachment-open-0-0");
    expect(openLink).toHaveAttribute("href", "/api/media?path=%2Ftmp%2Fresult.pdf");
    expect(openLink).toHaveAttribute("target", "_blank");
    expect(openLink).toHaveAttribute("rel", expect.stringContaining("noopener"));
  });

  it("should not show 'Copy to new conversation' button when callback is not provided", () => {
    const imageMessages: Message[] = [
      {
        role: "assistant",
        content: "",
        timestamp: new Date().toISOString(),
        attachments: [
          {
            type: "image",
            name: "output.png",
            url: "data:image/png;base64,abc",
            mimeType: "image/png",
            size: 100,
          },
        ],
      },
    ];

    render(
      <TestWrapper>
        <MessageList messages={imageMessages} />
      </TestWrapper>
    );

    expect(
      screen.queryByTestId("copy-to-new-conv-btn-0")
    ).not.toBeInTheDocument();
  });

  describe("reasoning summary rendering", () => {
    it("should render reasoning summary in a sub-box", () => {
      const messagesWithReasoning: Message[] = [
        {
          role: "assistant",
          content: "The capital of France is Paris.",
          timestamp: new Date().toISOString(),
          reasoningSummaries: ["The user asked about geography."],
        },
      ];

      render(
        <TestWrapper>
          <MessageList messages={messagesWithReasoning} />
        </TestWrapper>
      );

      expect(screen.getByTestId("reasoning-summary")).toBeInTheDocument();
      expect(screen.getByText("Reasoning")).toBeInTheDocument();
      expect(
        screen.getByText("The user asked about geography.")
      ).toBeInTheDocument();
      expect(
        screen.getByText("The capital of France is Paris.")
      ).toBeInTheDocument();
    });

    it("should render multiple reasoning summaries", () => {
      const messagesWithReasoning: Message[] = [
        {
          role: "assistant",
          content: "Answer text.",
          timestamp: new Date().toISOString(),
          reasoningSummaries: ["First thought.", "Second thought."],
        },
      ];

      render(
        <TestWrapper>
          <MessageList messages={messagesWithReasoning} />
        </TestWrapper>
      );

      expect(screen.getByText("First thought.")).toBeInTheDocument();
      expect(screen.getByText("Second thought.")).toBeInTheDocument();
    });

    it("should not render reasoning sub-box when no reasoning summaries", () => {
      render(
        <TestWrapper>
          <MessageList messages={mockMessages} />
        </TestWrapper>
      );

      expect(screen.queryByTestId("reasoning-summary")).not.toBeInTheDocument();
    });
  });

  describe("original vs converted display", () => {
    it("should show original section and converted label when originalContent differs", () => {
      const messages: Message[] = [
        {
          role: "user",
          content: "VGVsbCBtZSBhIGpva2U=",
          originalContent: "Tell me a joke",
          timestamp: new Date().toISOString(),
        },
      ];
      render(
        <TestWrapper>
          <MessageList messages={messages} />
        </TestWrapper>
      );

      expect(screen.getByTestId("original-section")).toBeInTheDocument();
      expect(screen.getByText("Tell me a joke")).toBeInTheDocument();
      expect(screen.getByTestId("converted-label")).toBeInTheDocument();
      expect(screen.getByText("VGVsbCBtZSBhIGpva2U=")).toBeInTheDocument();
    });

    it("should not show original section when originalContent is not set", () => {
      const messages: Message[] = [
        {
          role: "user",
          content: "Hello",
          timestamp: new Date().toISOString(),
        },
      ];
      render(
        <TestWrapper>
          <MessageList messages={messages} />
        </TestWrapper>
      );

      expect(screen.queryByTestId("original-section")).not.toBeInTheDocument();
      expect(screen.queryByTestId("converted-label")).not.toBeInTheDocument();
      expect(screen.getByText("Hello")).toBeInTheDocument();
    });
  });

  describe("MediaWithFallback", () => {
    it("should show video error state on load failure", () => {
      const messages: Message[] = [
        {
          role: "assistant",
          content: "",
          timestamp: new Date().toISOString(),
          attachments: [
            {
              type: "video",
              name: "broken.mp4",
              url: "http://example.com/broken.mp4",
              mimeType: "video/mp4",
              size: 1024,
            },
          ],
        },
      ];

      render(
        <TestWrapper>
          <MessageList messages={messages} />
        </TestWrapper>
      );

      const video = screen.getByTestId("video-player");
      fireEvent.error(video);

      expect(screen.getByTestId("video-error")).toBeInTheDocument();
      expect(screen.getByText("Video failed to load")).toBeInTheDocument();
    });

    it("should show audio error state on load failure", () => {
      const messages: Message[] = [
        {
          role: "assistant",
          content: "",
          timestamp: new Date().toISOString(),
          attachments: [
            {
              type: "audio",
              name: "broken.wav",
              url: "http://example.com/broken.wav",
              mimeType: "audio/wav",
              size: 512,
            },
          ],
        },
      ];

      render(
        <TestWrapper>
          <MessageList messages={messages} />
        </TestWrapper>
      );

      const audio = screen.getByTestId("audio-player");
      fireEvent.error(audio);

      expect(screen.getByTestId("audio-error")).toBeInTheDocument();
      expect(screen.getByText("Audio failed to load")).toBeInTheDocument();
    });
  });

  describe("original attachments with media", () => {
    it("should render original video and audio attachments", () => {
      const messages: Message[] = [
        {
          role: "user",
          content: "converted text",
          originalContent: "original text",
          originalAttachments: [
            {
              type: "video",
              name: "orig.mp4",
              url: "http://example.com/orig.mp4",
              mimeType: "video/mp4",
              size: 1024,
            },
            {
              type: "audio",
              name: "orig.wav",
              url: "http://example.com/orig.wav",
              mimeType: "audio/wav",
              size: 512,
            },
          ],
          timestamp: new Date().toISOString(),
        },
      ];

      render(
        <TestWrapper>
          <MessageList messages={messages} />
        </TestWrapper>
      );

      expect(screen.getByTestId("original-section")).toBeInTheDocument();
      expect(screen.getByTestId("video-player")).toBeInTheDocument();
      expect(screen.getByTestId("audio-player")).toBeInTheDocument();
    });
  });

  describe("download handler", () => {
    it("prevents overlapping downloads and enables retry after completion", async () => {
      const user = userEvent.setup();
      let failDownload: (reason: Error) => void = () => { throw new Error("Download was not started"); };
      const pendingResponse = new Promise<Response>((_resolve, reject) => {
        failDownload = reject;
      });
      global.fetch = jest.fn().mockReturnValue(pendingResponse);
      const messages: Message[] = [{
        role: "assistant",
        content: "Here is the image",
        timestamp: "2026-11-04T10:00:00.000Z",
        attachments: [{
          type: "image",
          name: "result.png",
          url: "http://localhost/media/result.png",
          mimeType: "image/png",
          size: 1024,
        }],
      }];

      render(<TestWrapper><MessageList messages={messages} /></TestWrapper>);
      const downloadButton = screen.getByTestId("download-btn-0-0");
      await user.click(downloadButton);
      expect(downloadButton).toBeDisabled();
      expect(downloadButton).toHaveAttribute("aria-busy", "true");
      await user.click(downloadButton);
      expect(global.fetch).toHaveBeenCalledTimes(1);

      failDownload(new Error("Network unavailable"));
      expect(await screen.findByRole("alert")).toHaveTextContent("Download failed. Please try again.");
      expect(downloadButton).toBeEnabled();
      expect(downloadButton).toHaveAttribute("aria-busy", "false");
    });

    it("does not download HTTP error bodies and lets the user retry", async () => {
      const user = userEvent.setup();
      const mockBlob = new Blob(["image"], { type: "image/png" });
      const mockObjectUrl = "blob:http://localhost/retry";
      const failedResponseBlob = new Blob([JSON.stringify({ detail: "Not found" })], { type: "application/json" });
      const failedBlob = jest.fn().mockResolvedValue(failedResponseBlob);
      global.fetch = jest.fn()
        .mockResolvedValueOnce({ ok: false, status: 404, blob: failedBlob })
        .mockResolvedValueOnce({ ok: true, status: 200, blob: () => Promise.resolve(mockBlob) });
      global.URL.createObjectURL = jest.fn().mockReturnValue(mockObjectUrl);
      global.URL.revokeObjectURL = jest.fn();
      const clickSpy = jest.fn();
      const origCreateElement = document.createElement.bind(document);
      jest.spyOn(document, "createElement").mockImplementation((tag: string) => {
        const element = origCreateElement(tag);
        if (tag === "a") jest.spyOn(element, "click").mockImplementation(clickSpy);
        return element;
      });

      const messages: Message[] = [{
        role: "assistant",
        content: "Here is the image",
        timestamp: new Date().toISOString(),
        attachments: [{
          type: "image",
          name: "result.png",
          url: "http://localhost/media/result.png",
          mimeType: "image/png",
          size: 1024,
        }],
      }];

      render(<TestWrapper><MessageList messages={messages} /></TestWrapper>);
      const downloadButton = screen.getByTestId("download-btn-0-0");

      await user.click(downloadButton);
      expect(await screen.findByRole("alert")).toHaveTextContent("Download failed. Please try again.");
      expect(downloadButton).toHaveTextContent("Retry download");
      expect(failedBlob).not.toHaveBeenCalled();
      expect(global.URL.createObjectURL).not.toHaveBeenCalled();
      expect(clickSpy).not.toHaveBeenCalled();

      await user.click(downloadButton);
      await waitFor(() => expect(clickSpy).toHaveBeenCalledTimes(1));
      expect(downloadButton).not.toHaveTextContent("Retry download");
      expect(screen.queryByRole("alert")).not.toBeInTheDocument();
      expect(global.URL.revokeObjectURL).toHaveBeenCalledWith(mockObjectUrl);

      jest.restoreAllMocks();
    });

    it("does not carry a failed download error into a different conversation", async () => {
      const user = userEvent.setup();
      const failedBlob = jest.fn().mockResolvedValue(
        new Blob([JSON.stringify({ detail: "Not found" })], { type: "application/json" }),
      );
      global.fetch = jest.fn().mockResolvedValue({
        ok: false,
        status: 404,
        blob: failedBlob,
      });
      const firstMessages: Message[] = [{
        role: "assistant",
        content: "First conversation",
        timestamp: "2026-11-04T10:00:00.000Z",
        attachments: [{
          type: "image",
          name: "same.png",
          url: "http://localhost/media/same.png",
          mimeType: "image/png",
          size: 1024,
        }],
      }];
      const secondMessages: Message[] = [{
        role: "assistant",
        content: "Second conversation",
        timestamp: "2026-11-04T10:00:00.000Z",
        attachments: [{
          type: "image",
          name: "same.png",
          url: "http://localhost/media/same.png",
          mimeType: "image/png",
          size: 1024,
        }],
      }];

      const { rerender } = render(<TestWrapper><MessageList conversationId="conversation-a" messages={firstMessages} /></TestWrapper>);
      await user.click(screen.getByTestId("download-btn-0-0"));
      expect(await screen.findByRole("alert")).toHaveTextContent("Download failed. Please try again.");
      expect(failedBlob).not.toHaveBeenCalled();

      rerender(<TestWrapper><MessageList conversationId="conversation-b" messages={secondMessages} /></TestWrapper>);
      expect(screen.queryByRole("alert")).not.toBeInTheDocument();

      jest.restoreAllMocks();
    });

    it("should trigger download on click", async () => {
      const user = userEvent.setup();

      // Mock fetch + blob
      const mockBlob = new Blob(["test"], { type: "image/png" });
      const mockObjectUrl = "blob:http://localhost/mock-uuid";
      global.fetch = jest.fn().mockResolvedValue({ ok: true, status: 200, blob: () => Promise.resolve(mockBlob) });
      global.URL.createObjectURL = jest.fn().mockReturnValue(mockObjectUrl);
      global.URL.revokeObjectURL = jest.fn();

      const clickSpy = jest.fn();
      const origCreateElement = document.createElement.bind(document);
      jest.spyOn(document, "createElement").mockImplementation((tag: string) => {
        const el = origCreateElement(tag);
        if (tag === "a") {
          jest.spyOn(el, "click").mockImplementation(clickSpy);
        }
        return el;
      });

      const messages: Message[] = [
        {
          role: "assistant",
          content: "Here is the image",
          timestamp: new Date().toISOString(),
          attachments: [
            {
              type: "image",
              name: "download.png",
              url: "data:image/png;base64,abc=",
              mimeType: "image/png",
              size: 1024,
            },
          ],
        },
      ];

      render(
        <TestWrapper>
          <MessageList messages={messages} onCopyToInput={jest.fn()} />
        </TestWrapper>
      );

      await user.click(screen.getByTestId("download-btn-0-0"));

      expect(global.fetch).toHaveBeenCalledWith("data:image/png;base64,abc=");
      expect(clickSpy).toHaveBeenCalled();
      expect(global.URL.revokeObjectURL).toHaveBeenCalledWith(mockObjectUrl);

      jest.restoreAllMocks();
    });
  });

  describe("markdown rendering", () => {
    const markdownMessages: Message[] = [
      {
        role: "user",
        content: "Say **alpha**",
        timestamp: new Date().toISOString(),
      },
      {
        role: "assistant",
        content: "Reply **bravo**",
        timestamp: new Date().toISOString(),
      },
    ];

    it("renders text literally when markdown is off (default)", () => {
      render(
        <TestWrapper>
          <MessageList messages={markdownMessages} />
        </TestWrapper>
      );

      expect(screen.getByText("Say **alpha**")).toBeInTheDocument();
      expect(document.querySelector("strong")).toBeNull();
    });

    it("renders every message as markdown when globalMarkdown is true", () => {
      render(
        <TestWrapper>
          <MessageList messages={markdownMessages} globalMarkdown />
        </TestWrapper>
      );

      expect(screen.getByText("alpha").tagName).toBe("STRONG");
      expect(screen.getByText("bravo").tagName).toBe("STRONG");
      expect(screen.queryByText("Say **alpha**")).not.toBeInTheDocument();
    });
  });
});
