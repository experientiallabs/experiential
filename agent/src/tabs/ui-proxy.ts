/**
 * The terminal UI as one tab's session sees it.
 *
 * Every session's extensions get a UI context when the session is bound. With tabs, several
 * sessions are bound to one screen, and only the tab in front may draw on it. Each session gets
 * this proxy instead of the screen's own context:
 *
 * - In front, every call goes to the screen, and what it sets up (status texts, widgets, footer,
 *   header, editor component, autocomplete, key listeners, working message) is also remembered.
 * - In the background, those calls are only remembered, and when the tab comes to the front the
 *   screen (cleared for it) gets them again: its task list, stash indicator and so on are back.
 * - A question (select, confirm, input, editor, custom dialog: an approval prompt or `ask_user`)
 *   from a background tab waits without taking the screen. The tab is marked as waiting for your
 *   answer, and the dialog opens when you switch to it. A question whose request is cancelled
 *   (its signal aborts) while it waits is answered as dismissed.
 * - Notifications from a background tab are kept (the newest 20) and shown when you switch to it.
 * - The prompt editor of a background tab is its saved draft.
 */

import type { ExtensionUIContext, ExtensionUIDialogOptions, TerminalInputHandler } from "@earendil-works/pi-coding-agent";

/** What the proxy asks of the tabs around it. */
export interface TabUiHost {
  /** Whether this proxy's tab is in front. */
  isActive(): boolean;
  /** A question was queued (or answered) while the tab was in the background. */
  onPendingChanged(): void;
  /** A notification arrived while the tab was in the background. */
  onBackgroundNote(message: string): void;
}

interface PendingDialog {
  open: () => Promise<unknown>;
  settle: (value: unknown) => void;
  dismissed: unknown;
}

const MAX_NOTES = 20;

type WidgetArgs = Parameters<ExtensionUIContext["setWidget"]>;

/** One tab's view of the terminal UI. */
export class TabUi {
  /** The draft in the tab's prompt while it is in the background. */
  draft: string | undefined;
  private readonly statuses = new Map<string, string>();
  private readonly widgets = new Map<string, WidgetArgs>();
  private footer: Parameters<ExtensionUIContext["setFooter"]>[0];
  private header: Parameters<ExtensionUIContext["setHeader"]>[0];
  private editorComponent: Parameters<ExtensionUIContext["setEditorComponent"]>[0];
  private readonly autocomplete: Parameters<ExtensionUIContext["addAutocompleteProvider"]>[0][] = [];
  private workingMessage: { value: string | undefined } | undefined;
  private workingVisible: boolean | undefined;
  private workingIndicator: { value: Parameters<ExtensionUIContext["setWorkingIndicator"]>[0] } | undefined;
  private hiddenThinkingLabel: { value: string | undefined } | undefined;
  private readonly listeners = new Set<{ handler: TerminalInputHandler; unsubscribe?: () => void }>();
  private readonly pending: PendingDialog[] = [];
  private readonly notes: { message: string; type?: "info" | "warning" | "error" }[] = [];
  private draining = false;
  readonly context: ExtensionUIContext;

  constructor(
    readonly real: ExtensionUIContext,
    private readonly host: TabUiHost
  ) {
    this.context = this.build();
  }

  /** Questions waiting for the tab to come to the front. */
  get pendingCount(): number {
    return this.pending.length;
  }

  private build(): ExtensionUIContext {
    const real = this.real;
    const active = () => this.host.isActive();
    const ask = <T>(open: () => Promise<T>, dismissed: T, signal: AbortSignal | undefined): Promise<T> => {
      if (active()) return open();
      return this.enqueue(open, dismissed, signal);
    };
    const proxy: ExtensionUIContext = {
      select: (title: string, options: string[], opts?: ExtensionUIDialogOptions) => ask(() => real.select(title, options, opts), undefined, opts?.signal),
      confirm: (title: string, message: string, opts?: ExtensionUIDialogOptions) => ask(() => real.confirm(title, message, opts), false, opts?.signal),
      input: (title: string, placeholder?: string, opts?: ExtensionUIDialogOptions) => ask(() => real.input(title, placeholder, opts), undefined, opts?.signal),
      editor: (title: string, prefill?: string) => ask(() => real.editor(title, prefill), undefined, undefined),
      custom: ((factory: never, options?: { signal?: AbortSignal }) => ask(() => (real.custom as (f: never, o?: unknown) => Promise<unknown>)(factory, options), undefined, options?.signal)) as ExtensionUIContext["custom"],
      notify: (message, type) => {
        if (active()) {
          real.notify(message, type);
          return;
        }
        this.notes.push({ message, ...(type === undefined ? {} : { type }) });
        if (this.notes.length > MAX_NOTES) this.notes.shift();
        this.host.onBackgroundNote(message);
      },
      onTerminalInput: (handler) => {
        const entry: { handler: TerminalInputHandler; unsubscribe?: () => void } = { handler };
        if (active()) entry.unsubscribe = real.onTerminalInput(handler);
        this.listeners.add(entry);
        return () => {
          entry.unsubscribe?.();
          entry.unsubscribe = undefined;
          this.listeners.delete(entry);
        };
      },
      setStatus: (key, text) => {
        if (text === undefined) this.statuses.delete(key);
        else this.statuses.set(key, text);
        if (active()) real.setStatus(key, text);
      },
      setWorkingMessage: (message) => {
        this.workingMessage = { value: message };
        if (active()) real.setWorkingMessage(message);
      },
      setWorkingVisible: (visible) => {
        this.workingVisible = visible;
        if (active()) real.setWorkingVisible(visible);
      },
      setWorkingIndicator: (options) => {
        this.workingIndicator = { value: options };
        if (active()) real.setWorkingIndicator(options);
      },
      setHiddenThinkingLabel: (label) => {
        this.hiddenThinkingLabel = { value: label };
        if (active()) real.setHiddenThinkingLabel(label);
      },
      setWidget: ((key: string, content: unknown, options?: unknown) => {
        if (content === undefined) this.widgets.delete(key);
        else this.widgets.set(key, [key, content, options] as unknown as WidgetArgs);
        if (active()) (real.setWidget as (k: string, c: unknown, o?: unknown) => void)(key, content, options);
      }) as ExtensionUIContext["setWidget"],
      setFooter: (factory) => {
        this.footer = factory;
        if (active()) real.setFooter(factory);
      },
      setHeader: (factory) => {
        this.header = factory;
        if (active()) real.setHeader(factory);
      },
      setTitle: (title) => {
        if (active()) real.setTitle(title);
      },
      pasteToEditor: (text) => {
        if (active()) real.pasteToEditor(text);
        else this.draft = `${this.draft ?? ""}${text}`;
      },
      setEditorText: (text) => {
        if (active()) real.setEditorText(text);
        else this.draft = text;
      },
      getEditorText: () => (active() ? real.getEditorText() : (this.draft ?? "")),
      addAutocompleteProvider: (factory) => {
        this.autocomplete.push(factory);
        if (active()) real.addAutocompleteProvider(factory);
      },
      setEditorComponent: (factory) => {
        this.editorComponent = factory;
        if (active()) real.setEditorComponent(factory);
      },
      getEditorComponent: () => this.editorComponent,
      get theme() {
        return real.theme;
      },
      getAllThemes: () => real.getAllThemes(),
      getTheme: (name) => real.getTheme(name),
      setTheme: (theme) => real.setTheme(theme),
      getToolsExpanded: () => real.getToolsExpanded(),
      setToolsExpanded: (expanded) => real.setToolsExpanded(expanded)
    };
    return proxy;
  }

  private enqueue<T>(open: () => Promise<T>, dismissed: T, signal: AbortSignal | undefined): Promise<T> {
    if (signal?.aborted) return Promise.resolve(dismissed);
    return new Promise<T>((resolve) => {
      const entry: PendingDialog = { open, settle: (value) => resolve(value as T), dismissed };
      this.pending.push(entry);
      signal?.addEventListener(
        "abort",
        () => {
          const index = this.pending.indexOf(entry);
          if (index < 0) return;
          this.pending.splice(index, 1);
          resolve(dismissed);
          this.host.onPendingChanged();
        },
        { once: true }
      );
      this.host.onPendingChanged();
    });
  }

  /** The tab went to the background: its key listeners stop (the screen is cleared for the next tab). */
  detach(): void {
    for (const entry of this.listeners) {
      entry.unsubscribe?.();
      entry.unsubscribe = undefined;
    }
  }

  /**
   * The tab came to the front (on a cleared screen): set its UI up again, show what it said
   * meanwhile, then open the questions it asked, one at a time.
   */
  attach(): void {
    const real = this.real;
    for (const [key, text] of this.statuses) real.setStatus(key, text);
    for (const args of this.widgets.values()) (real.setWidget as (...a: unknown[]) => void)(...(args as unknown[]));
    if (this.footer !== undefined) real.setFooter(this.footer);
    if (this.header !== undefined) real.setHeader(this.header);
    if (this.editorComponent !== undefined) real.setEditorComponent(this.editorComponent);
    for (const factory of this.autocomplete) real.addAutocompleteProvider(factory);
    if (this.workingMessage !== undefined) real.setWorkingMessage(this.workingMessage.value);
    if (this.workingVisible !== undefined) real.setWorkingVisible(this.workingVisible);
    if (this.workingIndicator !== undefined) real.setWorkingIndicator(this.workingIndicator.value);
    if (this.hiddenThinkingLabel !== undefined) real.setHiddenThinkingLabel(this.hiddenThinkingLabel.value);
    for (const entry of this.listeners) entry.unsubscribe ??= real.onTerminalInput(entry.handler);
    for (const note of this.notes.splice(0)) real.notify(note.message, note.type);
    void this.drain();
  }

  /** Open the waiting questions one after another while the tab stays in front. */
  private async drain(): Promise<void> {
    if (this.draining) return;
    this.draining = true;
    try {
      while (this.pending.length > 0 && this.host.isActive()) {
        const entry = this.pending.shift()!;
        this.host.onPendingChanged();
        let value: unknown = entry.dismissed;
        try {
          value = await entry.open();
        } catch {
          // A dialog that failed to open counts as dismissed.
        }
        entry.settle(value);
      }
    } finally {
      this.draining = false;
      this.host.onPendingChanged();
    }
  }

  /** The tab is closing: answer every waiting question as dismissed and stop its listeners. */
  dispose(): void {
    this.detach();
    this.listeners.clear();
    for (const entry of this.pending.splice(0)) entry.settle(entry.dismissed);
  }
}
