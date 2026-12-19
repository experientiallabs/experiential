import { InteractiveMode, type ExtensionUIContext } from "@earendil-works/pi-coding-agent";
import { visibleWidth } from "@earendil-works/pi-tui";
import { describe, expect, it, vi } from "vitest";
import { describeActivity, renderTabBar, stepIndex, tabMarker, tabTitle, type TabView } from "./model.js";
import { WRAPPED_METHODS } from "./install.js";
import { TabUi } from "./ui-proxy.js";

/** A screen context that records what reached it. */
function screen(): { real: ExtensionUIContext; calls: string[]; answer: (value: unknown) => void } {
  const calls: string[] = [];
  let answer: (value: unknown) => void = () => {};
  const record = (name: string) => (...args: unknown[]) => {
    calls.push(`${name}:${args.filter((arg) => typeof arg === "string").join(",")}`);
    return () => calls.push(`unsubscribe:${name}`);
  };
  const ask = (name: string) => (...args: unknown[]) => {
    calls.push(`${name}:${String(args[0])}`);
    return new Promise((resolve) => (answer = resolve));
  };
  const real = {
    select: ask("select"),
    confirm: ask("confirm"),
    input: ask("input"),
    editor: ask("editor"),
    custom: ask("custom"),
    notify: record("notify"),
    onTerminalInput: record("onTerminalInput"),
    setStatus: record("setStatus"),
    setWorkingMessage: record("setWorkingMessage"),
    setWorkingVisible: record("setWorkingVisible"),
    setWorkingIndicator: record("setWorkingIndicator"),
    setHiddenThinkingLabel: record("setHiddenThinkingLabel"),
    setWidget: record("setWidget"),
    setFooter: record("setFooter"),
    setHeader: record("setHeader"),
    setTitle: record("setTitle"),
    pasteToEditor: record("pasteToEditor"),
    setEditorText: record("setEditorText"),
    getEditorText: () => "on screen",
    addAutocompleteProvider: record("addAutocompleteProvider"),
    setEditorComponent: record("setEditorComponent"),
    getEditorComponent: () => undefined,
    theme: {},
    getAllThemes: () => [],
    getTheme: () => undefined,
    setTheme: () => ({ success: true }),
    getToolsExpanded: () => false,
    setToolsExpanded: () => {}
  } as unknown as ExtensionUIContext;
  return { real, calls, answer: (value) => answer(value) };
}

describe("TabUi", () => {
  it("draws in front, remembers in the background, and sets the tab up again when it returns", () => {
    const { real, calls } = screen();
    let active = true;
    const onBackgroundNote = vi.fn();
    const ui = new TabUi(real, { isActive: () => active, onPendingChanged: () => {}, onBackgroundNote });
    ui.context.setStatus("s", "one");
    ui.context.setWidget("w", ["line"]);
    ui.context.onTerminalInput(() => undefined);
    expect(calls).toEqual(["setStatus:s,one", "setWidget:w", "onTerminalInput:"]);
    active = false;
    ui.detach();
    calls.length = 0;
    ui.context.setStatus("s", "two");
    ui.context.setWidget("gone", ["x"]);
    ui.context.setWidget("gone", undefined);
    ui.context.notify("finished");
    ui.context.setEditorText("draft");
    expect(calls).toEqual([]);
    expect(ui.context.getEditorText()).toBe("draft");
    expect(onBackgroundNote).toHaveBeenCalledWith("finished");
    active = true;
    ui.attach();
    expect(calls).toEqual(["setStatus:s,two", "setWidget:w", "onTerminalInput:", "notify:finished"]);
  });

  it("holds a background question until the tab is in front, then asks it", async () => {
    const { real, calls, answer } = screen();
    let active = false;
    const changes = vi.fn();
    const ui = new TabUi(real, { isActive: () => active, onPendingChanged: changes, onBackgroundNote: () => {} });
    const asked = ui.context.select("Allow bash?", ["yes", "no"]);
    expect(ui.pendingCount).toBe(1);
    expect(changes).toHaveBeenCalled();
    expect(calls).toEqual([]);
    active = true;
    ui.attach();
    await Promise.resolve();
    expect(calls).toContain("select:Allow bash?");
    answer("yes");
    expect(await asked).toBe("yes");
    expect(ui.pendingCount).toBe(0);
  });

  it("answers a waiting question as dismissed when its request is cancelled or the tab closes", async () => {
    const { real } = screen();
    const ui = new TabUi(real, { isActive: () => false, onPendingChanged: () => {}, onBackgroundNote: () => {} });
    const controller = new AbortController();
    const cancelled = ui.context.confirm("Go?", "really", { signal: controller.signal });
    controller.abort();
    expect(await cancelled).toBe(false);
    const closing = ui.context.input("Name?");
    ui.dispose();
    expect(await closing).toBeUndefined();
  });
});

describe("the tab bar", () => {
  const view = (title: string, extra: Partial<TabView> = {}): TabView => ({ title, activity: "idle", unread: false, interrupted: false, kind: "chat", active: false, ...extra });

  it("marks each tab's state and the one in front", () => {
    const bar = renderTabBar([view("main", { active: true }), view("tests", { activity: "working" }), view("deploy", { activity: "approval" }), view("old", { interrupted: true }), view("done", { unread: true })], 200);
    expect(bar).toBe("[ 1 main ]  2 *tests   3 ?deploy   4 !old   5 +done  Alt+T new · Alt+./, switch");
    expect(tabMarker({ activity: "approval", unread: true, interrupted: true })).toBe("?");
    expect(describeActivity({ activity: "idle", unread: false, interrupted: true })).toContain("interrupted");
  });

  it("shortens titles, then keeps the tabs around the front one, to fit the width", () => {
    const views = Array.from({ length: 9 }, (_, index) => view(`a fairly long title ${index}`, { active: index === 6 }));
    const narrow = renderTabBar(views, 40);
    expect(visibleWidth(narrow)).toBeLessThanOrEqual(40);
    expect(narrow).toContain("[ 7 ");
    expect(narrow).toMatch(/^\+\d/);
  });

  it("moves around and names tabs", () => {
    expect(stepIndex(0, 3, -1)).toBe(2);
    expect(stepIndex(2, 3, 1)).toBe(0);
    expect(tabTitle({ firstMessage: "fix   the\ntests", cwd: "/p", launchCwd: "/p" })).toBe("fix the tests");
    expect(tabTitle({ sessionName: "named", firstMessage: "x", cwd: "/q/other", launchCwd: "/p" })).toBe("other: named");
    expect(tabTitle({ cwd: "/p", launchCwd: "/p" })).toBe("new");
  });
});

describe("the terminal UI hooks", () => {
  it("wrap methods the installed terminal UI still has", () => {
    const proto = InteractiveMode.prototype as unknown as Record<string, unknown>;
    for (const name of WRAPPED_METHODS) expect(typeof proto[name]).toBe("function");
    for (const name of ["resetExtensionUI", "rebindCurrentSession", "renderCurrentSessionState", "subscribeToAgent", "applyRuntimeSettings", "setupAutocompleteProvider", "setupExtensionShortcuts", "handleEvent", "createProjectTrustContext", "clearStatusIndicator"]) {
      expect(typeof proto[name]).toBe("function");
    }
  });
});
