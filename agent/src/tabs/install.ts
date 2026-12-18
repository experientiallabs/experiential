/**
 * Tabs, wired into the terminal UI: the hooks on the agent's InteractiveMode that let the tab
 * controller follow it, the `/tabs` command, and how a start decides which tabs to reopen.
 *
 * The hooks wrap InteractiveMode's own methods (it is a public export of the agent package): its
 * start, the binding of a session's extensions (each session gets its tab's UI proxy), the widget
 * area (the tab bar sits on top of it), the prompt's submit handler (the crons tab takes no input)
 * and quitting (background runs are marked interrupted and the tabs saved). install.test.ts
 * checks every wrapped method still exists, so an upgrade that renames one fails the tests.
 */

import { existsSync } from "node:fs";
import { join } from "node:path";
import { type ExtensionFactory, InteractiveMode, type ExtensionUIContext } from "@earendil-works/pi-coding-agent";
import type { SessionLocks } from "../cli/session-lock.js";
import { type TabControllerOptions, TabController, type TabHost } from "./controller.js";
import { TabStore, resumeTabsWanted, writeResumeTabsSetting } from "./store.js";

/** The process-wide key of the running controller (pi-tab-patches.ts names the same symbol). */
export const TABS = Symbol.for("exp-code.tabs");

/** InteractiveMode's methods the tabs wrap. */
export const WRAPPED_METHODS = ["init", "createExtensionUIContext", "bindCurrentSessionExtensions", "renderWidgets", "setupEditorSubmitHandler", "shutdown"] as const;

/** The running controller, if the terminal UI runs with tabs. */
export function tabController(): TabController | undefined {
  return (process as unknown as Record<symbol, TabController | undefined>)[TABS];
}

type Method = (this: TabHost, ...args: unknown[]) => unknown;
let hooked = false;

/** Wrap InteractiveMode's methods once per process; they act only while a controller is installed. */
export function hookInteractiveMode(): void {
  if (hooked) return;
  hooked = true;
  const proto = InteractiveMode.prototype as unknown as Record<string, Method>;
  for (const name of WRAPPED_METHODS) if (typeof proto[name] !== "function") throw new Error(`exp-code tabs: InteractiveMode.${name} is missing`);
  const original = Object.fromEntries(WRAPPED_METHODS.map((name) => [name, proto[name]!])) as Record<(typeof WRAPPED_METHODS)[number], Method>;
  proto.init = async function (this: TabHost, ...args: unknown[]) {
    const controller = tabController();
    const first = controller !== undefined && !(this as unknown as { isInitialized?: boolean }).isInitialized;
    if (first) controller.attachHost(this);
    const result = await original.init.apply(this, args);
    if (first) controller.afterInit();
    return result;
  };
  proto.bindCurrentSessionExtensions = async function (this: TabHost, ...args: unknown[]) {
    const controller = tabController();
    controller?.setBinding(this.session);
    try {
      return await original.bindCurrentSessionExtensions.apply(this, args);
    } finally {
      controller?.setBinding(undefined);
    }
  };
  proto.createExtensionUIContext = function (this: TabHost, ...args: unknown[]) {
    const real = original.createExtensionUIContext.apply(this, args) as ExtensionUIContext;
    return tabController()?.wrapUi(real, this.session) ?? real;
  };
  proto.renderWidgets = function (this: TabHost, ...args: unknown[]) {
    const result = original.renderWidgets.apply(this, args);
    tabController()?.mountBar();
    return result;
  };
  proto.setupEditorSubmitHandler = function (this: TabHost, ...args: unknown[]) {
    const result = original.setupEditorSubmitHandler.apply(this, args);
    const submit = this.defaultEditor.onSubmit;
    this.defaultEditor.onSubmit = (text: string) => {
      const trimmed = text.trim();
      if (tabController()?.frontIsReadOnly() === true && trimmed !== "/quit" && trimmed !== "/exit" && trimmed !== "") {
        this.showWarning("The crons tab shows scheduled runs and takes no input. Alt+. / Alt+, switch tabs; /cron open <id> opens a run's transcript in a normal tab.");
        this.editor.setText(text);
        return;
      }
      if (tabController()?.frontIsReadOnly() === true && trimmed === "/exit") return this.defaultEditor.onSubmit?.call(this.defaultEditor, "/quit");
      return submit?.(text);
    };
    return result;
  };
  proto.shutdown = async function (this: TabHost, ...args: unknown[]) {
    if (!this.isShuttingDown) await tabController()?.beforeShutdown((args[0] as { fromSignal?: boolean } | undefined)?.fromSignal === true);
    return original.shutdown.apply(this, args);
  };
}

/** What a start asks of the tabs. */
export interface TabStartOptions {
  env: NodeJS.ProcessEnv;
  /** exp-code's home. */
  home: string;
  launchCwd: string;
  /** `--resume-tabs` / `--no-resume-tabs`. */
  flag?: boolean;
  /** The parsed arguments: an explicit session choice opens that session in front. */
  parsed: { continue?: boolean; resume?: boolean; session?: string; sessionId?: string; fork?: string; noSession?: boolean; messages?: string[] };
  locks: SessionLocks;
}

/**
 * Set up the tabs of an interactive start. Returns the arguments to start with: when the folder's
 * saved tabs reopen and nothing else was asked for, the tab that was in front opens as the
 * session (`--session <file>`).
 */
export function startTabs(args: string[], options: TabStartOptions): string[] {
  const dir = join(options.home, "tabs");
  const agentDir = join(options.home, "agent");
  const base: Omit<TabControllerOptions, "store" | "restore"> = { launchCwd: options.launchCwd, agentDir, locks: options.locks };
  let controllerOptions: TabControllerOptions = base;
  let finalArgs = args;
  if (options.parsed.noSession === true) {
    controllerOptions = { ...base, notice: "Tabs are not saved with --no-session." };
  } else {
    const store = new TabStore({ dir, cwd: options.launchCwd });
    const claim = store.claim();
    if ("owner" in claim) {
      controllerOptions = { ...base, notice: `Another exp-code (process ${claim.owner.pid}) has this folder's tabs open, so this window's tabs are not saved.` };
    } else {
      const resume = resumeTabsWanted(options.flag, options.env, dir);
      const restore = resume ? claim : { tabs: [] };
      controllerOptions = { ...base, store, restore };
      const explicit = options.parsed.continue === true || options.parsed.resume === true || options.parsed.session !== undefined || options.parsed.sessionId !== undefined || options.parsed.fork !== undefined;
      const front = restore.tabs.find((tab) => tab.id === restore.activeId) ?? restore.tabs[0];
      const prompt = (options.parsed.messages?.length ?? 0) > 0;
      if (!explicit && !prompt && front !== undefined && existsSync(front.sessionFile)) finalArgs = ["--session", front.sessionFile, ...args];
      try {
        store.cleanup();
      } catch {
        // Old tab files stay until the next start.
      }
    }
  }
  hookInteractiveMode();
  (process as unknown as Record<symbol, TabController>)[TABS] = new TabController(controllerOptions);
  return finalArgs;
}

const TAB_SUBCOMMANDS = [
  { value: "new", label: "new", description: "Open a new tab (optionally in another folder: /tabs new <folder>)" },
  { value: "close", label: "close", description: "Close the current tab, or tab N" },
  { value: "next", label: "next", description: "Go to the next tab" },
  { value: "prev", label: "prev", description: "Go to the previous tab" },
  { value: "restore on", label: "restore on", description: "Reopen this folder's tabs when exp-code starts here (default)" },
  { value: "restore off", label: "restore off", description: "Start with one new tab instead" }
];

/** `/tabs`: list, new, close, next, prev, a number, restore on|off. */
export function createTabsExtension(home: string): ExtensionFactory {
  return (pi) => {
    // `/resume` of a session another tab has open goes to that tab instead of opening it twice.
    pi.on("session_before_switch", (event, ctx) => {
      const controller = tabController();
      const tab = event.targetSessionFile === undefined ? undefined : controller?.tabForFile(event.targetSessionFile);
      if (controller === undefined || tab === undefined || tab === controller.activeTab) return undefined;
      ctx.ui.notify(`That session is open in tab ${controller.tabs.indexOf(tab) + 1}; switching to it.`, "info");
      setTimeout(() => void controller.activate(tab).catch(() => undefined), 0);
      return { cancel: true };
    });
    pi.registerCommand("tabs", {
      description: "Tabs: list them, /tabs new [folder], /tabs close [n], /tabs <n>, /tabs restore on|off (keys: Alt+T, Alt+W, Alt+. / Alt+,, Alt+1..9)",
      getArgumentCompletions: (prefix) => {
        const items = TAB_SUBCOMMANDS.filter((item) => item.value.startsWith(prefix.trim()));
        return items.length > 0 ? items : null;
      },
      handler: async (args, ctx) => {
        const controller = tabController();
        if (controller === undefined || ctx.mode !== "tui") {
          if (ctx.hasUI) ctx.ui.notify("Tabs work in the interactive terminal UI.", "warning");
          return;
        }
        const [sub = "", ...rest] = args.trim().split(/\s+/).filter((word) => word !== "");
        const index = Number(sub);
        // Tab changes run after this command returns: closing the tab the command runs in must not
        // wait for that same command.
        const later = (action: () => Promise<void>) =>
          setTimeout(() => void action().catch((error: unknown) => ctx.ui.notify(`Tabs: ${(error as Error).message}`, "error")), 0);
        if (sub === "" || sub === "list") ctx.ui.notify(controller.describe(), "info");
        else if (sub === "new") later(() => controller.newTab(rest.join(" ") || undefined));
        else if (sub === "close") later(() => controller.closeTab(rest[0] === undefined ? undefined : controller.tabs[Number(rest[0]) - 1]));
        else if (sub === "next") later(() => controller.step(1));
        else if (sub === "prev" || sub === "previous") later(() => controller.step(-1));
        else if (Number.isInteger(index) && index >= 1) later(() => controller.jump(index - 1));
        else if (sub === "restore" && (rest[0] === "on" || rest[0] === "off")) {
          writeResumeTabsSetting(join(home, "tabs"), rest[0] === "on");
          ctx.ui.notify(rest[0] === "on" ? "exp-code will reopen this folder's tabs when it starts here." : "exp-code will start with one new tab (--resume-tabs reopens them once).", "info");
        } else ctx.ui.notify("Usage: /tabs [list | new [folder] | close [n] | next | prev | <n> | restore on|off]", "warning");
      }
    });
  };
}
