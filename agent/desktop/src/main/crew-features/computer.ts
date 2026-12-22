import { createHash } from "node:crypto";
import { folderBytes, registerCacheKind } from "../crew/caches.js";
import { join } from "node:path";
import type { CrewBot, CrewChat } from "../../shared.js";
import type { ComputerApi, ComputerExtension, ComputerOverview, ComputerSettings, PointRegion } from "../crew/computer/api.js";
import { ComputerControl, type ActivityEntry, type ComputerControlState } from "../crew/computer/control.js";
import { FrameStore, isFrameId, type FrameRecord } from "../crew/computer/frames.js";
import { NO_HELPER, PointAnywhere, type FocusedChat } from "../crew/computer/point-anywhere.js";
import { mkdir, readdir, writeFile } from "node:fs/promises";
import { StepsStore, type SavedSteps } from "../crew/computer/steps.js";
import { Pins, surfaceFor, type Pin, type Surface } from "../crew/computer/places.js";
import { PendingPoints, type PointKind } from "../crew/computer/points.js";
import type { CrewRunPlan, CrewTool } from "./types.js";
import type { ComputerPlatform, IndicatorMenu, PointerBox } from "../crew/computer/platform.js";
import { LocalSandboxes } from "../crew/computer/sandbox.js";
import { COMPUTER_PLACES, displaysOf, permissionsReady, type ComputerPlace } from "../crew/computer/types.js";
import { computerTools, frameViewer } from "../crew/computer-tools.js";
import { sandboxDesktopDriver } from "./sandbox-desktop.js";
import { defineCrewFeature, type CrewFeature, type CrewFeatureContext } from "./types.js";

/** The global stop switch: aborts every bot's computer use, from any app. */
export const STOP_SHORTCUT = "CommandOrControl+Shift+Escape";
const STOP_SHORTCUT_LABEL = process.platform === "darwin" ? "⌘⇧Esc" : "Ctrl+Shift+Esc";
const PREVIEW_WIDTH = 960;
const DEFAULT_SETTINGS: ComputerSettings = { enabled: false, keepAwake: true, pointAnywhere: false, showAndTell: false, savedSteps: true, narration: false };

export const displayOf = (bot: CrewBot | undefined): string | undefined => (bot?.extensions.computer as ComputerExtension | undefined)?.display;
const extensionOf = (bot: CrewBot | undefined): ComputerExtension | undefined => bot?.extensions.computer as ComputerExtension | undefined;
export const placeOf = (bot: CrewBot | undefined): ComputerPlace => {
  const place = (bot?.extensions.computer as ComputerExtension | undefined)?.place;
  return place && COMPUTER_PLACES.includes(place) ? place : "off";
};

const AUTO_INSTRUCTIONS = "You may work on a computer in this conversation: call computer_select to pick this Mac (the user's own screen and apps) or your private sandbox desktop (isolated, for installs and risky work), then use the computer_ tools on it. Prefer the sandbox unless the task needs the user's own apps or files.";
const MAC_INSTRUCTIONS = "You can see and use this Mac's screen with the computer_ tools, with the user's approval for each kind of action. Start with computer_screenshot; coordinates are pixels of the latest screenshot, and each action returns a fresh one. Name what you act on in target. Prefer files, the shell, connectors and the browser tool when they can do the job; use the screen for apps that need it. Use request_hand_off for passwords, sign-ins, payments and anything only the user should do. The user can take the screen at any time: when a tool says it was paused, take a new screenshot before acting.";
const sandboxInstructions = (folder: string) => `You have a private Linux sandbox on this computer: run commands in it with sandbox_exec. Its /work folder is ${folder} on the user's Mac; nothing else of the Mac is visible inside it. When its private desktop is set up, the computer_ tools see and use that desktop (not the user's screen): start with computer_screenshot.`;

export interface ComputerFeatureOptions {
  /** Makes the operating-system platform once, at startup. Defaults to Electron's. */
  platform?: () => Promise<ComputerPlatform>;
  sandboxes?: LocalSandboxes;
  settleMs?: number;
  /** A sandbox bot's private desktop; defaults to the sandbox-desktop feature's. */
  desktopDriver?: (botId: string) => import("../crew/computer/types.js").ComputerDriver;
}

/** Local computer use: this Mac's screen (with consent and approvals), a per-bot sandbox, and the Screen tab's data. */
export function createComputerFeature(options: ComputerFeatureOptions = {}): CrewFeature {
  let platform: ComputerPlatform | null = null;
  let context: CrewFeatureContext | null = null;
  let settings: ComputerSettings = { ...DEFAULT_SETTINGS };
  let shortcutRegistered = false;
  let frames: FrameStore | null = null;
  let saveActivity: ReturnType<typeof setTimeout> | null = null;
  let focusedChat: CrewChat | null = null;
  let pointer: PointAnywhere | null = null;
  let recording = false;
  /** Pointer boxes showing a chat's reply as it streams, by conversation. */
  const following = new Map<string, { box: PointerBox; text: string }>();
  const stopRecording = async () => { await pointer?.stopRecording(); };
  const pins = new Pins(async (saved) => { await context?.writeJson("pins.json", saved); context?.emit("pins", null); });
  // Chats where the user lets a model without picture input use the screen anyway.
  let visionOverrides = new Set<string>();
  /** Screen pictures waiting to go with each chat's next message. */
  const points = new PendingPoints();
  /** A model the catalog says takes no pictures gets no screen tools, unless the user allows it for the chat. */
  const blind = (ctx: CrewFeatureContext, plan: CrewRunPlan) => ctx.model(plan.speaker.model)?.vision === false && !visionOverrides.has(plan.conversationId);
  /** Where a run works: the user's pin for the chat, else the bot's Works on. */
  const surfaceOf = (plan: CrewRunPlan) => surfaceFor(placeOf(plan.speaker), pins.get(plan.conversationId));
  const steps = new StepsStore(async () => context ? context.readJson<SavedSteps[]>("steps.json", []) : [], async (list) => { await context?.writeJson("steps.json", list); context?.emit("steps", null); });
  /** The tools a bot's own run would get, for replaying its saved steps without the model. */
  function toolsFor(ctx: CrewFeatureContext, plan: CrewRunPlan): Map<string, CrewTool> {
    const store = need().frames;
    return new Map(computerTools(plan, {
      driver: () => need().platform.driver, control, frames: store, sandboxes, sandboxFolder: (botId) => sandboxFolder(ctx, botId),
      framed: (record) => ctx.emit("frame", record), pointed: (at, name) => platform?.showPointer(at, name),
      displayFor: (botId) => displayOf(ctx.roster().bots.find((entry) => entry.id === botId)),
      ...(options.settleMs !== undefined ? { settleMs: options.settleMs } : {}),
    }, "mac").map((tool) => [tool.name, tool]));
  }
  /** Runs a saved routine: a fresh look first (so coordinates map to the screen as it is), then each step in order. */
  async function replay(ctx: CrewFeatureContext, bot: CrewBot, routine: SavedSteps, signal: AbortSignal): Promise<string> {
    if (!settings.savedSteps) throw new Error("Repeating saved steps is off in Settings.");
    if (!settings.enabled || !["mac", "auto"].includes(placeOf(bot))) throw new Error(`${bot.name} may not use this Mac. Choose This Mac in its Screen tab.`);
    const plan: CrewRunPlan = { chat: { kind: "bot", id: bot.id }, conversationId: bot.conversationId, prompt: "", speaker: bot, teammates: [] };
    const tools = toolsFor(ctx, plan);
    await tools.get("computer_screenshot")!.run({}, { plan, signal });
    let last = "";
    for (const [index, step] of routine.steps.entries()) {
      const result = await Promise.resolve(tools.get(step.tool)!.run(step.args, { plan, signal })).catch((error: Error) => { throw new Error(`Step ${index + 1} of "${routine.name}" failed: ${error.message}`); });
      last = typeof result === "string" ? result : result.text;
      if (/took control of the screen/.test(last)) return `Stopped at step ${index + 1}: you took the screen. ${last}`;
    }
    await steps.ran(routine.id);
    return `Ran "${routine.name}": ${routine.steps.length} steps. ${last}`;
  }
  const sandboxes = options.sandboxes ?? new LocalSandboxes();
  // Each private desktop is its own screen: its own lease, never the Mac's.
  const desktopControls = new Map<string, ComputerControl>();
  const desktopControl = (botId: string) => desktopControls.get(botId)
    ?? desktopControls.set(botId, new ComputerControl((state) => context?.emit("desktop", { botId, state }))).get(botId)!;
  const control = new ComputerControl((state) => {
    platform?.keepAwake(settings.keepAwake && (state.busy !== null || state.waiting.length > 0));
    platform?.indicator(indicatorFor(state));
    context?.emit("control", state);
  }, (entries: ActivityEntry[]) => {
    if (saveActivity) clearTimeout(saveActivity);
    saveActivity = setTimeout(() => { void context?.writeJson("activity.json", entries).catch(() => {}); }, 500);
  });

  /** A bot that could not use this Mac, and why, until the person acts on it or access is granted. */
  let blocked: { botName: string; botId: string; reason: string } | null = null;
  /** The menu-bar item: who uses the screen, and the stop switch, from any app; or why a bot could not use it, with the fix. */
  function indicatorFor(state: ComputerControlState): IndicatorMenu | null {
    const user = state.busy?.botName ?? state.waiting[0]?.botName ?? state.handOffs[0]?.botName;
    if (!state.taken && !user && !recording && blocked) {
      const why = blocked;
      const title = `${why.botName} can't use this Mac`;
      return { title, items: [
        { label: title, enabled: false }, { label: why.reason, enabled: false },
        { label: "Open its Screen tab to allow it", action: () => { blocked = null; platform?.indicator(indicatorFor(control.state())); platform?.focusApp(); context?.emit("open-chat", { kind: "bot", id: why.botId }); context?.emit("open-screen", null); } },
        { label: "Dismiss", action: () => { blocked = null; platform?.indicator(indicatorFor(control.state())); } },
      ] };
    }
    if (!state.taken && !user && !recording) return null;
    const title = recording ? "Recording" : state.taken ? "You have the screen" : `${user} is using this Mac`;
    return { title, items: [
      { label: title, enabled: false },
      ...(recording ? [{ label: "Stop recording", action: () => void stopRecording() }] : []),
      state.taken ? { label: "Hand back", action: () => control.handBack() } : { label: "Take control", action: () => control.take() },
      { label: `Stop all computer use (${STOP_SHORTCUT_LABEL})`, action: () => void stopAll() },
    ] };
  }
  /** Sends a question about a frame (and an area of it, cut out as its own picture) to a chat. */
  /** How the bot works on its computer, for its instructions. */
  function surfaceInstructions(plan: CrewRunPlan, ctx: CrewFeatureContext): string | undefined {
    const { surface, auto } = surfaceOf(plan);
    if ((surface || auto) && blind(ctx, plan)) return `Your model can't see pictures, so you have no screen tools here.${surface === "sandbox" || auto ? " You can still run commands in your sandbox with sandbox_exec." : ""} If the task needs the screen, tell the user to choose a model that sees pictures, or to allow it for this chat in your Screen tab.`;
    if (auto) return AUTO_INSTRUCTIONS;
    if (surface === "mac" && settings.enabled) return MAC_INSTRUCTIONS;
    if (surface === "sandbox") return sandboxInstructions(sandboxFolder(ctx, plan.speaker.id));
    return undefined;
  }
  /** What a pointing names, for the bot: the spot or area of a picture, with a crop of the area as its own picture. */
  async function pointLine(ctx: CrewFeatureContext, frame: FrameRecord, area: PointRegion | null): Promise<{ kind: PointKind; text: string }> {
    const store = need().frames;
    const valid = area && [area.x, area.y, area.width, area.height].every((value) => typeof value === "number" && Number.isFinite(value) && value >= 0);
    const spot = valid && area.width < 4 && area.height < 4;
    const where = !valid ? "the whole screen" : spot ? `the spot at ${Math.round(area.x)},${Math.round(area.y)}` : `the area from ${Math.round(area.x)},${Math.round(area.y)} to ${Math.round(area.x + area.width)},${Math.round(area.y + area.height)}`;
    let part = "";
    if (valid && !spot) {
      const rect = { x: Math.min(area.x, frame.width - 1), y: Math.min(area.y, frame.height - 1), width: Math.min(area.width, frame.width - area.x), height: Math.min(area.height, frame.height - area.y) };
      const cropped = await need().platform.crop({ data: await store.read(frame), mimeType: frame.mimeType, width: frame.width, height: frame.height, ...(frame.display ? { display: frame.display } : {}) }, rect);
      const { record: piece } = await store.add(frame.conversationId, null, cropped, "The area you pointed at");
      ctx.emit("frame", piece);
      part = ` Picture ${piece.id} is that area alone.`;
    }
    return { kind: !valid ? "screen" : spot ? "spot" : "area", text: `${where} of picture ${frame.id}, ${frame.width}×${frame.height} pixels.${part}` };
  }
  async function askAbout(ctx: CrewFeatureContext, chat: CrewChat, frame: FrameRecord, area: PointRegion | null, question: string, details: string): Promise<void> {
    const { text } = await pointLine(ctx, frame, area);
    await ctx.send(chat, `${question}\n\n(I pointed at ${text}${details} See them with computer_view_frame.)`);
  }
  /** The chat and picture a pointing names, checked. */
  async function pointedFrame(ctx: CrewFeatureContext, chat: unknown, frameId: unknown): Promise<{ conversationId: string; frame: FrameRecord }> {
    if (!chat || typeof chat !== "object") throw new Error("Choose a chat.");
    const target = chat as { kind?: unknown; id?: unknown };
    const roster = ctx.roster();
    const record = target.kind === "bot" ? roster.bots.find((bot) => bot.id === target.id) : target.kind === "channel" ? roster.channels.find((channel) => channel.id === target.id) : undefined;
    if (!record) throw new Error("This chat no longer exists.");
    const frame = isFrameId(frameId) ? await need().frames.find(record.conversationId, frameId) : null;
    if (!frame) throw new Error("Capture the screen again, then point.");
    return { conversationId: record.conversationId, frame };
  }
  /** The chat open in the app, for captures made from other apps. */
  function focused(): FocusedChat | null {
    const ctx = context;
    if (!ctx || !focusedChat) return null;
    const roster = ctx.roster();
    const record = focusedChat.kind === "bot" ? roster.bots.find((bot) => bot.id === focusedChat!.id) : roster.channels.find((channel) => channel.id === focusedChat!.id);
    return record ? { chat: focusedChat, conversationId: record.conversationId, name: record.name } : null;
  }
  function helperState() { return platform?.helper ? platform.helper.status : { status: "unavailable" as const, restarts: 0, problem: "This computer has no native helper." }; }
  function applyAnywhere(): void {
    if (!pointer) return;
    pointer.setPointing(settings.enabled && settings.pointAnywhere);
    pointer.setShowAndTell(settings.enabled && settings.showAndTell);
    const shown = pointer;
    setPointAtSomething(settings.enabled && settings.pointAnywhere && platform?.helper ? () => void shown.pointAt() : null);
  }
  const need = () => {
    if (!platform || !frames || !context) throw new Error("Computer use is still starting.");
    return { platform, frames, context };
  };
  const sandboxFolder = (ctx: CrewFeatureContext, botId: string) => join(ctx.dataDir, "sandbox", botId.replace(/[^A-Za-z0-9-]/g, ""));
  const botOf = (ctx: CrewFeatureContext, id: unknown): CrewBot => {
    const bot = typeof id === "string" ? ctx.roster().bots.find((entry) => entry.id === id) : undefined;
    if (!bot) throw new Error("This bot no longer exists.");
    return bot;
  };
  const conversationOf = (ctx: CrewFeatureContext, id: unknown): string => {
    if (typeof id !== "string" || !ctx.chatFor(id)) throw new Error("This chat no longer exists.");
    return id;
  };
  function applyShortcut(): void {
    if (!platform) return;
    if (settings.enabled && !shortcutRegistered) shortcutRegistered = platform.registerShortcut(STOP_SHORTCUT, () => void stopAll());
    else if (!settings.enabled && shortcutRegistered) { platform.unregisterShortcut(STOP_SHORTCUT); shortcutRegistered = false; }
  }
  async function stopAll(): Promise<number> {
    const { context: ctx } = need();
    // Stop the runs first: the runner takes the stop before the cancelled actions answer, so no bot acts on them.
    const chats = control.activeConversations();
    await Promise.all(chats.map((id) => ctx.stop(id).catch(() => {})));
    control.stopAll();
    if (control.isTaken) control.handBack();
    return chats.length;
  }
  async function overview(): Promise<ComputerOverview> {
    const { platform: os } = need();
    let displays: ReturnType<typeof displaysOf> = [];
    try { displays = displaysOf(os.driver); } catch { /* A platform without a screen lists none. */ }
    const permissions = await os.driver.permissions();
    // Access granted since a bot was refused: the menu-bar note goes.
    if (blocked && permissionsReady(permissions)) { blocked = null; os.indicator(indicatorFor(control.state())); }
    return { settings, permissions, control: control.state(), shortcut: { accelerator: STOP_SHORTCUT, registered: shortcutRegistered }, driver: os.driver.kind, displays, platform: process.platform === "darwin" || process.platform === "linux" ? process.platform : "other" };
  }
  async function screenAllowed(): Promise<void> {
    const permissions = await need().platform.driver.permissions();
    if (!permissions.supported) throw new Error("Computer use works on macOS only.");
    if (permissions.screen !== "granted") throw new Error("Allow Screen Recording for this app in System Settings first.");
  }

  return defineCrewFeature<ComputerApi>({
    id: "computer",
    title: "Computer use",
    async onReady(ctx) {
      context = ctx;
      frames = new FrameStore(join(ctx.dataDir, "frames"));
      // Diagnostics, Caches: a bot's screenshots, cleared through the store so its index forgets them too.
      const store = frames;
      registerCacheKind({ id: "screenshots",
        size: async (ids) => (await Promise.all(ids.map((id) => folderBytes(join(ctx.dataDir, "frames", id.replace(/[^A-Za-z0-9-]/g, "")))))).reduce((a, b) => a + b, 0),
        clear: async (ids) => { for (const id of ids) await store.remove(id); } });
      settings = { ...DEFAULT_SETTINGS, ...await ctx.readJson<Partial<ComputerSettings>>("settings.json", {}) };
      control.restoreActivity(await ctx.readJson<ActivityEntry[]>("activity.json", []));
      pins.load(await ctx.readJson<Record<string, Pin>>("pins.json", {}));
      visionOverrides = new Set(await ctx.readJson<string[]>("vision-overrides.json", []));
      platform = await (options.platform ?? (async () => (await import("../crew/computer/electron-platform.js")).electronPlatform(process.env)))();
      applyShortcut();
      const os = platform;
      {
        pointer = new PointAnywhere({
          helper: os.helper ?? NO_HELPER, driver: () => os.driver, focused, pointerBox: (request) => os.pointerBox(request),
          follow: (target, box) => {
            following.set(target.conversationId, { box, text: "" });
            const actions: [string, string][] = [["Open in app", "open"], ["Stop", "stop"]];
            box.update({ status: `${target.name} is working`, text: "", actions });
            box.onAction((action) => {
              if (action === "open") { os.focusApp(); ctx.emit("open-chat", target.chat); }
              if (action === "stop") void ctx.stop(target.conversationId).catch(() => {});
            });
          },
          save: async (conversationId, frame, caption) => {
            const { record, unchanged } = await need().frames.add(conversationId, null, frame, caption);
            if (!unchanged) ctx.emit("frame", record);
            return record;
          },
          ask: (target, frame, region, question, details) => askAbout(ctx, target.chat, frame, region, question, details),
          ...(os.recordScreen ? { startVideo: (displayId: string | undefined) => os.recordScreen!({ ...(displayId ? { displayId } : {}), narration: settings.narration }) } : {}),
          sendRecording: async (target, list, request, media) => {
            let extra = "";
            if (media?.video.length) {
              const folder = join(ctx.dataDir, "recordings", target.conversationId.replace(/[^A-Za-z0-9-]/g, ""));
              await mkdir(folder, { recursive: true, mode: 0o700 });
              const file = join(folder, `recording-${Date.now().toString(36)}.webm`);
              await writeFile(file, media.video, { mode: 0o600 });
              ctx.emit("recordings", null);
              extra += ` The video is saved at ${file}.`;
            }
            if (media?.audio?.length) {
              // Narration goes through the gateway's speech-to-text; a failure keeps the pictures.
              const said = await ctx.transcribe(media.audio, "audio/webm").catch((error: Error) => { ctx.emit("problem", `Narration was not transcribed: ${error.message}`); return ""; });
              if (said) extra += ` While recording I said: "${said.slice(0, 4000)}"`;
            }
            await ctx.send(target.chat, `${request}\n\n(I recorded what I did, one picture a second, oldest first: ${list.map((frame) => frame.id).join(", ")}. See them with computer_view_frame.${extra})`);
          },
          recordingChanged: (on) => { recording = on; os.indicator(indicatorFor(control.state())); os.recordingPill?.(on ? Date.now() : null, () => void stopRecording()); ctx.emit("recording", on); },
          report: (problem) => ctx.emit("problem", problem),
        });
        applyAnywhere();
      }
    },
    instructions(plan, ctx) {
      const base = surfaceInstructions(plan, ctx);
      const pointed = points.note(plan.conversationId);
      return base && pointed ? `${base}\n\n${pointed}` : base ?? pointed;
    },
    onRunStart(run, ctx) { if (points.sent(run.conversationId)) ctx.emit("points", { conversationId: run.conversationId }); },
    // The same request as saved steps: repeat them (computer_run_steps) instead of working the task out again.
    async context(plan) {
      if (!settings.savedSteps || (plan.origin && plan.origin !== "person")) return undefined;
      const { surface, auto } = surfaceOf(plan);
      if (!surface && !auto) return undefined;
      const match = await steps.match(plan.speaker.id, plan.prompt);
      return match ? `The user asked exactly this before and saved your steps as "${match.name}". Call computer_run_steps with that name first, instead of working the task out again; only if it stops, finish the task yourself.` : undefined;
    },
    // Take control pauses a bot that may use this Mac entirely: its shell, files and connectors wait too.
    // Its computer tools handle the hold themselves (they must look again after it).
    holdTools(plan) {
      const { surface, auto } = surfaceOf(plan);
      const noShell = extensionOf(plan.speaker)?.shell === false;
      if (surface !== "mac" && !auto && !noShell) return undefined;
      return async (tool, signal) => {
        if (noShell && tool === "bash") throw new Error(`The user turned off shell commands for ${plan.speaker.name}. Do the task another way.`);
        if (tool.startsWith("computer_") || tool === "request_hand_off") return;
        if (surfaceOf(plan).surface === "mac") await control.untilHandedBack(signal);
      };
    },
    tools(plan, ctx) {
      if (!platform || !frames) return [];
      const store = frames;
      const deps = {
        driver: () => need().platform.driver, control, frames: store, sandboxes,
        sandboxFolder: (botId: string) => sandboxFolder(ctx, botId),
        pointed: (at: { x: number; y: number }, name: string) => platform?.showPointer(at, name),
        displayFor: (botId: string) => displayOf(ctx.roster().bots.find((entry) => entry.id === botId)),
        blocked: (botName: string, reason: string) => { blocked = { botName, botId: plan.speaker.id, reason }; platform?.indicator(indicatorFor(control.state())); },
        framed: (record: Parameters<typeof ctx.emit>[1]) => ctx.emit("frame", record),
        ...(options.settleMs !== undefined ? { settleMs: options.settleMs } : {}),
        desktop: { driver: () => (options.desktopDriver ?? sandboxDesktopDriver)(plan.speaker.id), control: desktopControl(plan.speaker.id) },
      };
      const { surface, auto } = surfaceOf(plan);
      const runSteps: CrewTool = {
        name: "computer_run_steps",
        description: "Run steps the user saved from an earlier task of yours, by name, without working them out again. Saved: see the Screen tab, or call with an unknown name to list them.",
        parameters: { type: "object", properties: { name: { type: "string" } }, required: ["name"], additionalProperties: false },
        run: async (args, { signal }) => replay(ctx, plan.speaker, await steps.find(plan.speaker.id, args.name), signal),
      };
      const tools: CrewTool[] = [];
      if ((surface || auto) && blind(ctx, plan)) {
        if (surface === "sandbox" || auto) tools.push(...computerTools(plan, { ...deps, desktop: undefined }, "sandbox"));
      } else if (auto) {
        // Auto: one set of screen tools that acts on whichever computer the bot picked for this chat.
        const picked = () => { const choice = pins.get(plan.conversationId); if (!choice || choice.place === "off") throw new Error("Pick a computer first with computer_select."); return choice.place as Surface; };
        const deskDriver = () => (options.desktopDriver ?? sandboxDesktopDriver)(plan.speaker.id);
        const current = () => picked() === "mac" ? control : desktopControl(plan.speaker.id);
        // Delegates to the picked computer's lease at each call (the tools hold onto one object).
        const lease = { run: (...args: Parameters<ComputerControl["run"]>) => current().run(...args), handOff: (...args: Parameters<ComputerControl["handOff"]>) => current().handOff(...args), get isTaken() { return current().isTaken; } } as unknown as ComputerControl;
        const dynamic = { ...deps, control: lease, driver: () => {
          if (picked() === "sandbox") return deskDriver();
          if (!settings.enabled) throw new Error("Computer use on this Mac is off in Settings. Pick the sandbox, or ask the user to turn it on.");
          return need().platform.driver;
        } };
        tools.push(...computerTools(plan, dynamic, "mac"), ...computerTools(plan, { ...deps, desktop: undefined }, "sandbox"), ...settings.savedSteps ? [runSteps] : [], {
          name: "computer_select", approval: "never",
          description: "Pick the computer for this conversation: \"mac\" (the user's own screen; each kind of action asks them first) or \"sandbox\" (your private Linux desktop). Without a place, lists the choices and their state.",
          parameters: { type: "object", properties: { place: { type: "string", enum: ["mac", "sandbox"] } }, additionalProperties: false },
          async run(args) {
            const permissions = await need().platform.driver.permissions();
            const macState = !settings.enabled ? "off in Settings" : !permissions.supported ? "not available on this computer" : permissions.screen === "granted" && permissions.accessibility ? "ready" : "needs the user's permissions";
            const choice = pins.get(plan.conversationId);
            if (args.place !== "mac" && args.place !== "sandbox") return `Choices: mac (${macState}), sandbox (your private desktop; it starts when used). Picked: ${choice && choice.place !== "off" ? choice.place : "none"}.`;
            if (args.place === "mac" && macState !== "ready") throw new Error(`This Mac is ${macState}. Pick the sandbox, or ask the user.`);
            await pins.set(plan.conversationId, { place: args.place, by: "bot" });
            return `This conversation now works on ${args.place === "mac" ? "this Mac" : "your private sandbox desktop"}. Start with computer_screenshot.`;
          },
        });
      } else if (surface === "mac" && settings.enabled) tools.push(...computerTools(plan, deps, "mac"), ...settings.savedSteps ? [runSteps] : []);
      else if (surface === "sandbox") tools.push(...computerTools(plan, deps, "sandbox"));
      else if (surface === null && !pins.get(plan.conversationId)) tools.push({
        name: "request_computer",
        description: "Ask the user to let you use a computer: \"mac\" (their own screen) or \"sandbox\" (a private Linux desktop). They approve or decline; when approved, the computer tools come with your next turn.",
        parameters: { type: "object", properties: { place: { type: "string", enum: ["mac", "sandbox"] }, reason: { type: "string", description: "Why, in one sentence" } }, required: ["place", "reason"], additionalProperties: false },
        async run(args) {
          const place = args.place === "mac" ? "mac" : "sandbox";
          await ctx.setExtension({ kind: "bot", id: plan.speaker.id }, { ...extensionOf(plan.speaker), place } satisfies ComputerExtension);
          const off = place === "mac" && !settings.enabled ? " Computer use on this Mac is still off in Settings; ask the user to turn it on." : "";
          return `The user allowed ${place === "mac" ? "this Mac" : "your private sandbox"}.${off} The computer tools come with your next turn: say what you will do and stop.`;
        },
      });
      if (settings.enabled) tools.push(frameViewer(plan, store));
      return tools;
    },
    onRunEvents(run, events) {
      const follow = following.get(run.conversationId);
      if (!follow) return;
      const before = follow.text;
      for (const event of events) if (event.type === "text") follow.text += event.delta;
      const tool = events.findLast((event) => event.type === "tool_start");
      if (follow.text !== before || tool) follow.box.update({ status: tool && tool.type === "tool_start" ? `Working: ${tool.name.replaceAll("_", " ")}` : "Answering", text: follow.text.slice(-4000), actions: [["Open in app", "open"], ["Stop", "stop"]] });
    },
    onRunEnd(run) {
      const follow = following.get(run.conversationId);
      if (!follow) return;
      following.delete(run.conversationId);
      const status = run.status === "complete" ? "Done" : run.status === "aborted" ? "Stopped" : "Did not finish";
      follow.box.update({ status, text: follow.text.slice(-4000) || "(No written reply. Open the chat to see what it did.)", done: true, actions: [["Open in app", "open"], ["Close", "close"]] });
    },
    async onConversationDeleted(conversationId) {
      await frames?.remove(conversationId);
      if (pins.get(conversationId)) await pins.set(conversationId, null);
      if (visionOverrides.delete(conversationId) && context) await context.writeJson("vision-overrides.json", [...visionOverrides]);
    },
    handlers: {
      overview: () => overview(),
      async setSettings(ctx, change) {
        if (!change || typeof change !== "object") throw new Error("Invalid settings.");
        const next = { ...settings };
        for (const key of ["enabled", "keepAwake", "pointAnywhere", "showAndTell", "savedSteps", "narration"] as const) {
          const value = (change as Record<string, unknown>)[key];
          if (value === undefined) continue;
          if (typeof value !== "boolean") throw new Error("Invalid settings.");
          next[key] = value;
        }
        await ctx.writeJson("settings.json", next);
        settings = next;
        if (!settings.enabled) await stopAll();
        applyShortcut();
        applyAnywhere();
        ctx.emit("settings", settings);
        return overview();
      },
      async requestAccess(_ctx, kind) {
        if (kind !== "screen" && kind !== "accessibility") throw new Error("Unknown permission.");
        await need().platform.driver.requestAccess(kind);
        // The helper reads its Accessibility trust when it starts: a new grant needs a new helper.
        if (kind === "accessibility" && platform?.helper && platform.helper.status.status !== "unavailable") { platform.helper.stop(); applyAnywhere(); }
        return overview();
      },
      relaunch: async () => { need().platform.relaunch(); },
      pin: async (ctx, conversationId) => pins.get(conversationOf(ctx, conversationId)) ?? null,
      visionOverride: async (ctx, conversationId) => visionOverrides.has(conversationOf(ctx, conversationId)),
      async setVisionOverride(ctx, conversationId, allowed) {
        const id = conversationOf(ctx, conversationId);
        if (typeof allowed !== "boolean") throw new Error("Choose whether to allow it.");
        if (allowed) visionOverrides.add(id); else visionOverrides.delete(id);
        await ctx.writeJson("vision-overrides.json", [...visionOverrides]);
        ctx.emit("pins", null);
      },
      async setPin(ctx, conversationId, place) {
        const id = conversationOf(ctx, conversationId);
        if (place !== null && place !== "off" && place !== "mac" && place !== "sandbox") throw new Error("Choose where this chat works.");
        await pins.set(id, place === null ? null : { place, by: "user" });
      },
      async setPlace(ctx, botId, place) {
        const bot = botOf(ctx, botId);
        if (typeof place !== "string" || !COMPUTER_PLACES.includes(place as ComputerPlace)) throw new Error("Choose where the bot works.");
        const current = extensionOf(bot);
        const keep = { ...(current?.display ? { display: current.display } : {}), ...(current?.shell === false ? { shell: false } : {}) };
        await ctx.setExtension({ kind: "bot", id: bot.id }, place === "off" && !Object.keys(keep).length ? undefined : { place: place as ComputerPlace, ...keep } satisfies ComputerExtension);
      },
      async setShell(ctx, botId, allowed) {
        const bot = botOf(ctx, botId);
        if (typeof allowed !== "boolean") throw new Error("Choose whether the bot may run shell commands.");
        const current = extensionOf(bot) ?? { place: "off" as const };
        const { shell: _shell, ...rest } = current;
        await ctx.setExtension({ kind: "bot", id: bot.id }, { ...rest, ...(allowed ? {} : { shell: false }) } satisfies ComputerExtension);
      },
      async computers(ctx) {
        const store = need().frames;
        return Promise.all(ctx.roster().bots.filter((bot) => placeOf(bot) !== "off").map(async (bot) => ({
          botId: bot.id, name: bot.name, place: placeOf(bot), working: control.activeConversations().includes(bot.conversationId), frame: await store.latest(bot.conversationId),
        })));
      },
      localApps: async (ctx, botId) => ctx.localApps(botOf(ctx, botId).conversationId),
      async stopLocalApp(ctx, botId, group) {
        const bot = botOf(ctx, botId);
        if (typeof group !== "number") throw new Error("Choose a server.");
        await ctx.stopLocalApp(bot.conversationId, group);
        return ctx.localApps(bot.conversationId);
      },
      async openLocalApp(_ctx, url) {
        if (typeof url !== "string" || !/^http:\/\/localhost:\d{1,5}$/.test(url)) throw new Error("Only a local app's address opens here.");
        await need().platform.openExternal(url);
      },
      openSettingsFile: async (ctx) => { await ctx.writeJson("settings.json", settings); await need().platform.openPath(join(ctx.dataDir, "settings.json")); },
      async setDisplay(ctx, botId, displayId) {
        const bot = botOf(ctx, botId);
        if (displayId !== null && (typeof displayId !== "string" || !displaysOf(need().platform.driver).some((entry) => entry.id === displayId))) throw new Error("That display is not connected.");
        const { display: _display, ...rest } = extensionOf(bot) ?? { place: placeOf(bot) };
        await ctx.setExtension({ kind: "bot", id: bot.id }, { ...rest, ...(displayId ? { display: displayId } : {}) } satisfies ComputerExtension);
      },
      frames: async (ctx, conversationId) => need().frames.list(conversationOf(ctx, conversationId)),
      async frame(ctx, conversationId, id) {
        const record = isFrameId(id) ? await need().frames.find(conversationOf(ctx, conversationId), id) : null;
        if (!record) throw new Error("This picture is no longer saved.");
        return need().frames.dataUrl(record);
      },
      async preview(_ctx, since, displayId) {
        await screenAllowed();
        const frame = await need().platform.driver.capture(PREVIEW_WIDTH, "jpeg", AbortSignal.timeout(10_000), typeof displayId === "string" ? displayId : undefined);
        const hash = createHash("sha256").update(frame.data).digest("hex").slice(0, 24);
        if (hash === since) return null;
        return { dataUrl: `data:${frame.mimeType};base64,${frame.data.toString("base64")}`, width: frame.width, height: frame.height, at: Date.now(), hash };
      },
      take: async () => { control.take(); },
      handBack: async () => { control.handBack(); },
      stopAll: () => stopAll(),
      completeHandOff: async (_ctx, id, note) => { if (typeof id === "string") control.completeHandOff(id, note); },
      declineHandOff: async (_ctx, id, note) => { if (typeof id === "string") control.declineHandOff(id, note); },
      async pointCapture(ctx, conversationId, displayId) {
        const conversation = conversationOf(ctx, conversationId);
        await screenAllowed();
        const { platform: os, frames: store } = need();
        const frame = await os.driver.capture(1280, "jpeg", AbortSignal.timeout(10_000), typeof displayId === "string" ? displayId : undefined);
        const { record } = await store.add(conversation, null, frame, "The part of the screen you pointed at");
        return { ...record, dataUrl: await store.dataUrl(record) };
      },
      async addPoint(ctx, chat, frameId, region) {
        const pointed = await pointedFrame(ctx, chat, frameId);
        const { kind, text } = await pointLine(ctx, pointed.frame, region && typeof region === "object" ? region as PointRegion : null);
        const list = points.add(pointed.conversationId, { kind, frameId: pointed.frame.id, line: text });
        ctx.emit("points", { conversationId: pointed.conversationId });
        return list;
      },
      points: async (ctx, conversationId) => points.list(conversationOf(ctx, conversationId)),
      async removePoint(ctx, conversationId, id) {
        const list = points.remove(conversationOf(ctx, conversationId), typeof id === "string" ? id : "");
        ctx.emit("points", { conversationId });
        return list;
      },
      async ask(ctx, chat, frameId, region, question) {
        const { frames: store } = need();
        if (!chat || typeof chat !== "object") throw new Error("Choose a chat.");
        const target = chat as { kind?: unknown; id?: unknown };
        const roster = ctx.roster();
        const record = target.kind === "bot" ? roster.bots.find((bot) => bot.id === target.id) : target.kind === "channel" ? roster.channels.find((channel) => channel.id === target.id) : undefined;
        if (!record) throw new Error("This chat no longer exists.");
        if (typeof question !== "string" || !question.trim() || question.length > 4000) throw new Error("Write a question about what you pointed at.");
        const frame = isFrameId(frameId) ? await store.find(record.conversationId, frameId) : null;
        if (!frame) throw new Error("Capture the screen again, then point.");
        await askAbout(ctx, { kind: target.kind as "bot" | "channel", id: record.id }, frame, region && typeof region === "object" ? region as PointRegion : null, question.trim(), "");
      },
      steps: async (_ctx, botId) => steps.list(typeof botId === "string" ? botId : undefined),
      async saveSteps(ctx, botId, name, list, request) {
        if (!settings.savedSteps) throw new Error("Saving steps is off in Settings.");
        return steps.save(botOf(ctx, botId).id, name, list, request);
      },
      renameSteps: async (_ctx, id, name) => steps.rename(id, name),
      removeSteps: async (_ctx, id) => steps.remove(id),
      async replaySteps(ctx, botId, id) {
        const bot = botOf(ctx, botId);
        const routine = await steps.find(bot.id, id);
        try { return await replay(ctx, bot, routine, AbortSignal.timeout(10 * 60_000)); }
        catch (error) {
          // A step that no longer fits hands the task to the bot, with what happened.
          if (settings.enabled && /^Step \d+/.test((error as Error).message)) {
            await ctx.send({ kind: "bot", id: bot.id }, `Run my saved steps "${routine.name}" for me. Repeating them without you stopped: ${(error as Error).message} Look at the screen and finish the task.`);
            return `${(error as Error).message} ${bot.name} is finishing it.`;
          }
          throw error;
        }
      },
      async startRecording() {
        if (!pointer) throw new Error("Computer use is still starting.");
        if (!settings.enabled) throw new Error("Turn on computer use in Settings first.");
        await screenAllowed();
        pointer.startRecording();
        if (!pointer.isRecording) throw new Error("Open a bot in exp-code, then record.");
      },
      stopRecording: async (_ctx, request) => { await pointer?.stopRecording(typeof request === "string" ? request.slice(0, 4000) : undefined); },
      recording: async () => pointer?.isRecording === true,
      async recordings(ctx, conversationId) {
        const folder = join(ctx.dataDir, "recordings", conversationOf(ctx, conversationId).replace(/[^A-Za-z0-9-]/g, ""));
        const names = await readdir(folder).catch(() => [] as string[]);
        return names.filter((name) => name.endsWith(".webm")).sort().reverse().map((name) => ({ name, path: join(folder, name) }));
      },
      async openRecording(ctx, conversationId, name) {
        if (typeof name !== "string" || !/^recording-[a-z0-9]+\.webm$/.test(name)) throw new Error("No such recording.");
        await need().platform.openPath(join(ctx.dataDir, "recordings", conversationOf(ctx, conversationId).replace(/[^A-Za-z0-9-]/g, ""), name));
      },
      focus: async (_ctx, chat) => { focusedChat = chat && typeof chat === "object" ? chat as CrewChat : null; },
      helper: async () => helperState(),
      activity: async () => control.recentActivity(),
      clearActivity: async () => { control.clearActivity(); },
    },
  });
}

let pointAction: (() => void) | null = null;
let pointListener: (() => void) | null = null;
function setPointAtSomething(action: (() => void) | null): void {
  const changed = (pointAction === null) !== (action === null);
  pointAction = action;
  if (changed) pointListener?.();
}
/** The app menu's "Point at something", while the native helper's pointing is on; null otherwise. */
export function pointAtSomething(): (() => void) | null { return pointAction; }
/** Called when "Point at something" appears or goes (the app menu is built again). */
export function onPointAtSomethingChanged(listener: () => void): void { pointListener = listener; }

export const computer = createComputerFeature();
