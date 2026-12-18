import { createHash } from "node:crypto";
import { join } from "node:path";
import type { CrewBot } from "../../shared.js";
import type { ComputerApi, ComputerExtension, ComputerOverview, ComputerSettings, PointRegion } from "../crew/computer/api.js";
import { ComputerControl, type ActivityEntry } from "../crew/computer/control.js";
import { FrameStore, isFrameId } from "../crew/computer/frames.js";
import type { ComputerPlatform } from "../crew/computer/platform.js";
import { LocalSandboxes } from "../crew/computer/sandbox.js";
import { COMPUTER_PLACES, displaysOf, type ComputerPlace } from "../crew/computer/types.js";
import { computerTools, frameViewer } from "../crew/computer-tools.js";
import { sandboxDesktopDriver } from "./sandbox-desktop.js";
import { defineCrewFeature, type CrewFeature, type CrewFeatureContext } from "./types.js";

/** The global stop switch: aborts every bot's computer use, from any app. */
export const STOP_SHORTCUT = "CommandOrControl+Shift+Escape";
const PREVIEW_WIDTH = 960;
const DEFAULT_SETTINGS: ComputerSettings = { enabled: false, keepAwake: true };

export const displayOf = (bot: CrewBot | undefined): string | undefined => (bot?.extensions.computer as ComputerExtension | undefined)?.display;
export const placeOf = (bot: CrewBot | undefined): ComputerPlace => {
  const place = (bot?.extensions.computer as ComputerExtension | undefined)?.place;
  return place && COMPUTER_PLACES.includes(place) ? place : "off";
};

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
  const sandboxes = options.sandboxes ?? new LocalSandboxes();
  // Each private desktop is its own screen: its own lease, never the Mac's.
  const desktopControls = new Map<string, ComputerControl>();
  const desktopControl = (botId: string) => desktopControls.get(botId) ?? desktopControls.set(botId, new ComputerControl()).get(botId)!;
  const control = new ComputerControl((state) => {
    platform?.keepAwake(settings.keepAwake && (state.busy !== null || state.waiting.length > 0));
    context?.emit("control", state);
  }, (entries: ActivityEntry[]) => {
    if (saveActivity) clearTimeout(saveActivity);
    saveActivity = setTimeout(() => { void context?.writeJson("activity.json", entries).catch(() => {}); }, 500);
  });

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
    return { settings, permissions: await os.driver.permissions(), control: control.state(), shortcut: { accelerator: STOP_SHORTCUT, registered: shortcutRegistered }, driver: os.driver.kind, displays };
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
      settings = { ...DEFAULT_SETTINGS, ...await ctx.readJson<Partial<ComputerSettings>>("settings.json", {}) };
      control.restoreActivity(await ctx.readJson<ActivityEntry[]>("activity.json", []));
      platform = await (options.platform ?? (async () => (await import("../crew/computer/electron-platform.js")).electronPlatform(process.env)))();
      applyShortcut();
    },
    instructions(plan, ctx) {
      const place = placeOf(plan.speaker);
      if (place === "mac" && settings.enabled) return MAC_INSTRUCTIONS;
      if (place === "sandbox") return sandboxInstructions(sandboxFolder(ctx, plan.speaker.id));
      return undefined;
    },
    // Take control pauses a bot that may use this Mac entirely: its shell, files and connectors wait too.
    // Its computer tools handle the hold themselves (they must look again after it).
    holdTools(plan) {
      if (placeOf(plan.speaker) !== "mac") return undefined;
      return async (tool, signal) => {
        if (tool.startsWith("computer_") || tool === "request_hand_off") return;
        await control.untilHandedBack(signal);
      };
    },
    tools(plan, ctx) {
      if (!platform || !frames) return [];
      const place = placeOf(plan.speaker);
      const store = frames;
      const deps = {
        driver: () => need().platform.driver, control, frames: store, sandboxes,
        sandboxFolder: (botId: string) => sandboxFolder(ctx, botId),
        displayFor: (botId: string) => displayOf(ctx.roster().bots.find((entry) => entry.id === botId)),
        framed: (record: Parameters<typeof ctx.emit>[1]) => ctx.emit("frame", record),
        ...(options.settleMs !== undefined ? { settleMs: options.settleMs } : {}),
        desktop: { driver: () => (options.desktopDriver ?? sandboxDesktopDriver)(plan.speaker.id), control: desktopControl(plan.speaker.id) },
      };
      const tools = [];
      if (place === "mac" && settings.enabled) tools.push(...computerTools(plan, deps, "mac"));
      if (place === "sandbox") tools.push(...computerTools(plan, deps, "sandbox"));
      if (settings.enabled) tools.push(frameViewer(plan, store));
      return tools;
    },
    async onConversationDeleted(conversationId) { await frames?.remove(conversationId); },
    handlers: {
      overview: () => overview(),
      async setSettings(ctx, change) {
        if (!change || typeof change !== "object") throw new Error("Invalid settings.");
        const next = { ...settings };
        for (const key of ["enabled", "keepAwake"] as const) {
          const value = (change as Record<string, unknown>)[key];
          if (value === undefined) continue;
          if (typeof value !== "boolean") throw new Error("Invalid settings.");
          next[key] = value;
        }
        await ctx.writeJson("settings.json", next);
        settings = next;
        if (!settings.enabled) await stopAll();
        applyShortcut();
        ctx.emit("settings", settings);
        return overview();
      },
      async requestAccess(_ctx, kind) {
        if (kind !== "screen" && kind !== "accessibility") throw new Error("Unknown permission.");
        await need().platform.driver.requestAccess(kind);
        return overview();
      },
      relaunch: async () => { need().platform.relaunch(); },
      async setPlace(ctx, botId, place) {
        const bot = botOf(ctx, botId);
        if (typeof place !== "string" || !COMPUTER_PLACES.includes(place as ComputerPlace)) throw new Error("Choose where the bot works.");
        const display = displayOf(bot);
        await ctx.setExtension({ kind: "bot", id: bot.id }, place === "off" ? undefined : { place: place as ComputerPlace, ...(display ? { display } : {}) } satisfies ComputerExtension);
      },
      async setDisplay(ctx, botId, displayId) {
        const bot = botOf(ctx, botId);
        if (displayId !== null && (typeof displayId !== "string" || !displaysOf(need().platform.driver).some((entry) => entry.id === displayId))) throw new Error("That display is not connected.");
        const place = placeOf(bot);
        await ctx.setExtension({ kind: "bot", id: bot.id }, { place, ...(displayId ? { display: displayId } : {}) } satisfies ComputerExtension);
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
      completeHandOff: async (_ctx, id) => { if (typeof id === "string") control.completeHandOff(id); },
      declineHandOff: async (_ctx, id) => { if (typeof id === "string") control.declineHandOff(id); },
      async pointCapture(ctx, conversationId, displayId) {
        const conversation = conversationOf(ctx, conversationId);
        await screenAllowed();
        const { platform: os, frames: store } = need();
        const frame = await os.driver.capture(1280, "jpeg", AbortSignal.timeout(10_000), typeof displayId === "string" ? displayId : undefined);
        const { record } = await store.add(conversation, null, frame, "The part of the screen you pointed at");
        return { ...record, dataUrl: await store.dataUrl(record) };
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
        const area = region && typeof region === "object" ? region as PointRegion : null;
        const valid = area && [area.x, area.y, area.width, area.height].every((value) => typeof value === "number" && Number.isFinite(value) && value >= 0);
        const spot = valid && area.width < 4 && area.height < 4;
        const where = !valid ? "the whole screen" : spot ? `the spot at ${Math.round(area.x)},${Math.round(area.y)}` : `the area from ${Math.round(area.x)},${Math.round(area.y)} to ${Math.round(area.x + area.width)},${Math.round(area.y + area.height)}`;
        // An area goes to the bot as its own picture too, cut from the capture.
        let part = "";
        if (valid && !spot) {
          const rect = { x: Math.min(area.x, frame.width - 1), y: Math.min(area.y, frame.height - 1), width: Math.min(area.width, frame.width - area.x), height: Math.min(area.height, frame.height - area.y) };
          const cropped = await need().platform.crop({ data: await store.read(frame), mimeType: frame.mimeType, width: frame.width, height: frame.height, ...(frame.display ? { display: frame.display } : {}) }, rect);
          const { record: piece } = await store.add(record.conversationId, null, cropped, "The area you pointed at");
          ctx.emit("frame", piece);
          part = ` Picture ${piece.id} is that area alone.`;
        }
        await ctx.send({ kind: target.kind as "bot" | "channel", id: record.id }, `${question.trim()}\n\n(I pointed at ${where} of picture ${frame.id}, ${frame.width}×${frame.height} pixels.${part} See them with computer_view_frame.)`);
      },
      activity: async () => control.recentActivity(),
      clearActivity: async () => { control.clearActivity(); },
    },
  });
}

export const computer = createComputerFeature();
