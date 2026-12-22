import type { CrewChat, SkillDraft } from "../../shared.js";
import { closeControlHost, controlAccess, createControlKey, refusePaused, revokeControlKey, setBotCrewControl, setChatPaused, startControlHost, type ControlAccess } from "../crew/control-host.js";
import type { ControlTokenView } from "../crew/pairing.js";
import type { ExportTarget, ImportPlan } from "../crew/share-build.js";
import { ShareService, type BotPreset, type ControlInfo, type ExportSummary, type ImportCandidate, type ImportSource, type InstallOutcome, type TemplateCard } from "../crew/share-service.js";
import { ExportCards, type ExportCardView } from "../crew/share-cards.js";
import { defineCrewFeature, type CrewFeatureContext } from "./types.js";

export type { ControlAccess, ControlTokenView };
export type { BotPreset, ControlInfo, ExportCardView, ExportSummary, ExportTarget, ImportCandidate, ImportPlan, ImportSource, InstallOutcome, TemplateCard };

/** What the renderer's sharing screens call (`crewFeature<ShareApi>("share")`). */
export interface ShareApi {
  summary(target: ExportTarget): Promise<ExportSummary>;
  /** The Crew file's text, for the export dialog's preview. */
  preview(target: ExportTarget): Promise<string>;
  saveFile(target: ExportTarget): Promise<{ path: string; removedSecrets: number } | null>;
  saveTemplate(target: ExportTarget): Promise<TemplateCard>;
  templates(): Promise<TemplateCard[]>;
  removeTemplate(id: string): Promise<void>;
  open(source: ImportSource): Promise<ImportCandidate[]>;
  review(token: string): Promise<ImportPlan>;
  install(token: string, options: { enableSkills: boolean }): Promise<InstallOutcome>;
  pendingSkills(botId: string): Promise<SkillDraft[]>;
  enableSkills(botId: string, names: string[] | null): Promise<number>;
  discardSkills(botId: string, names: string[] | null): Promise<void>;
  exportConversation(chat: CrewChat): Promise<{ path: string } | null>;
  /** GP-43: the same transcript as Markdown text, for Copy. */
  conversationMarkdown(chat: CrewChat): Promise<string>;
  control(): Promise<ControlInfo>;
  presets(): Promise<BotPreset[]>;
  applyPreset(botId: string, presetId: string): Promise<number>;
  /** The card of an export a bot made in chat (`crew_share`), and its actions. */
  card(token: string): Promise<ExportCardView>;
  cardSaveFile(token: string): Promise<ExportCardView>;
  cardSaveTemplate(token: string): Promise<ExportCardView>;
  cardUpdate(token: string): Promise<ExportCardView>;
  cardRemove(token: string): Promise<ExportCardView>;
  /** Publishes to the user's own repository through their GitHub connector; `target` makes a new card. */
  publish(token: string | ExportTarget, request: PublishRequestInput): Promise<ExportCardView>;
  openUpload(request: PublishRequestInput): Promise<void>;
  openPublished(token: string, which: "file" | "pull"): Promise<void>;
  /** Settings, Sharing: the control socket's keys, bots allowed to drive Crew, and what is paused. */
  access(): Promise<ControlAccess>;
  /** A key for a script or MCP client, returned once. */
  createKey(name: string, scope: "read" | "control", days: number): Promise<{ token: string; key: ControlTokenView }>;
  revokeKey(id: string): Promise<void>;
  setBotControl(botId: string, allowed: boolean): Promise<void>;
  setPaused(chat: CrewChat, paused: boolean): Promise<void>;
}

/** The publish form's fields (checked in main). */
export interface PublishRequestInput { repo: string; base: string; path: string; pullRequest: boolean }

const targetOf = (value: unknown): ExportTarget => {
  const target = value as ExportTarget;
  if (target?.kind === "bot" || target?.kind === "channel") {
    if (typeof target.id !== "string") throw new Error("Choose a bot or a channel to export.");
    return { kind: target.kind, id: target.id };
  }
  if (target?.kind !== "team") throw new Error("Choose what to export.");
  const ids = (list: unknown) => Array.isArray(list) && list.every((id) => typeof id === "string") ? list as string[] : undefined;
  return { kind: "team", ...(typeof target.name === "string" ? { name: target.name } : {}),
    ...(ids(target.botIds) ? { botIds: ids(target.botIds)! } : {}), ...(ids(target.channelIds) ? { channelIds: ids(target.channelIds)! } : {}) };
};

/** One service and control socket per app; tests make their own contexts. */
const services = new WeakMap<CrewFeatureContext, ShareService>();
const serviceFor = (ctx: CrewFeatureContext) => {
  let service = services.get(ctx);
  if (!service) services.set(ctx, service = new ShareService(ctx));
  return service;
};
const cards = new WeakMap<CrewFeatureContext, ExportCards>();
const cardsFor = (ctx: CrewFeatureContext) => {
  let found = cards.get(ctx);
  if (!found) cards.set(ctx, found = new ExportCards(ctx, serviceFor(ctx)));
  return found;
};
/** The first line of the crew_share tool's export result: the card the transcript draws. */
export const CARD_MARKER = "crew-share-card ";
/** Closes the control socket; the app calls it on quit. */
export async function closeShareControl(): Promise<void> {
  await closeControlHost();
}

/**
 * Sharing, templates and the control plane: export and import Crew files, the template gallery,
 * imported skills that wait to be turned on, conversation export, and the local socket the
 * `exp-code crew` CLI and its MCP server use.
 */
export const share = defineCrewFeature<ShareApi>({
  id: "share",
  title: "Sharing",
  handlers: {
    summary: (ctx, target) => serviceFor(ctx).summary(targetOf(target)),
    preview: async (ctx, target) => (await serviceFor(ctx).build(targetOf(target))).markdown,
    saveFile: (ctx, target) => serviceFor(ctx).saveFile(targetOf(target)),
    saveTemplate: (ctx, target) => serviceFor(ctx).saveTemplate(targetOf(target)),
    templates: (ctx) => serviceFor(ctx).templates(),
    removeTemplate: (ctx, id) => serviceFor(ctx).removeTemplate(id),
    open: (ctx, source) => serviceFor(ctx).open(source as ImportSource),
    review: (ctx, token) => serviceFor(ctx).review(token),
    install: (ctx, token, options) => serviceFor(ctx).install(token, (options ?? {}) as { enableSkills?: unknown }),
    pendingSkills: (ctx, botId) => serviceFor(ctx).pendingSkills(botId),
    enableSkills: (ctx, botId, names) => serviceFor(ctx).enableSkills(botId, names),
    discardSkills: (ctx, botId, names) => serviceFor(ctx).discardSkills(botId, names),
    exportConversation: (ctx, chat) => serviceFor(ctx).saveTranscript(chat as CrewChat),
    conversationMarkdown: async (ctx, chat) => (await serviceFor(ctx).transcript(chat as CrewChat)).markdown,
    control: async (ctx) => serviceFor(ctx).control(),
    presets: (ctx) => serviceFor(ctx).presets(),
    applyPreset: (ctx, botId, presetId) => serviceFor(ctx).applyPreset(botId, presetId),
    card: (ctx, token) => cardsFor(ctx).view(token),
    cardSaveFile: (ctx, token) => cardsFor(ctx).saveFile(token),
    cardSaveTemplate: (ctx, token) => cardsFor(ctx).saveTemplate(token),
    cardUpdate: (ctx, token) => cardsFor(ctx).update(token),
    cardRemove: (ctx, token) => cardsFor(ctx).remove(token),
    publish: async (ctx, token, request) => cardsFor(ctx).publish(typeof token === "string" ? token : (await cardsFor(ctx).create(targetOf(token))).token, request),
    openUpload: (ctx, request) => cardsFor(ctx).openUpload(request),
    openPublished: (ctx, token, which) => cardsFor(ctx).openPublished(token, which),
    access: async (ctx) => controlAccess(ctx),
    createKey: (_ctx, name, scope, days) => createControlKey(name, scope, days),
    revokeKey: (_ctx, id) => revokeControlKey(id),
    setBotControl: (ctx, botId, allowed) => setBotCrewControl(ctx, botId, allowed),
    setPaused: (ctx, chat, paused) => setChatPaused(ctx, chat, paused),
  },
  // A paused bot or channel starts no run, whoever sends (the window, a trigger or a script).
  instructions: (plan) => refusePaused(plan),
  tools: (plan, ctx) => [{
    name: "crew_share",
    description: "Share Crew bots as a Crew file (Markdown with YAML frontmatter). action=export returns the file's text for yourself (what=me), "
      + "this channel (what=channel) or the whole team (what=team); credentials are removed. action=import opens the user's review of a Crew file "
      + "at a public GitHub link the user gave in their message; nothing is added until they confirm.",
    parameters: { type: "object", properties: {
      action: { type: "string", enum: ["export", "import"] },
      what: { type: "string", enum: ["me", "channel", "team"], description: "For export." },
      link: { type: "string", description: "For import: the GitHub link from the user's message." },
    }, required: ["action"], additionalProperties: false },
    readOnly: true,
    approval: "never",
    run: async (args, { signal }) => {
      const service = serviceFor(ctx);
      if (args.action === "export") {
        const what = args.what ?? "me";
        const target: ExportTarget = what === "team" ? { kind: "team" } : what === "channel"
          ? plan.channel ? { kind: "channel", id: plan.channel.id } : (() => { throw new Error("This conversation is not a channel; export what=me or what=team."); })()
          : { kind: "bot", id: plan.speaker.id };
        const card = await cardsFor(ctx).create(target);
        const { markdown, fileName, removedSecrets } = await service.exportText(target);
        // The first line names the card the user sees; the rest is for the model.
        return `${CARD_MARKER}${JSON.stringify({ token: card.token })}\nShowed the user a card for ${card.name} with Save, Save as template and Publish. Suggested file name: ${fileName}`
          + `${removedSecrets ? `\n${removedSecrets} credential${removedSecrets === 1 ? " was" : "s were"} removed.` : ""}\n\n${markdown}`;
      }
      if (args.action === "import") {
        const link = typeof args.link === "string" ? args.link.trim() : "";
        // Only a link the user wrote can be imported, so a web page cannot plant a team.
        if (!link || !plan.prompt.includes(link)) throw new Error("Import only a link the user wrote in their message. Ask them for it.");
        const candidates = await service.open({ type: "github", url: link }, signal);
        ctx.emit("review", { token: candidates[0]!.token });
        return `Opened the review of "${candidates[0]!.name}" for the user. It is added only when they confirm${candidates.length > 1 ? ` (the link had ${candidates.length} Crew files; the first is shown)` : ""}.`;
      }
      throw new Error("Use action export or import.");
    },
  }],
  async onReady(ctx) {
    const service = serviceFor(ctx);
    await startControlHost(ctx, {
      exportFile: (target) => service.exportText(target),
      applyFile: (markdown, options) => service.applyText(markdown, options),
      transcript: (chat) => service.transcript(chat),
    });
    service.controlRunning = true;
  },
  async onRemoved(kind, record, ctx) {
    if (kind === "bot") await serviceFor(ctx).forgetBot(record.id);
  },
});
