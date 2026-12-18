import type { CrewChat, SkillDraft } from "../../shared.js";
import { controlApi } from "../crew/control-api.js";
import { CrewControlServer } from "../crew/control.js";
import { RunWatcher } from "../crew/runs.js";
import type { ExportTarget, ImportPlan } from "../crew/share-build.js";
import { ShareService, type ControlInfo, type ExportSummary, type ImportCandidate, type ImportSource, type InstallOutcome, type TemplateCard } from "../crew/share-service.js";
import { readGitHubCrewFiles } from "../crew/share-sources.js";
import { defineCrewFeature, type CrewFeatureContext } from "./types.js";

export type { ControlInfo, ExportSummary, ExportTarget, ImportCandidate, ImportPlan, ImportSource, InstallOutcome, TemplateCard };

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
  control(): Promise<ControlInfo>;
}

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
let control: CrewControlServer | null = null;

/** Closes the control socket; the app calls it on quit. */
export async function closeShareControl(): Promise<void> {
  await control?.close();
  control = null;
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
    control: async (ctx) => serviceFor(ctx).control(),
  },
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
        const { markdown, fileName, removedSecrets } = await service.exportText(target);
        return `Suggested file name: ${fileName}${removedSecrets ? `\n${removedSecrets} credential${removedSecrets === 1 ? " was" : "s were"} removed.` : ""}\n\n${markdown}`;
      }
      if (args.action === "import") {
        const link = typeof args.link === "string" ? args.link.trim() : "";
        // Only a link the user wrote can be imported, so a web page cannot plant a team.
        if (!link || !plan.prompt.includes(link)) throw new Error("Import only a link the user wrote in their message. Ask them for it.");
        const found = await readGitHubCrewFiles(link, fetch, signal);
        const candidates = await service.open({ type: "text", text: found[0]!.text, label: found[0]!.label });
        ctx.emit("review", { token: candidates[0]!.token });
        return `Opened the review of "${candidates[0]!.name}" for the user. It is added only when they confirm${found.length > 1 ? ` (the link had ${found.length} Crew files; the first is shown)` : ""}.`;
      }
      throw new Error("Use action export or import.");
    },
  }],
  async onReady(ctx) {
    const service = serviceFor(ctx);
    const runs = new RunWatcher(ctx.app);
    await control?.close();
    control = new CrewControlServer(ctx.dataDir, ctx.app.version, controlApi({
      ctx, runs,
      exportFile: (target) => service.exportText(target),
      applyFile: (markdown, options) => service.applyText(markdown, options),
      transcript: (chat) => service.transcript(chat),
    }));
    await control.start();
    service.controlRunning = true;
  },
  async onRemoved(kind, record, ctx) {
    if (kind === "bot") await serviceFor(ctx).forgetBot(record.id);
  },
});
