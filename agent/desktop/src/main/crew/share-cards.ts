import { randomUUID } from "node:crypto";
import { rm, writeFile } from "node:fs/promises";
import { directoryConnector } from "../../connector-directory.js";
import { crewAgentName } from "../../shared.js";

const builtinNames: Record<string, string> = { github: "GitHub", slack: "Slack" };
/** A connector id as people know it. */
const connectorName = (id: string) => builtinNames[id] ?? directoryConnector(id)?.name ?? id;
import type { CrewFeatureContext } from "../crew-features/types.js";
import type { ExportTarget } from "./share-build.js";
import { checkedPublish, publishToGitHub, uploadPageUrl, type PublishRequest, type PublishResult } from "./share-github.js";
import type { ShareService } from "./share-service.js";

/**
 * Crew files a bot exported in chat (the `crew_share` tool), kept so their card in the transcript
 * can save, update, delete and publish them later. Only the target is kept: the file is rebuilt
 * from the roster on each action, so it never goes stale and never stores a second copy.
 */
export interface ExportCard {
  token: string;
  target: ExportTarget;
  kind: "bot" | "channel" | "team";
  name: string;
  fileName: string;
  createdAt: number;
  /** Where it went: a saved file, a template, a GitHub file and pull request. */
  savedPath?: string;
  templateId?: string;
  published?: PublishResult & { repo: string };
}
/** What a card shows: its record plus the file's current contents. */
export interface ExportCardView extends ExportCard {
  status: "draft" | "saved" | "published";
  removedSecrets: number;
  bots: { name: string; role: string; personality: string; skills: string[]; connectors: string[] }[];
  channels: { name: string; lead: string; members: string[] }[];
}

const CARDS_FILE = "export-cards.json";
const MAX_CARDS = 100;

export class ExportCards {
  constructor(private readonly ctx: CrewFeatureContext, private readonly service: ShareService) {}

  private async all(): Promise<ExportCard[]> {
    const list = await this.ctx.readJson<ExportCard[]>(CARDS_FILE, []);
    return Array.isArray(list) ? list : [];
  }
  private async save(card: ExportCard): Promise<ExportCard> {
    const others = (await this.all()).filter((entry) => entry.token !== card.token);
    await this.ctx.writeJson(CARDS_FILE, [card, ...others].slice(0, MAX_CARDS));
    this.ctx.emit("card-changed", { token: card.token });
    return card;
  }
  private async card(token: unknown): Promise<ExportCard> {
    const card = typeof token === "string" ? (await this.all()).find((entry) => entry.token === token) : undefined;
    if (!card) throw new Error("This export is no longer available. Ask the bot to export again.");
    return card;
  }

  /** Records a new export and returns its card. */
  async create(target: ExportTarget): Promise<ExportCardView> {
    const { file } = await this.service.build(target);
    const card: ExportCard = { token: randomUUID(), target, kind: file.kind, name: file.name, fileName: `${crewAgentName({ name: file.name })}.crew.md`, createdAt: Date.now() };
    await this.save(card);
    return this.view(card.token);
  }

  async view(token: unknown): Promise<ExportCardView> {
    const card = await this.card(token);
    const { file, removed } = await this.service.build(card.target);
    return {
      ...card, removedSecrets: removed, status: card.published ? "published" : card.savedPath || card.templateId ? "saved" : "draft",
      bots: file.bots.map((bot) => ({ name: bot.name, role: bot.role, personality: bot.personality, skills: bot.skills.map((skill) => skill.name), connectors: bot.connectors.map(connectorName) })),
      channels: file.channels.map(({ name, lead, members }) => ({ name, lead, members })),
    };
  }

  async saveFile(token: unknown): Promise<ExportCardView> {
    const card = await this.card(token);
    const { markdown } = await this.service.build(card.target);
    const path = await this.ctx.app.dialogs.save({ title: `Save ${card.name}`, defaultName: card.fileName, filters: [{ name: "Crew file", extensions: ["md"] }] });
    if (path) { await writeFile(path, markdown, { mode: 0o644 }); await this.save({ ...card, savedPath: path }); }
    return this.view(card.token);
  }

  async saveTemplate(token: unknown): Promise<ExportCardView> {
    const card = await this.card(token);
    if (card.templateId) await this.service.removeTemplate(card.templateId).catch(() => {});
    const template = await this.service.saveTemplate(card.target);
    await this.save({ ...card, templateId: template.id });
    return this.view(card.token);
  }

  /** Writes the current roster again wherever the file went: the saved file and the template. */
  async update(token: unknown): Promise<ExportCardView> {
    const card = await this.card(token);
    if (!card.savedPath && !card.templateId) throw new Error("Save the file or keep it as a template first.");
    if (card.savedPath) await writeFile(card.savedPath, (await this.service.build(card.target)).markdown, { mode: 0o644 });
    if (card.templateId) return this.saveTemplate(token);
    return this.view(token);
  }

  /** Deletes the saved file and the template this card made. A published file stays on GitHub. */
  async remove(token: unknown): Promise<ExportCardView> {
    const card = await this.card(token);
    if (card.savedPath) await rm(card.savedPath, { force: true });
    if (card.templateId) await this.service.removeTemplate(card.templateId).catch(() => {});
    const { savedPath: _path, templateId: _template, ...rest } = card;
    await this.save(rest);
    return this.view(token);
  }

  /**
   * Publishes to the user's own GitHub repository through their GitHub connector. A file that had
   * credentials in it is refused even though the export removed them, so the source is fixed first.
   */
  async publish(token: unknown, value: unknown): Promise<ExportCardView> {
    const card = await this.card(token);
    const request: PublishRequest = checkedPublish(value);
    const { markdown, removed } = await this.service.build(card.target);
    if (removed) throw new Error(`${card.name} has ${removed} credential-like value${removed === 1 ? "" : "s"} in its personality, instructions or skills. Remove ${removed === 1 ? "it" : "them"} before publishing.`);
    const github = (await this.ctx.app.connectors()).find((entry) => entry.id === "github" && entry.connectionId);
    if (!github) throw new Error("Connect GitHub in Settings, Connectors to publish.");
    const result = await publishToGitHub(markdown, request, crewAgentName({ name: card.name }), (tool, args) => this.ctx.app.callConnectorTool("github", tool, args));
    await this.save({ ...card, published: { ...result, repo: request.repo } });
    return this.view(token);
  }

  /** Opens GitHub's upload page for the repository, for people who prefer to upload by hand. */
  async openUpload(value: unknown): Promise<void> {
    await this.ctx.app.openGitHub(uploadPageUrl(checkedPublish(value)));
  }

  /** Opens a published file or pull request. */
  async openPublished(token: unknown, which: unknown): Promise<void> {
    const card = await this.card(token);
    const url = which === "pull" ? card.published?.pullRequestUrl : card.published?.fileUrl;
    if (!url) throw new Error("This export was not published.");
    await this.ctx.app.openGitHub(url);
  }
}
