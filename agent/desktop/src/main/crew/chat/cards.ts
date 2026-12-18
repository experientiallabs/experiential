import { randomUUID } from "node:crypto";
import { chmod, copyFile, lstat, mkdir, realpath, rename, rm, writeFile } from "node:fs/promises";
import { basename, join } from "node:path";
import { CARD_RESULTS, CARD_WAIT_MS, SECRETS_FOLDER, type PendingCard, type WaitingCardTool } from "../../../crew-chat-cards-types.js";
import { connectorDirectory } from "../../../connector-directory.js";
import type { CrewFeatureContext, CrewTool } from "../../crew-features/types.js";
import { checkedId, checkedText, workspaceFile } from "../../storage.js";
import type { ChatPart } from "./parts.js";

/** What the cards part needs from the app. */
export interface CardDeps {
  openSettings(section?: string): void;
  /** Opens an https link in the browser; refuses anything else. */
  openExternal(url: string): Promise<void>;
  /** The conversation's working folder. */
  workingDirectory(conversationId: string): Promise<string>;
  /** Asks where to save a copy of a file; null when the user cancels. */
  saveCopyPath(defaultName: string): Promise<string | null>;
}

type Answer = { kind: "secret" } | { kind: "done"; note?: string } | { kind: "declined" } | { kind: "expired" };
interface Waiting { card: PendingCard; finish(answer: Answer): void }

const SECRET_NAME = /^[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}$/;
const DISMISSED_FILE = "dismissed.json";
const DISMISSED_LIMIT = 200;

const text = (args: Record<string, unknown>, key: string, limit: number, label: string) => checkedText(args[key], limit, label).trim();
const optional = (args: Record<string, unknown>, key: string, limit: number, label: string) =>
  args[key] === undefined || args[key] === null || args[key] === "" ? undefined : text(args, key, limit, label);
function httpsUrl(value: string | undefined): string | undefined {
  if (value === undefined) return undefined;
  let url: URL;
  try { url = new URL(value); } catch { throw new Error("The link must be a full https address."); }
  if (url.protocol !== "https:") throw new Error("The link must be a full https address.");
  return url.href;
}
/** The connector's display name, from the directory or the built-in ones. */
export function connectorName(id: string): string | null {
  if (id === "github") return "GitHub";
  if (id === "slack") return "Slack";
  return connectorDirectory.find((entry) => entry.id === id || entry.name.toLowerCase() === id.toLowerCase())?.name ?? null;
}

/** Writes `value` to `<folder>/.secrets/<name>`, readable only by the user. Refuses a linked secrets folder or file. */
export async function writeSecret(folder: string, name: string, value: string): Promise<string> {
  if (!SECRET_NAME.test(name)) throw new Error("Choose a secret name of letters, digits, dots, dashes and underscores.");
  const root = await realpath(folder);
  const directory = join(root, SECRETS_FOLDER);
  await mkdir(directory, { recursive: true, mode: 0o700 });
  if ((await lstat(directory)).isSymbolicLink()) throw new Error("The secrets folder is a link. Remove it and try again.");
  await chmod(directory, 0o700);
  const target = join(directory, name);
  const existing = await lstat(target).catch(() => null);
  if (existing && !existing.isFile()) throw new Error("Something other than a file already has this secret's name.");
  const temporary = join(directory, `.${name}.${randomUUID()}.tmp`);
  try {
    await writeFile(temporary, value, { mode: 0o600, flag: "wx" });
    await rename(temporary, target);
  } catch (error) { await rm(temporary, { force: true }); throw error; }
  await chmod(target, 0o600);
  return `${SECRETS_FOLDER}/${name}`;
}

/** Cards bots raise in the transcript and their tools (`CardsApi` in crew-chat-cards-types.ts). */
export function cardsPart(deps: CardDeps): ChatPart {
  const waiting = new Map<string, Waiting>();
  let context: CrewFeatureContext | null = null;
  const listFor = (conversationId: string) => [...waiting.values()].map((entry) => entry.card).filter((card) => card.conversationId === conversationId);
  const changed = (conversationId: string) => context?.emit("cards-pending", { conversationId, cards: listFor(conversationId) });
  const take = (value: unknown, tool?: WaitingCardTool): Waiting => {
    const entry = typeof value === "string" ? waiting.get(value) : undefined;
    if (!entry || (tool && entry.card.tool !== tool)) throw new Error("This request is no longer waiting.");
    return entry;
  };

  /** Shows a waiting card until the user answers, the run stops, or the wait runs out. */
  function wait(conversationId: string, tool: WaitingCardTool, args: Record<string, unknown>, signal: AbortSignal): Promise<Answer> {
    signal.throwIfAborted();
    const now = Date.now();
    const card: PendingCard = { id: randomUUID(), conversationId, tool, args, createdAt: now, expiresAt: now + CARD_WAIT_MS };
    return new Promise<Answer>((resolve, reject) => {
      const done = () => { clearTimeout(timer); signal.removeEventListener("abort", aborted); waiting.delete(card.id); changed(conversationId); };
      const aborted = () => { done(); reject(new Error(`${CARD_RESULTS.stopped} The request was cancelled.`)); };
      const timer = setTimeout(() => { done(); resolve({ kind: "expired" }); }, CARD_WAIT_MS);
      signal.addEventListener("abort", aborted, { once: true });
      waiting.set(card.id, { card, finish: (answer) => { done(); resolve(answer); } });
      changed(conversationId);
    });
  }

  const tools: CrewTool[] = [
    {
      name: "request_secret",
      description: "Ask the user for an API key, token or password. The user pastes it into a private card; it is saved to a file only they can read, and you get the file's path, never the value. Call it only when a task truly needs a credential you do not have.",
      parameters: { type: "object", additionalProperties: false, required: ["name", "label", "why"], properties: {
        name: { type: "string", description: "File name for the secret, such as OPENAI_API_KEY. Letters, digits, dots, dashes and underscores." },
        label: { type: "string", description: "What it is, as the user knows it, such as \"Stripe secret key\"." },
        why: { type: "string", description: "One sentence on what you will use it for." },
        where_to_get: { type: "string", description: "An https page where the user can create or find it." },
      } },
      approval: "never",
      run: async (args, { plan, signal }) => {
        const name = text(args, "name", 64, "Secret name");
        if (!SECRET_NAME.test(name)) throw new Error("Choose a secret name of letters, digits, dots, dashes and underscores.");
        const label = text(args, "label", 200, "Label");
        text(args, "why", 1000, "Reason");
        httpsUrl(optional(args, "where_to_get", 2000, "Link"));
        const answer = await wait(plan.conversationId, "request_secret", args, signal);
        switch (answer.kind) {
          case "secret": return `${CARD_RESULTS.saved} The user saved ${label} to ${SECRETS_FOLDER}/${name} in the working folder, readable only by them. Read it from that file when a command needs it. Never print it, repeat it in a reply, or copy it into another file or log.`;
          case "declined": return `${CARD_RESULTS.declined} They chose not to share ${label} now. Continue without it or ask what they would like to do.`;
          case "expired": return `${CARD_RESULTS.expired} The user did not answer the request for ${label} within 15 minutes.`;
          default: return `${CARD_RESULTS.declined}`;
        }
      },
    },
    {
      name: "request_sign_in",
      description: "Ask the user to sign in to a website or app themselves (you never see the password), then wait until they press Done. Use it when a page or tool needs the user's login before you can continue.",
      parameters: { type: "object", additionalProperties: false, required: ["site", "why"], properties: {
        site: { type: "string", description: "The site or app, such as \"Google Ads\"." },
        url: { type: "string", description: "The https sign-in page to open." },
        why: { type: "string", description: "One sentence on what you need the sign-in for." },
      } },
      approval: "never",
      run: async (args, { plan, signal }) => {
        const site = text(args, "site", 120, "Site");
        text(args, "why", 1000, "Reason");
        httpsUrl(optional(args, "url", 2000, "Link"));
        const answer = await wait(plan.conversationId, "request_sign_in", args, signal);
        switch (answer.kind) {
          case "done": return `${CARD_RESULTS.done} The user says they signed in to ${site}.${answer.note ? ` Their note: ${answer.note}` : ""}`;
          case "declined": return `${CARD_RESULTS.declined} They cancelled the sign-in to ${site}.`;
          case "expired": return `${CARD_RESULTS.expired} The user did not sign in to ${site} within 15 minutes.`;
          default: return CARD_RESULTS.declined;
        }
      },
    },
    {
      name: "suggest_connector",
      description: "Offer the user a button to connect an app (a connector) so you can work with it directly. Does not wait; continue with what you can do.",
      parameters: { type: "object", additionalProperties: false, required: ["connector", "why"], properties: {
        connector: { type: "string", description: "The connector id or name, such as linear, notion, github." },
        why: { type: "string", description: "One sentence on what it would let you do." },
      } },
      readOnly: true,
      approval: "never",
      run: (args) => {
        const connector = text(args, "connector", 80, "Connector");
        text(args, "why", 1000, "Reason");
        const name = connectorName(connector);
        return name ? `Shown. The user sees a card to connect ${name}. Its tools become available in a later message once they connect it.`
          : `Shown. ${connector} is not in the connector directory; the card lets the user add it as a custom connector in Settings.`;
      },
    },
    {
      name: "show_notice",
      description: "Show the user a short notice card in the chat (something they should know but need not answer).",
      parameters: { type: "object", additionalProperties: false, required: ["title", "body"], properties: {
        title: { type: "string", description: "A few words." },
        body: { type: "string", description: "One or two sentences." },
      } },
      readOnly: true,
      approval: "never",
      run: (args) => { text(args, "title", 120, "Title"); text(args, "body", 2000, "Notice"); return "Shown."; },
    },
  ];

  async function dismissed(ctx: CrewFeatureContext): Promise<Record<string, string[]>> {
    const value = await ctx.readJson<unknown>(DISMISSED_FILE, {});
    return value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, string[]> : {};
  }

  return {
    handlers: {
      pendingCards: async (ctx, conversationId) => { context ??= ctx; return listFor(checkedId(conversationId)); },
      saveSecret: async (_ctx, cardId, value) => {
        const entry = take(cardId, "request_secret");
        const secret = checkedText(value, 64 * 1024, "Secret");
        await writeSecret(await deps.workingDirectory(entry.card.conversationId), String(entry.card.args.name ?? "").trim(), secret.trim());
        entry.finish({ kind: "secret" });
      },
      signedIn: async (_ctx, cardId, note) => {
        const entry = take(cardId, "request_sign_in");
        const text = typeof note === "string" && note.trim() ? note.trim().slice(0, 2000) : undefined;
        entry.finish(text ? { kind: "done", note: text } : { kind: "done" });
      },
      declineCard: async (_ctx, cardId) => { take(cardId).finish({ kind: "declined" }); },
      dismissCard: async (ctx, conversationId, toolId) => {
        const id = checkedId(conversationId);
        if (typeof toolId !== "string" || !/^[\w.:-]{1,200}$/.test(toolId)) throw new Error("Unknown card.");
        const all = await dismissed(ctx);
        all[id] = [...(all[id] ?? []).filter((entry) => entry !== toolId), toolId].slice(-DISMISSED_LIMIT);
        await ctx.writeJson(DISMISSED_FILE, all);
      },
      dismissedCards: async (ctx, conversationId) => (await dismissed(ctx))[checkedId(conversationId)] ?? [],
      openCardLink: async (_ctx, url) => deps.openExternal(httpsUrl(typeof url === "string" ? url : "") ?? ""),
      openConnectors: () => { deps.openSettings("connectors"); },
      saveFileCopy: async (_ctx, conversationId, path) => {
        const source = await workspaceFile(await deps.workingDirectory(checkedId(conversationId)), path);
        const target = await deps.saveCopyPath(basename(source));
        if (!target) return null;
        await copyFile(source, target);
        return target;
      },
    },
    tools: (_plan, ctx) => { context ??= ctx; return tools; },
    instructions: () => [
      "Cards you can raise in the chat:",
      "- request_secret: when a task needs an API key or password you do not have. You get a file path, never the value; read the file when needed and never show its contents.",
      "- request_sign_in: when the user must log in to a site themselves before you can go on. It waits until they press Done.",
      "- suggest_connector: when connecting an app (Linear, Notion, GitHub, ...) would let you do the task directly.",
      "- show_notice: for something the user should know that needs no answer.",
      "Do not ask for keys or sign-ins in plain text; use these cards.",
    ].join("\n"),
    onReady: (ctx) => { context = ctx; },
  };
}
