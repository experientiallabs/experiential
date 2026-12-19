import { randomUUID } from "node:crypto";
import { copyFile } from "node:fs/promises";
import { basename, join } from "node:path";
import {
  APPROVAL_LEVELS, CARD_RESULTS, CARD_WAIT_MS, cardKey,
  type ApprovalLevel, type ApprovalSettings, type BotProfileFields, type PendingCard, type ProfileChange, type WaitingCardTool,
} from "../../../crew-chat-cards-types.js";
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
  /** Keeps a requested secret for one bot, encrypted; returns its vault name. Default: the shell's vault. */
  storeSecret?(botId: string, name: string, value: string, label: string): Promise<string>;
  /** Asks where to save a copy of a file; null when the user cancels. */
  saveCopyPath(defaultName: string): Promise<string | null>;
  /** Changes a bot's own role or personality in the roster; the fields before and after. Without it, bots get no `update_my_profile`. */
  updateBot?(botId: string, patch: Partial<BotProfileFields>): Promise<{ before: BotProfileFields; after: BotProfileFields }>;
  /** Puts back fields a bot changed (Undo). */
  restoreBot?(botId: string, before: Partial<BotProfileFields>): Promise<void>;
  /** Per-chat approval levels and command allowlists (the app's `ToolApprovals`). */
  approvals?: {
    settings(chatId: string): ApprovalSettings;
    setLevel(chatId: string, level: ApprovalLevel, confirmed?: boolean): Promise<ApprovalSettings>;
    setAllowlist(chatId: string, prefixes: unknown): Promise<ApprovalSettings>;
  };
}

type Answer = { kind: "secret"; name: string } | { kind: "done"; note?: string } | { kind: "declined" } | { kind: "expired" };
interface Waiting { card: PendingCard; finish(answer: Answer): void }

const SECRET_NAME = /^[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}$/;
const DISMISSED_FILE = "dismissed.json";
const DISMISSED_LIMIT = 200;
const WAITING_FILE = "waiting.json";
/** How long a card that can no longer be answered stays to say so. */
const ENDED_KEEP_MS = 7 * 24 * 60 * 60 * 1000;
const CHANGES_FILE = "profile-changes.json";
const CHANGES_LIMIT = 200;
const PROFILE_LIMITS: Record<keyof BotProfileFields, number> = { role: 80, personality: 4000 };
const PROFILE_WORDS: Record<keyof BotProfileFields, string> = { role: "role", personality: "standing instructions" };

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

/** The vault's name for a secret a bot asked for: upper case letters, digits and underscores. */
export function vaultName(name: string): string {
  const upper = name.toUpperCase().replace(/[^A-Z0-9_]/g, "_");
  return /^[A-Z]/.test(upper) ? upper.slice(0, 64) : `S_${upper}`.slice(0, 64);
}

/**
 * Keeps a secret the person pasted in the app's vault (encrypted through the one credential
 * encryption, never written as plain text), usable only by the bot that asked. It reaches a
 * command's environment through secrets_run and nothing else.
 */
async function vaultSecret(botId: string, name: string, value: string, label: string): Promise<string> {
  const { runningShell } = await import("../../crew-features/shell/index.js");
  const shell = runningShell();
  if (!shell) throw new Error("The secrets vault is not available. Add the secret in Settings, Secrets.");
  const saved = await shell.vault.save({ name: vaultName(name), value, description: label.slice(0, 200), bots: [botId] });
  return saved.name;
}

/** Cards bots raise in the transcript and their tools (`CardsApi` in crew-chat-cards-types.ts). */
export function cardsPart(deps: CardDeps): ChatPart {
  const waiting = new Map<string, Waiting>();
  /** Cards that waited when the app last closed: their tool calls can no longer be answered. */
  const ended = new Map<string, PendingCard>();
  let context: CrewFeatureContext | null = null;
  let loaded: Promise<void> | null = null;
  let saving: Promise<void> = Promise.resolve();
  // Live cards first, so a call the runner asks again wins over the ended copy.
  const listFor = (conversationId: string) => [...[...waiting.values()].map((entry) => entry.card), ...ended.values()].filter((card) => card.conversationId === conversationId);
  const save = () => {
    const ctx = context;
    if (!ctx) return;
    const cards = [...[...waiting.values()].map((entry) => entry.card), ...ended.values()];
    saving = saving.catch(() => {}).then(() => ctx.writeJson(WAITING_FILE, cards)).catch(() => {});
  };
  const changed = (conversationId: string) => { save(); context?.emit("cards-pending", { conversationId, cards: listFor(conversationId) }); };
  /** Reads the cards left waiting by the last session; every one of them ended with it. */
  const load = (ctx: CrewFeatureContext) => loaded ??= (async () => {
    const saved = await ctx.readJson<unknown>(WAITING_FILE, []).catch(() => []);
    const now = Date.now();
    for (const value of Array.isArray(saved) ? saved as Partial<PendingCard>[] : []) {
      if (typeof value?.id !== "string" || typeof value.conversationId !== "string" || !["request_secret", "request_sign_in"].includes(value.tool as string) ||
        !value.args || typeof value.args !== "object" || typeof value.createdAt !== "number") continue;
      const endedAt = typeof value.endedAt === "number" ? value.endedAt : now;
      if (now - endedAt > ENDED_KEEP_MS || waiting.has(value.id)) continue;
      ended.set(value.id, { ...value as PendingCard, endedAt });
    }
    save();
  })();
  const take = (value: unknown, tool?: WaitingCardTool): Waiting => {
    const entry = typeof value === "string" ? waiting.get(value) : undefined;
    if (!entry || (tool && entry.card.tool !== tool)) throw new Error("This request is no longer waiting.");
    return entry;
  };

  /** Shows a waiting card until the user answers, the run stops, or the wait runs out. */
  function wait(conversationId: string, tool: WaitingCardTool, args: Record<string, unknown>, signal: AbortSignal, botId?: string): Promise<Answer> {
    signal.throwIfAborted();
    const now = Date.now();
    const card: PendingCard = { id: randomUUID(), conversationId, tool, args, createdAt: now, expiresAt: now + CARD_WAIT_MS, ...(botId ? { botId } : {}) };
    return new Promise<Answer>((resolve, reject) => {
      const done = () => { clearTimeout(timer); signal.removeEventListener("abort", aborted); waiting.delete(card.id); changed(conversationId); };
      const aborted = () => { done(); reject(new Error(`${CARD_RESULTS.stopped} The request was cancelled.`)); };
      const timer = setTimeout(() => { done(); resolve({ kind: "expired" }); }, CARD_WAIT_MS);
      signal.addEventListener("abort", aborted, { once: true });
      const key = cardKey(tool, args);
      for (const [id, old] of ended) if (old.conversationId === conversationId && cardKey(old.tool, old.args) === key) ended.delete(id);
      waiting.set(card.id, { card, finish: (answer) => { done(); resolve(answer); } });
      changed(conversationId);
    });
  }

  const tools: CrewTool[] = [
    {
      name: "request_secret",
      description: "Ask the user for an API key, token or password. The user pastes it into a private card; it is kept encrypted in the secrets vault for you alone, and you get its name, never the value: use it with secrets_run. Call it only when a task truly needs a credential you do not have.",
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
        const answer = await wait(plan.conversationId, "request_secret", args, signal, plan.speaker.id);
        switch (answer.kind) {
          case "secret": return `${CARD_RESULTS.saved} The user saved ${label} in the encrypted secrets vault as ${answer.name}, for you only. You never see its value: run a command that needs it with secrets_run, secrets: ["${answer.name}"], and it is set as $${answer.name} in that command's environment. Never print it, repeat it in a reply, or copy it into a file or log.`;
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
    {
      name: "update_my_profile",
      description: "Change your own role (the one line on the roster, such as \"Researcher\") or your standing instructions (who you are and how you work), when the user asks for it or agrees to it. Send the complete new text of each field you change. The user sees the change and can undo it. It applies from your next message.",
      parameters: { type: "object", additionalProperties: false, properties: {
        role: { type: "string", description: "Your new role, one short line." },
        personality: { type: "string", description: "Your complete new standing instructions." },
      } },
      approval: "first-use",
      run: async (args, { plan }) => {
        if (!deps.updateBot) throw new Error("Profiles cannot be changed here.");
        const patch: Partial<BotProfileFields> = {};
        for (const field of ["role", "personality"] as const) {
          if (args[field] === undefined || args[field] === null) continue;
          if (typeof args[field] !== "string" || args[field].length > PROFILE_LIMITS[field]) throw new Error(`The ${PROFILE_WORDS[field]} must be text of at most ${PROFILE_LIMITS[field].toLocaleString("en-US")} characters.`);
          patch[field] = args[field].trim();
        }
        if (!Object.keys(patch).length) throw new Error("Give a new role or new standing instructions.");
        const { before, after } = await deps.updateBot(plan.speaker.id, patch);
        const fields = (Object.keys(patch) as (keyof BotProfileFields)[]).filter((field) => before[field] !== after[field]);
        if (!fields.length) return "Unchanged. Your profile already says that.";
        const change: ProfileChange = {
          id: randomUUID(), conversationId: plan.conversationId, botId: plan.speaker.id, at: Date.now(), undone: false,
          before: Object.fromEntries(fields.map((field) => [field, before[field]])), after: Object.fromEntries(fields.map((field) => [field, after[field]])),
        };
        await changes.write(change);
        return `${CARD_RESULTS.updated} Your ${fields.map((field) => PROFILE_WORDS[field]).join(" and ")} changed. It applies from your next message.\nChange: ${change.id}`;
      },
    },
  ];

  /** Profile changes bots made, kept so their cards can show and undo them after a restart. */
  const changes = {
    async all(): Promise<Record<string, ProfileChange>> {
      if (!context) return {};
      const value = await context.readJson<unknown>(CHANGES_FILE, {});
      return value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, ProfileChange> : {};
    },
    async write(change: ProfileChange): Promise<void> {
      if (!context) throw new Error("Profiles cannot be changed yet.");
      const all = await changes.all();
      const kept = Object.values(all).filter((entry) => entry.id !== change.id).sort((a, b) => a.at - b.at).slice(-(CHANGES_LIMIT - 1));
      await context.writeJson(CHANGES_FILE, Object.fromEntries([...kept, change].map((entry) => [entry.id, entry])));
    },
  };
  const changeId = (value: unknown) => {
    if (typeof value !== "string" || !/^[0-9a-f-]{36}$/.test(value)) throw new Error("Unknown change.");
    return value;
  };
  const approvals = () => {
    if (!deps.approvals) throw new Error("Approval settings are not available here.");
    return deps.approvals;
  };
  const approvalsChanged = (conversationId: string, settings: ApprovalSettings) => { context?.emit("approval-settings", { conversationId, settings }); return settings; };

  async function dismissed(ctx: CrewFeatureContext): Promise<Record<string, string[]>> {
    const value = await ctx.readJson<unknown>(DISMISSED_FILE, {});
    return value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, string[]> : {};
  }

  return {
    handlers: {
      pendingCards: async (ctx, conversationId) => { context ??= ctx; await load(ctx); return listFor(checkedId(conversationId)); },
      saveSecret: async (_ctx, cardId, value) => {
        const entry = take(cardId, "request_secret");
        const secret = checkedText(value, 64 * 1024, "Secret");
        if (!entry.card.botId) throw new Error("This request no longer names its bot. Ask it again.");
        const name = await (deps.storeSecret ?? vaultSecret)(entry.card.botId, String(entry.card.args.name ?? "").trim(), secret.trim(), String(entry.card.args.label ?? ""));
        entry.finish({ kind: "secret", name });
      },
      signedIn: async (_ctx, cardId, note) => {
        const entry = take(cardId, "request_sign_in");
        const text = typeof note === "string" && note.trim() ? note.trim().slice(0, 2000) : undefined;
        entry.finish(text ? { kind: "done", note: text } : { kind: "done" });
      },
      declineCard: async (_ctx, cardId) => { take(cardId).finish({ kind: "declined" }); },
      forgetCard: async (ctx, cardId) => {
        await load(ctx);
        const card = typeof cardId === "string" ? ended.get(cardId) : undefined;
        if (!card) return;
        ended.delete(card.id);
        changed(card.conversationId);
      },
      profileChange: async (ctx, id) => { context ??= ctx; return (await changes.all())[changeId(id)] ?? null; },
      undoProfileChange: async (ctx, id) => {
        context ??= ctx;
        const change = (await changes.all())[changeId(id)];
        if (!change) throw new Error("This change is no longer known.");
        if (change.undone) throw new Error("This change was already undone.");
        if (!deps.restoreBot) throw new Error("Profiles cannot be changed here.");
        await deps.restoreBot(change.botId, change.before);
        const undone = { ...change, undone: true };
        await changes.write(undone);
        ctx.emit("profile-change", undone);
        return undone;
      },
      approvalSettings: async (_ctx, conversationId) => {
        const id = checkedId(conversationId);
        return deps.approvals?.settings(id) ?? { level: "ask", allowlist: [], fullAccessConfirmed: false };
      },
      setApprovalLevel: async (_ctx, conversationId, level, confirmed) => {
        const id = checkedId(conversationId);
        if (!APPROVAL_LEVELS.includes(level as ApprovalLevel)) throw new Error("Unknown approval level.");
        return approvalsChanged(id, await approvals().setLevel(id, level as ApprovalLevel, confirmed === true));
      },
      setApprovalAllowlist: async (_ctx, conversationId, prefixes) => {
        const id = checkedId(conversationId);
        return approvalsChanged(id, await approvals().setAllowlist(id, prefixes));
      },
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
    tools: (_plan, ctx) => { context ??= ctx; return deps.updateBot ? tools : tools.filter((tool) => tool.name !== "update_my_profile"); },
    instructions: () => [
      "Cards you can raise in the chat:",
      "- request_secret: when a task needs an API key or password you do not have. You get a file path, never the value; read the file when needed and never show its contents.",
      "- request_sign_in: when the user must log in to a site themselves before you can go on. It waits until they press Done.",
      "- suggest_connector: when connecting an app (Linear, Notion, GitHub, ...) would let you do the task directly.",
      "- show_notice: for something the user should know that needs no answer.",
      ...deps.updateBot ? ["- update_my_profile: when the user asks you to change your own role or standing instructions, or agrees to a change you suggest."] : [],
      "Do not ask for keys or sign-ins in plain text; use these cards.",
    ].join("\n"),
    onReady: async (ctx) => { context = ctx; await load(ctx); },
  };
}
