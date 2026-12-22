import { realpath, stat } from "node:fs/promises";
import { isAbsolute, join, sep } from "node:path";
import type { Locator, Page } from "playwright-core";
import type { CrewRunPlan, CrewToolResult } from "../../crew-features/types.js";
import type { FrameRecord } from "../computer/frames.js";
import type { StepEvidence } from "./evidence.js";
import type { BrowserSession } from "./session.js";
import { blockMessage } from "./egress.js";
import { healthLine, pageOutline, PAYMENT_ACTION, SECRET_FIELDS } from "./snapshot.js";

export interface BrowserToolsDeps {
  /** The bot's browser session (not necessarily started). */
  session(): Promise<BrowserSession>;
  /** The bot's browser folder: downloads land here, uploads come only from here. */
  folder: string;
  evidence: StepEvidence;
  /** A step picture was saved: the transcript and the panel show it. */
  stepped(record: FrameRecord): void;
  /** True while bot screenshots wait out the minute after the user typed a password. */
  secretCooldown(): boolean;
  /** False keeps no step pictures in the chat (the bot's Record browser steps is off); the model still sees what it asked to. */
  recordSteps?: boolean;
  /** Whether the user saved a login for this host (browser_fill_login can sign in without them). */
  savedLogin?(host: string): Promise<boolean>;
  settleMs?: number;
}

export const PAUSED = "The user took the browser while this waited, then handed it back. Nothing was done. Take a new snapshot before acting.";
export const REFUSE_SECRET = "Bots never type passwords, codes or card details. Call browser_request_sign_in so the user types it, then continue.";
export const REFUSE_PAYMENT = "Bots never pay or place orders. Tell the user what is ready and let them finish it in the bot's browser (they can take control in the Browser tab).";
const NUMBER = { type: "number" } as const;

/** The element arguments every targeted tool takes. */
export const targetProperties = {
  ref: { type: "string", description: "An element ref from the latest browser_snapshot, such as e12" },
  selector: { type: "string", description: "A CSS selector, when there is no ref" },
  x: { ...NUMBER, description: "A point in CSS pixels of the latest browser_screenshot, when there is no ref or selector" },
  y: NUMBER,
  target: { type: "string", description: "What you act on in a few words a person recognizes, such as \"Search button\". Shown on the approval and in the steps." },
};

export type Target = { kind: "locator"; locator: Locator } | { kind: "point"; x: number; y: number };
export function targetOf(page: Page, args: Record<string, unknown>, required = true): Target | null {
  if (typeof args.ref === "string" && /^[a-z0-9]{1,16}$/i.test(args.ref.trim())) return { kind: "locator", locator: page.getByRef(args.ref.trim()) };
  if (typeof args.selector === "string" && args.selector.trim()) {
    if (args.selector.length > 2000) throw new Error("The selector is too long.");
    return { kind: "locator", locator: page.locator(args.selector.trim()).first() };
  }
  if (typeof args.x === "number" && typeof args.y === "number" && Number.isFinite(args.x) && Number.isFinite(args.y)) return { kind: "point", x: args.x, y: args.y };
  if (required) throw new Error("Say which element: a ref from browser_snapshot, a CSS selector, or x and y.");
  return null;
}
export const label = (args: Record<string, unknown>): string | undefined => typeof args.target === "string" && args.target.trim() ? args.target.trim().slice(0, 160) : undefined;

/** The center of a target, for the bot's pointer in the live view. */
export async function centerOf(target: Target): Promise<{ x: number; y: number } | null> {
  if (target.kind === "point") return target;
  const box = await target.locator.boundingBox({ timeout: 3000 }).catch(() => null);
  return box ? { x: box.x + box.width / 2, y: box.y + box.height / 2 } : null;
}

/** Refuses typing into a password, code or card field (the target, or whatever has focus). */
export async function refuseSecretField(page: Page, target: Target | null): Promise<void> {
  const secret = target?.kind === "locator"
    ? await target.locator.evaluate((element, selector) => element.matches(selector), SECRET_FIELDS, { timeout: 7000 })
    : await page.evaluate(({ selector, point }) => {
      const element = point ? document.elementFromPoint(point.x, point.y) : document.activeElement;
      return !!element && element instanceof Element && element.matches(selector);
    }, { selector: SECRET_FIELDS, point: target?.kind === "point" ? { x: target.x, y: target.y } : null });
  if (secret) throw new Error(REFUSE_SECRET);
}

/** Refuses a click that would pay or place an order. */
export async function refusePayment(page: Page, target: Target): Promise<void> {
  const text = target.kind === "locator"
    ? await target.locator.evaluate((element) => [element.getAttribute("aria-label"), (element as HTMLElement).innerText, (element as HTMLInputElement).value].filter(Boolean).join(" "), undefined, { timeout: 7000 }).catch(() => "")
    : await page.evaluate(({ x, y }) => { const element = document.elementFromPoint(x, y)?.closest("button,a,input,[role=button]"); return element ? [element.getAttribute("aria-label"), (element as HTMLElement).innerText, (element as HTMLInputElement).value].filter(Boolean).join(" ") : ""; }, target).catch(() => "");
  if (PAYMENT_ACTION.test(text.slice(0, 200))) throw new Error(REFUSE_PAYMENT);
}

/** A file the bot may upload: inside its browser folder, a regular file. */
export async function uploadable(folder: string, path: unknown): Promise<string> {
  if (typeof path !== "string" || !path.trim()) throw new Error("Name each file.");
  const root = await realpath(folder).catch(() => { throw new Error(`Put the files in ${folder} first.`); });
  const full = await realpath(isAbsolute(path) ? path : join(root, path)).catch(() => { throw new Error(`${path} is not in ${folder}.`); });
  if (!full.startsWith(root + sep)) throw new Error(`Only files in ${folder} can be uploaded.`);
  if (!(await stat(full)).isFile()) throw new Error(`${path} is not a file.`);
  return full;
}

/** Waits briefly for the page to settle after an action. */
export async function settle(page: Page, ms: number, signal: AbortSignal): Promise<void> {
  await page.waitForLoadState("domcontentloaded", { timeout: 4000 }).catch(() => {});
  if (ms > 0) await new Promise((resolve) => setTimeout(resolve, ms));
  signal.throwIfAborted();
}

/** Resolves when a JS dialog opens on the page: an action that opened one returns early. */
export function dialogOpened(session: BrowserSession, page: Page): { promise: Promise<"dialog">; cancel: () => void } {
  let timer: ReturnType<typeof setInterval>;
  const promise = new Promise<"dialog">((resolve) => { timer = setInterval(() => { if (session.dialogOf(page)) resolve("dialog"); }, 100); });
  return { promise, cancel: () => clearInterval(timer) };
}

/** An outline of the page with refs for the next actions. */
export async function outline(page: Page, limit: number, signal: AbortSignal): Promise<string> {
  if (page.url() === "about:blank") return "This tab is blank. Open a page with browser_navigate.";
  const tree = await page.ariaSnapshotJSON({ mode: "ai", depth: 30, timeout: 7000, signal });
  const { text, omitted } = pageOutline(tree, limit);
  return text + (omitted ? `\n[${omitted} more lines left out. Use browser_read for text.]` : "");
}

/** The front tab's address and title, one line. */
export async function where(page: Page): Promise<string> {
  const title = (await page.title().catch(() => "")).replace(/\s+/g, " ").slice(0, 160);
  return `${page.url() || "about:blank"}${title ? ` · ${title}` : ""}`;
}

/** A browser error as one plain line for the bot: no driver call logs. */
export function plainError(error: unknown): string {
  const message = error instanceof Error ? error.message : String(error);
  if (/Timeout \d+ms exceeded/.test(message)) return "That element was not ready in time: it may be hidden, covered or gone. Take a new snapshot and try again.";
  if (/strict mode violation/.test(message)) return "That selector matches more than one element. Use a ref from browser_snapshot.";
  return message.split("\n")[0]!.replace(/^[a-zA-Z]+\.[a-zA-Z]+: /, "").slice(0, 400);
}

/** Runs one bot action on its page with a step picture, the page's report and anything blocked. */
export async function step(plan: CrewRunPlan, deps: BrowserToolsDeps, tool: string, caption: string, signal: AbortSignal,
  work: (page: Page, session: BrowserSession, signal: AbortSignal) => Promise<string>, options: { readOnly?: boolean; outline?: number; image?: boolean } = {}): Promise<string | CrewToolResult> {
  const session = await deps.session();
  const bot = plan.speaker;
  const done = await session.control.run({ botName: bot.name, action: caption, ...(options.readOnly ? { readOnly: true } : {}) }, signal, async (active) => {
    const page = await session.pageFor(bot.id);
    session.use();
    const opened = dialogOpened(session, page);
    let summary: string;
    try {
      const result = await Promise.race([work(page, session, active).catch((error: unknown) => { throw new Error(plainError(error)); }), opened.promise]);
      summary = result === "dialog" ? "The page opened a dialog." : result;
    } finally { opened.cancel(); }
    const current = (await session.pageFor(bot.id));
    const dialog = session.dialogOf(current);
    if (!dialog) await settle(current, deps.settleMs ?? 300, active);
    const parts = [summary, `Tab ${session.tabOf(current)?.id ?? "?"}: ${await where(current)}`];
    if (dialog) parts.push(`A ${dialog.type} dialog is open: "${dialog.message.slice(0, 300)}". Answer it with browser_dialog.`);
    let image: CrewToolResult["images"];
    if (!dialog) {
      const shot = await current.screenshot({ type: "jpeg", quality: 70, scale: "css", timeout: 8000 }).catch(() => null);
      if (shot) {
        const size = current.viewportSize() ?? { width: 1280, height: 800 };
        const record = deps.recordSteps === false ? null : await deps.evidence.record(plan.conversationId, { botId: bot.id, tool, url: current.url(), summary }, { data: shot, ...size }, caption);
        if (record) { deps.stepped(record); parts.push(`Step ${record.id}.`); }
        if (options.image && !deps.secretCooldown()) image = [{ data: shot.toString("base64"), mimeType: "image/jpeg" }];
      }
    }
    const health = session.health.drain();
    const line = healthLine(health.failed, health.errors);
    if (line) parts.push(line);
    for (const entry of session.blocked()) parts.push(`Blocked: ${blockMessage(entry.host, entry.reason)}`);
    if (options.outline && !dialog) parts.push("", await outline(current, options.outline, active).catch(() => "The page could not be read yet; call browser_snapshot."));
    return image ? { text: parts.join("\n"), images: image } : parts.join("\n");
  });
  return "paused" in done ? PAUSED : done.ok;
}
