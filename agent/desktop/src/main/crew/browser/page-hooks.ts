import { randomBytes } from "node:crypto";
import type { BrowserContext, Dialog, FileChooser, JSHandle, Page } from "playwright-core";
import type { BrowserCard } from "./api.js";

export const cardId = (): string => `c-${randomBytes(5).toString("hex")}`;

/** Runs in every page: tells the app when the page copies text or asks for a passkey. */
export const PAGE_SCRIPT = `(() => {
  const copied = (text) => { try { if (typeof text === "string" && text) globalThis.__expCrewCopied(text.slice(0, 4000)); } catch {} };
  try {
    const clip = navigator.clipboard;
    if (clip && clip.writeText) { const write = clip.writeText.bind(clip); clip.writeText = (text) => { copied(String(text)); return write(text).catch(() => undefined); }; }
  } catch {}
  document.addEventListener("copy", (event) => { setTimeout(() => copied(event.clipboardData?.getData("text/plain") || String(getSelection() || "")), 0); }, true);
  try {
    const credentials = navigator.credentials;
    if (credentials) for (const name of ["get", "create"]) {
      const original = credentials[name].bind(credentials);
      credentials[name] = (options) => {
        if (options && options.publicKey) { try { globalThis.__expCrewPasskey(location.hostname); } catch {} return Promise.reject(new DOMException("This browser cannot use passkeys.", "NotAllowedError")); }
        return original(options);
      };
    }
  } catch {}
})();`;

/** What a page asked for, by card id, with the objects needed to answer. */
export interface PendingCards {
  dialogs: Map<string, { page: Page; dialog: Dialog }>;
  files: Map<string, { page: Page; chooser: FileChooser }>;
  selects: Map<string, { page: Page; element: JSHandle }>;
  auth: Map<string, { page: Page; origin: string; url: string }>;
}
export const emptyCards = (): PendingCards => ({ dialogs: new Map(), files: new Map(), selects: new Map(), auth: new Map() });

/** Page health since the last bot action: failed requests and script errors. */
export class PageHealth {
  failed: { url: string; status: number | string }[] = [];
  errors = 0;
  watch(page: Page): void {
    page.on("requestfailed", (request) => {
      const failure = request.failure()?.errorText ?? "failed";
      // Requests the egress gate or the page itself cancelled are not the page's failures.
      if (/ERR_ABORTED|ERR_BLOCKED_BY_CLIENT/.test(failure)) return;
      if (this.failed.length < 20) this.failed.push({ url: request.url(), status: failure.replace(/^net::/, "") });
    });
    page.on("response", (response) => {
      const type = response.request().resourceType();
      if (response.status() >= 500 || (response.status() >= 400 && (type === "document" || type === "xhr" || type === "fetch"))) {
        if (this.failed.length < 20) this.failed.push({ url: response.url(), status: response.status() });
      }
    });
    page.on("pageerror", () => { this.errors++; });
  }
  drain(): { failed: { url: string; status: number | string }[]; errors: number } {
    const result = { failed: this.failed, errors: this.errors };
    this.failed = [];
    this.errors = 0;
    return result;
  }
}

/** Reads a native `<select>` at a point of the page: its options, or null when the point is not one. */
export async function selectAt(page: Page, x: number, y: number): Promise<{ element: JSHandle; card: Extract<BrowserCard, { kind: "select" }> } | null> {
  const element = await page.evaluateHandle(({ x, y }) => {
    const found = document.elementFromPoint(x, y);
    const select = found instanceof HTMLSelectElement ? found : found?.closest("select");
    return select && !select.disabled && !select.multiple && select.size <= 1 ? select : null;
  }, { x, y });
  const options = await element.evaluate((select) => select instanceof HTMLSelectElement
    ? [...select.options].map((option) => ({ value: option.value, label: option.label || option.text, selected: option.selected, disabled: option.disabled })) : null);
  if (!options) { await element.dispose(); return null; }
  return { element, card: { kind: "select", id: cardId(), multiple: false, options: options.slice(0, 500) } };
}

/** Chooses options of a native `<select>` the way a person would, firing input and change. */
export async function chooseOptions(element: JSHandle, values: readonly string[]): Promise<void> {
  await element.evaluate((select, chosen) => {
    if (!(select instanceof HTMLSelectElement)) return;
    for (const option of select.options) option.selected = chosen.includes(option.value);
    select.dispatchEvent(new Event("input", { bubbles: true }));
    select.dispatchEvent(new Event("change", { bubbles: true }));
  }, [...values]);
}

/** Wires a context's page-level reports (copied text, passkey requests) to cards. */
export async function installPageScript(context: BrowserContext, report: (card: BrowserCard) => void): Promise<void> {
  await context.exposeBinding("__expCrewCopied", (_source, text: unknown) => {
    if (typeof text === "string" && text.trim()) report({ kind: "copied", id: cardId(), text: text.slice(0, 4000) });
  });
  await context.exposeBinding("__expCrewPasskey", (_source, site: unknown) => {
    report({ kind: "passkey", id: cardId(), site: typeof site === "string" ? site.slice(0, 200) : "this site" });
  });
  await context.addInitScript(PAGE_SCRIPT);
}

/** The realm of a Basic auth challenge, or null when the response is not one. */
export function basicRealm(header: string | null | undefined): string | null {
  if (!header || !/^basic\b/i.test(header.trim())) return null;
  return /realm="([^"]*)"/i.exec(header)?.[1] ?? "";
}
