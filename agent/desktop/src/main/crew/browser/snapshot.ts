/** Page text a bot reads: an accessibility outline with element refs, never the values people type. */

// Editable controls keep their name and ref but never their value: passwords, codes and card
// numbers are typed into exactly these.
const EDITABLE = new Set(["textbox", "searchbox", "combobox", "spinbutton"]);

/** An accessibility snapshot (Playwright's `ariaSnapshotJSON({ mode: "ai" })`) as indented lines with refs. */
export function pageOutline(tree: unknown, limit = 20_000): { text: string; omitted: number } {
  const lines: string[] = [];
  let remaining = limit;
  let omitted = 0;
  function add(text: string, depth: number) {
    if (!text) return;
    if (remaining <= 0) { omitted++; return; }
    const line = ("  ".repeat(depth) + text.replace(/\s+/g, " ").trim()).slice(0, Math.min(remaining, 400));
    lines.push(line);
    remaining -= line.length + 1;
  }
  function visit(value: unknown, depth: number) {
    if (depth > 30) return;
    if (typeof value === "string") { add(value, depth); return; }
    if (Array.isArray(value)) { for (const child of value) visit(child, depth); return; }
    if (!value || typeof value !== "object") return;
    const node = value as Record<string, unknown>;
    if (typeof node.role !== "string") return;
    const flags = ["checked", "selected", "disabled", "expanded", "pressed"].filter((key) => node[key] === true);
    const name = typeof node.name === "string" && node.name ? `"${node.name}"` : "";
    const ref = typeof node.ref === "string" ? `[${node.ref}]` : "";
    add([ref, node.role, name, ...flags].filter(Boolean).join(" "), depth);
    if (EDITABLE.has(node.role)) return;
    if (typeof node.text === "string") add(node.text, depth + 1);
    visit(node.children, depth + 1);
  }
  visit(tree, 0);
  return { text: lines.join("\n"), omitted };
}

/** Fields a bot never fills or types into: passwords, one-time codes and payment details. */
export const SECRET_FIELDS = [
  'input[type="password"]', '[autocomplete~="current-password"]', '[autocomplete~="new-password"]', '[autocomplete~="one-time-code"]',
  '[autocomplete*="cc-"]', 'input[name*="card" i][name*="number" i]', 'input[name*="cvc" i]', 'input[name*="cvv" i]', 'input[name*="iban" i]',
].join(",");

/** Buttons and links that would pay or order. A bot leaves those to the user. */
export const PAYMENT_ACTION = /\b(pay|pay now|place (your )?order|buy now|complete (your )?(purchase|order|payment)|confirm (purchase|payment|order)|submit (payment|order)|checkout and pay|purchase|subscribe now)\b/i;

/** A key or chord a bot may press: letters, digits, named keys and up to four modifiers. */
export function checkKeys(value: unknown): string {
  if (typeof value !== "string" || !value.trim() || value.length > 64) throw new Error("Name a key, such as Enter, Escape, ArrowDown or Control+a.");
  const parts = value.trim().split("+");
  const key = parts.pop()!;
  const modifiers = new Set(["Alt", "Control", "Meta", "Shift", "ControlOrMeta"]);
  if (parts.length > 4 || parts.some((part) => !modifiers.has(part))) throw new Error("Modifiers are Alt, Control, Meta, Shift or ControlOrMeta, joined with +.");
  if (!/^([\x21-\x7e]|F\d{1,2}|[A-Z][A-Za-z]+)$/.test(key)) throw new Error(`"${key}" is not a key name.`);
  return [...parts, key].join("+");
}

/** Turns address-bar text into a URL: an address as is, a bare host with https, anything else a search. */
export function addressToUrl(text: string): string {
  const value = text.trim();
  if (!value) throw new Error("Enter a web address or something to search for.");
  if (/^https?:\/\//i.test(value)) {
    const url = URL.parse(value);
    if (url) return url.href;
  }
  if (/^(about:blank)$/i.test(value)) return "about:blank";
  if (!/\s/.test(value) && /^(localhost|[\w-]+(\.[\w-]+)+|\[[0-9a-f:]+\]|\d+\.\d+\.\d+\.\d+)(:\d+)?(\/.*)?$/i.test(value)) {
    const local = /^(localhost|127\.|\[::1\]|10\.|192\.168\.)/i.test(value);
    const url = URL.parse(`${local ? "http" : "https"}://${value}`);
    if (url) return url.href;
  }
  return `https://duckduckgo.com/?q=${encodeURIComponent(value)}`;
}

/** Only web pages and blank tabs: no files, browser pages, extension pages or scripts. */
export function checkBotAddress(value: unknown): string {
  if (typeof value !== "string" || !value.trim() || value.length > 8192) throw new Error("Give an address.");
  // A scheme the bot typed is taken at its word: file:, chrome:, javascript: and the like are refused, not searched for.
  const scheme = /^([a-z][a-z0-9+.-]*):/i.exec(value.trim())?.[1]?.toLowerCase();
  if (scheme && !["http", "https", "about"].includes(scheme) && !/^[a-z0-9.-]+:\d+/i.test(value.trim())) throw new Error("Bots open only http and https pages.");
  const url = URL.parse(addressToUrl(value));
  if (!url) throw new Error("That is not a web address.");
  if (url.href === "about:blank") return url.href;
  if (url.protocol !== "https:" && url.protocol !== "http:") throw new Error("Bots open only http and https pages.");
  if (url.username || url.password) throw new Error("Addresses with a user name or password are refused; ask the user to sign in.");
  return url.href;
}

/** A plain line about what the page reported since the last action: failed requests and script errors. */
export function healthLine(failed: readonly { url: string; status: number | string }[], errors: number): string {
  if (!failed.length && !errors) return "";
  const parts: string[] = [];
  if (failed.length) {
    const sample = failed.slice(0, 3).map((entry) => `${URL.parse(entry.url)?.host ?? "page"} ${entry.status}`).join(", ");
    parts.push(`${failed.length} failed request${failed.length === 1 ? "" : "s"} (${sample}${failed.length > 3 ? ", ..." : ""})`);
  }
  if (errors) parts.push(`${errors} script error${errors === 1 ? "" : "s"}`);
  return `Page reported: ${parts.join("; ")}.`;
}
