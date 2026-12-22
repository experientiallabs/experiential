import type { Page } from "playwright-core";
import type { CrewRunPlan, CrewTool } from "../../crew-features/types.js";
import type { FrameStore } from "../computer/frames.js";
import { checkBotAddress, checkKeys } from "./snapshot.js";
import { centerOf, label, outline, PAUSED, refusePayment, refuseSecretField, step, targetOf, targetProperties, uploadable, where, type BrowserToolsDeps } from "./tool-kit.js";

export type { BrowserToolsDeps };

const object = (properties: Record<string, unknown>, required: string[] = []) => ({ type: "object", properties, required, additionalProperties: false });
const text = (value: unknown, name: string, limit: number, allowEmpty = false): string => {
  if (typeof value !== "string" || (!allowEmpty && !value)) throw new Error(`Give ${name}.`);
  if (value.length > limit) throw new Error(`${name} is longer than ${limit} characters.`);
  return value;
};
const bounded = (value: unknown, low: number, high: number, fallback: number) => typeof value === "number" && Number.isFinite(value) ? Math.min(high, Math.max(low, value)) : fallback;
const OUTLINE = 12_000;
const NAV = { waitUntil: "domcontentloaded" as const, timeout: 20_000 };

/** Opens an address; a page the egress gate refused is reported, not thrown. */
async function go(page: Page, url: string, signal: AbortSignal): Promise<"ok" | "blocked"> {
  try { await page.goto(url, { ...NAV, signal }); return "ok"; } catch (error) {
    const message = (error as Error).message;
    if (/ERR_BLOCKED_BY_CLIENT/.test(message)) return "blocked";
    throw new Error(`The page did not open: ${message.split("\n")[0]!.replace(/^page\.goto: /, "")}`);
  }
}

/** The built-in browser's tools for a bot whose browser is on. */
export function browserTools(plan: CrewRunPlan, deps: BrowserToolsDeps): CrewTool[] {
  const botId = plan.speaker.id;
  const caption = (verb: string, args: Record<string, unknown>) => `${verb}${label(args) ? ` · ${label(args)}` : ""}`;
  const pointer = async (session: Awaited<ReturnType<BrowserToolsDeps["session"]>>, target: ReturnType<typeof targetOf>) => {
    const at = target ? await centerOf(target) : null;
    if (at) session.pointAt(at.x, at.y);
  };
  /** Hosts this run was told to fill a saved login on before asking the user. */
  const toldToFill = new Set<string>();
  const tools: CrewTool[] = [
    {
      name: "browser_status", readOnly: true,
      description: "See your browser: its tabs, the front tab's address and title, who controls it, an open dialog or file request, and finished downloads.",
      parameters: object({}),
      async run() {
        const session = await deps.session();
        const state = session.state();
        if (!session.context) return `The browser is ${state.status === "asleep" ? "closed after it sat unused" : "not open"}. browser_open starts it.`;
        const control = state.control.state === "user" ? "The user is using the browser; your actions wait until they hand it back." : state.control.state === "bot" ? `${state.control.botName} is acting.` : "Nobody is acting.";
        const lines = [control, "Tabs:", ...state.tabs.map((tab) => `${tab.id}${tab.active ? " (front)" : ""}${tab.loading ? " (loading)" : ""}: ${tab.url || "blank"}${tab.title ? ` · ${tab.title}` : ""}`)];
        for (const card of state.cards) {
          if (card.kind === "dialog") lines.push(`Open ${card.type} dialog: "${card.message.slice(0, 300)}"`);
          if (card.kind === "file") lines.push("The page asks for a file: use browser_upload.");
          if (card.kind === "download") lines.push(`Downloaded: ${card.path}`);
          if (card.kind === "auth") lines.push(`${card.origin} asks for a sign-in; call browser_request_sign_in.`);
        }
        return lines.join("\n");
      },
    },
    {
      name: "browser_open",
      description: "Open a web page in a new tab of your browser (starting the browser if needed) and get an outline of it with element refs.",
      parameters: object({ url: { type: "string", description: "An address or words to search for" } }, ["url"]),
      run: (args, { signal }) => step(plan, deps, "browser_open", `Opened ${String(args.url).slice(0, 120)}`, signal, async (_page, session, active) => {
        const url = checkBotAddress(args.url);
        const page = await session.newPage(botId);
        if (url !== "about:blank" && await go(page, url, active) === "blocked") return "The page was not opened.";
        return `Opened ${url}.`;
      }, { outline: OUTLINE }),
    },
    {
      name: "browser_navigate",
      description: "Go to an address in your current tab, or go back, forward or reload.",
      parameters: object({ url: { type: "string" }, action: { type: "string", enum: ["back", "forward", "reload"] } }),
      run: (args, { signal }) => step(plan, deps, "browser_navigate", args.action ? `${String(args.action).replace(/^./, (c) => c.toUpperCase())}` : `Went to ${String(args.url).slice(0, 120)}`, signal, async (page, _session, active) => {
        switch (args.action) {
          case "back": return await page.goBack({ ...NAV, waitUntil: "commit", signal: active }) ? "Went back." : "There is no earlier page.";
          case "forward": return await page.goForward({ ...NAV, waitUntil: "commit", signal: active }) ? "Went forward." : "There is no later page.";
          case "reload": await page.reload({ ...NAV, signal: active }); return "Reloaded.";
          case undefined: break;
          default: throw new Error("action is back, forward or reload.");
        }
        const url = checkBotAddress(args.url);
        if (await go(page, url, active) === "blocked") return "The page was not opened.";
        return `Went to ${url}.`;
      }, { outline: OUTLINE }),
    },
    {
      name: "browser_snapshot", readOnly: true,
      description: "An outline of the current page with element refs (such as e12) for the other browser tools. Values typed into fields are never shown.",
      parameters: object({}),
      async run(_args, { signal }) {
        const session = await deps.session();
        const page = await session.pageFor(botId);
        return `Tab ${session.tabOf(page)?.id}: ${await where(page)}\n\n${await outline(page, 20_000, signal)}`;
      },
    },
    {
      name: "browser_read", readOnly: true,
      description: "The visible text of the page (or one element), from an offset, for long pages.",
      parameters: object({ ref: targetProperties.ref, selector: targetProperties.selector, offset: { type: "number" }, max_chars: { type: "number", description: "1 to 40000; default 20000" } }),
      async run(args) {
        const session = await deps.session();
        const page = await session.pageFor(botId);
        const target = targetOf(page, args, false);
        const all = target?.kind === "locator" ? await target.locator.innerText({ timeout: 7000 }) : await page.locator("body").innerText({ timeout: 7000 }).catch(() => "");
        const offset = bounded(args.offset, 0, 1e7, 0);
        const size = bounded(args.max_chars, 1, 40_000, 20_000);
        const part = all.slice(offset, offset + size);
        return `${await where(page)}\n${part || "(no text here)"}${offset + size < all.length ? `\n[${all.length - offset - size} more characters: call again with offset ${offset + size}]` : ""}`;
      },
    },
    {
      name: "browser_screenshot", readOnly: true,
      description: "A picture of the current page (or the whole page, or one element). Point coordinates for other tools are CSS pixels of this picture.",
      parameters: object({ full_page: { type: "boolean" }, ref: targetProperties.ref, selector: targetProperties.selector }),
      run: (args, { signal }) => {
        if (deps.secretCooldown()) return "The user just typed a password or code in this browser; screenshots wait a minute. Use browser_snapshot meanwhile.";
        let extra: string | null = null;
        return step(plan, deps, "browser_screenshot", "Looked at the page", signal, async (page) => {
          const target = targetOf(page, args, false);
          if (target?.kind === "locator" || args.full_page === true) {
            const shot = target?.kind === "locator" ? await target.locator.screenshot({ type: "jpeg", quality: 70, scale: "css", timeout: 8000 }) : await page.screenshot({ type: "jpeg", quality: 70, scale: "css", fullPage: true, timeout: 10_000 });
            extra = shot.toString("base64");
          }
          const size = page.viewportSize();
          return `Screenshot of the page${size ? ` (${size.width}×${size.height} CSS pixels)` : ""}.`;
        }, { readOnly: true, image: true }).then((result) => extra && typeof result !== "string" ? { ...result, images: [{ data: extra, mimeType: "image/jpeg" as const }] } : result);
      },
    },
    {
      name: "browser_click",
      description: "Click an element (by ref or selector) or a point. Double-click with clicks: 2. Never use it to pay or place an order.",
      parameters: object({ ...targetProperties, button: { type: "string", enum: ["left", "right", "middle"] }, clicks: { type: "number" } }, ["target"]),
      run: (args, { signal }) => step(plan, deps, "browser_click", caption("Clicked", args), signal, async (page, session, active) => {
        const target = targetOf(page, args)!;
        await refusePayment(page, target);
        await pointer(session, target);
        const button = args.button === "right" || args.button === "middle" ? args.button : "left";
        const clickCount = Math.round(bounded(args.clicks, 1, 3, 1));
        const before = session.pages().length;
        if (target.kind === "point") await page.mouse.click(target.x, target.y, { button, clickCount });
        else await target.locator.click({ button, clickCount, timeout: 7000, signal: active });
        const opened = session.pages().length > before ? " It opened a new tab; browser_tabs lists it." : "";
        return `Clicked ${label(args) ?? "it"}.${opened}`;
      }),
    },
    {
      name: "browser_fill",
      description: "Clear a field and put text in it; submit: true presses Enter after. Never for passwords, codes or card numbers (use browser_request_sign_in).",
      parameters: object({ ...targetProperties, text: { type: "string" }, submit: { type: "boolean" } }, ["text", "target"]),
      run: (args, { signal }) => step(plan, deps, "browser_fill", caption("Filled", args), signal, async (page, session, active) => {
        const value = text(args.text, "text", 100_000, true);
        const target = targetOf(page, args)!;
        await refuseSecretField(page, target);
        await pointer(session, target);
        if (target.kind === "point") { await page.mouse.click(target.x, target.y); await page.keyboard.press("ControlOrMeta+a"); await page.keyboard.insertText(value); }
        else await target.locator.fill(value, { timeout: 7000, signal: active });
        if (args.submit === true) await page.keyboard.press("Enter");
        return `Filled ${label(args) ?? "the field"} with ${value.length} characters${args.submit === true ? " and submitted" : ""}.`;
      }),
    },
    {
      name: "browser_type",
      description: "Type text key by key into an element, or into whatever has focus. submit: true presses Enter after. Never for passwords or codes.",
      parameters: object({ ...targetProperties, text: { type: "string" }, submit: { type: "boolean" } }, ["text", "target"]),
      run: (args, { signal }) => step(plan, deps, "browser_type", caption("Typed into", args), signal, async (page, session, active) => {
        const value = text(args.text, "text", 100_000);
        const target = targetOf(page, args, false);
        await refuseSecretField(page, target);
        if (target) await pointer(session, target);
        if (target?.kind === "locator") await target.locator.pressSequentially(value, { delay: 10, timeout: 60_000, signal: active });
        else { if (target) await page.mouse.click(target.x, target.y); await page.keyboard.type(value, { delay: 10 }); }
        if (args.submit === true) await page.keyboard.press("Enter");
        return `Typed ${value.length} characters${args.submit === true ? " and submitted" : ""}.`;
      }),
    },
    {
      name: "browser_press",
      description: "Press a key or chord where the focus is (or on an element), such as Enter, Escape, ArrowDown, Tab or Control+a.",
      parameters: object({ key: { type: "string" }, ref: targetProperties.ref, selector: targetProperties.selector, target: targetProperties.target }, ["key"]),
      run: (args, { signal }) => step(plan, deps, "browser_press", `Pressed ${String(args.key).slice(0, 40)}`, signal, async (page, _session, active) => {
        const key = checkKeys(args.key);
        const target = targetOf(page, args, false);
        if (target?.kind === "locator") await target.locator.press(key, { timeout: 7000, signal: active });
        else await page.keyboard.press(key);
        return `Pressed ${key}.`;
      }),
    },
    {
      name: "browser_select",
      description: "Choose options of a dropdown (a native select), by value or visible label.",
      parameters: object({ ...targetProperties, values: { type: "array", items: { type: "string" }, minItems: 1, maxItems: 100 } }, ["values", "target"]),
      run: (args, { signal }) => step(plan, deps, "browser_select", caption("Chose", args), signal, async (page, _session, active) => {
        const values = Array.isArray(args.values) ? args.values.filter((value): value is string => typeof value === "string").slice(0, 100) : [];
        if (!values.length) throw new Error("Give the values to choose.");
        const target = targetOf(page, args)!;
        if (target.kind !== "locator") throw new Error("Choose the dropdown by ref or selector.");
        const chosen = await target.locator.selectOption(values, { timeout: 7000, signal: active });
        return `Chose ${chosen.join(", ") || "nothing"}.`;
      }),
    },
    {
      name: "browser_check",
      description: "Check or uncheck a checkbox, radio button or switch.",
      parameters: object({ ...targetProperties, checked: { type: "boolean", description: "Default true" } }, ["target"]),
      run: (args, { signal }) => step(plan, deps, "browser_check", caption(args.checked === false ? "Unchecked" : "Checked", args), signal, async (page, session, active) => {
        const target = targetOf(page, args)!;
        if (target.kind !== "locator") throw new Error("Choose the box by ref or selector.");
        await pointer(session, target);
        await target.locator.setChecked(args.checked !== false, { timeout: 7000, signal: active });
        return `${args.checked === false ? "Unchecked" : "Checked"} ${label(args) ?? "it"}.`;
      }),
    },
    {
      name: "browser_hover",
      description: "Move the pointer over an element or a point, to open a menu or a tooltip.",
      parameters: object(targetProperties),
      run: (args, { signal }) => step(plan, deps, "browser_hover", caption("Pointed at", args), signal, async (page, session, active) => {
        const target = targetOf(page, args)!;
        await pointer(session, target);
        if (target.kind === "point") await page.mouse.move(target.x, target.y);
        else await target.locator.hover({ timeout: 7000, signal: active });
        return "Moved the pointer.";
      }),
    },
    {
      name: "browser_drag",
      description: "Drag from one element or point to another.",
      parameters: object({ from_ref: { type: "string" }, from_selector: { type: "string" }, from_x: { type: "number" }, from_y: { type: "number" }, to_ref: { type: "string" }, to_selector: { type: "string" }, to_x: { type: "number" }, to_y: { type: "number" }, target: targetProperties.target }, ["target"]),
      run: (args, { signal }) => step(plan, deps, "browser_drag", caption("Dragged", args), signal, async (page, session) => {
        const from = targetOf(page, { ref: args.from_ref, selector: args.from_selector, x: args.from_x, y: args.from_y })!;
        const to = targetOf(page, { ref: args.to_ref, selector: args.to_selector, x: args.to_x, y: args.to_y })!;
        const start = await centerOf(from);
        const end = await centerOf(to);
        if (!start || !end) throw new Error("One of the elements is not on screen. Scroll to it first.");
        session.pointAt(end.x, end.y);
        await page.mouse.move(start.x, start.y);
        await page.mouse.down();
        await page.mouse.move(end.x, end.y, { steps: 12 });
        await page.mouse.up();
        return "Dragged.";
      }),
    },
    {
      name: "browser_scroll",
      description: "Scroll the page, or an element, by pixels. Positive dy scrolls down; default 600.",
      parameters: object({ ref: targetProperties.ref, selector: targetProperties.selector, x: targetProperties.x, y: targetProperties.y, dx: { type: "number" }, dy: { type: "number" } }),
      run: (args, { signal }) => step(plan, deps, "browser_scroll", "Scrolled", signal, async (page) => {
        const dx = bounded(args.dx, -100_000, 100_000, 0);
        const dy = bounded(args.dy, -100_000, 100_000, args.dx === undefined ? 600 : 0);
        const target = targetOf(page, args, false);
        if (target?.kind === "locator") await target.locator.evaluate((element, delta) => element.scrollBy(delta.dx, delta.dy), { dx, dy }, { timeout: 7000 });
        else {
          const size = page.viewportSize() ?? { width: 1280, height: 800 };
          await page.mouse.move(target?.x ?? size.width / 2, target?.y ?? size.height / 2);
          await page.mouse.wheel(dx, dy);
        }
        return `Scrolled by ${dx}, ${dy}.`;
      }),
    },
    {
      name: "browser_upload",
      description: `Give files to a file field, or answer the page's file request. Only files in your browser folder (${deps.folder}) can be uploaded; copy a file there first.`,
      parameters: object({ ref: targetProperties.ref, selector: targetProperties.selector, files: { type: "array", items: { type: "string" }, minItems: 1, maxItems: 10 }, target: targetProperties.target }, ["files"]),
      run: (args, { signal }) => step(plan, deps, "browser_upload", caption("Uploaded", args), signal, async (page, session) => {
        const files = Array.isArray(args.files) ? args.files.slice(0, 10) : [];
        if (!files.length) throw new Error("Name the files.");
        const paths = await Promise.all(files.map((file) => uploadable(deps.folder, file)));
        const request = [...session.pending.files].find(([, entry]) => entry.page === page);
        if (request) await session.answerFiles(request[0], paths);
        else {
          const target = targetOf(page, args, false);
          if (target?.kind !== "locator") throw new Error("The page is not asking for a file. Name the file field by ref or selector.");
          await target.locator.setInputFiles(paths, { timeout: 7000 });
        }
        return `Uploaded ${paths.length} file${paths.length === 1 ? "" : "s"}.`;
      }),
    },
    {
      name: "browser_wait", readOnly: true,
      description: "Wait (up to 60 seconds) for time to pass, text to appear, an element, an address, or the page to load.",
      parameters: object({ ms: { type: "number" }, text: { type: "string" }, selector: { type: "string" }, url_includes: { type: "string" }, load: { type: "string", enum: ["load", "domcontentloaded", "networkidle"] } }),
      run: (args, { signal }) => step(plan, deps, "browser_wait", "Waited", signal, async (page, _session, active) => {
        const timeout = 60_000;
        if (typeof args.text === "string" && args.text) await page.getByText(args.text).first().waitFor({ timeout });
        else if (typeof args.selector === "string" && args.selector) await page.locator(args.selector).first().waitFor({ timeout });
        else if (typeof args.url_includes === "string" && args.url_includes) { const part = args.url_includes; await page.waitForURL((url) => url.href.includes(part), { timeout }); }
        else if (args.load === "load" || args.load === "domcontentloaded" || args.load === "networkidle") await page.waitForLoadState(args.load, { timeout });
        else await new Promise<void>((resolve, reject) => { const timer = setTimeout(resolve, bounded(args.ms, 0, 60_000, 1000)); active.addEventListener("abort", () => { clearTimeout(timer); reject(active.reason); }, { once: true }); });
        return "Done waiting.";
      }, { readOnly: true }),
    },
    {
      name: "browser_dialog",
      description: "Answer the page's alert, confirm or prompt: accept (with text for a prompt) or dismiss.",
      parameters: object({ accept: { type: "boolean" }, text: { type: "string" } }, ["accept"]),
      run: (args, { signal }) => step(plan, deps, "browser_dialog", args.accept ? "Accepted a dialog" : "Dismissed a dialog", signal, async (page, session) => {
        const dialog = session.dialogOf(page);
        if (!dialog) throw new Error("No dialog is open on this tab.");
        await session.answerDialog(dialog.id, args.accept === true, typeof args.text === "string" ? args.text.slice(0, 4000) : undefined);
        return `${args.accept ? "Accepted" : "Dismissed"} the ${dialog.type}.`;
      }),
    },
    {
      name: "browser_tabs",
      description: "List, open, switch to or close tabs. Tab ids look like t3.",
      parameters: object({ action: { type: "string", enum: ["list", "new", "switch", "close"] }, tab: { type: "string" }, url: { type: "string" } }, ["action"]),
      run: (args, { signal }) => step(plan, deps, "browser_tabs", `Tabs: ${String(args.action)}`, signal, async (_page, session, active) => {
        switch (args.action) {
          case "list": break;
          case "new": {
            const page = await session.newPage(botId);
            if (typeof args.url === "string" && args.url) await page.goto(checkBotAddress(args.url), { ...NAV, signal: active });
            break;
          }
          case "switch": case "close": {
            const page = typeof args.tab === "string" ? session.pageById(args.tab) : undefined;
            if (!page) throw new Error("No such tab. List the tabs first.");
            if (args.action === "switch") session.setBotPage(botId, page);
            else await session.closePage(page);
            break;
          }
          default: throw new Error("action is list, new, switch or close.");
        }
        return session.state().tabs.map((tab) => `${tab.id}${tab.active ? " (front)" : ""}: ${tab.url || "blank"}${tab.title ? ` · ${tab.title}` : ""}`).join("\n");
      }, { readOnly: args.action === "list" }),
    },
    {
      name: "browser_close",
      description: "Close a tab, or the whole browser when no tab is named. Sign-ins are kept.",
      parameters: object({ tab: { type: "string" } }),
      async run(args, { signal }) {
        const session = await deps.session();
        const done = await session.control.run({ botName: plan.speaker.name, action: "Close" }, signal, async () => {
          if (typeof args.tab === "string") {
            const page = session.pageById(args.tab);
            if (!page) throw new Error("No such tab.");
            await session.closePage(page);
            return `Closed ${args.tab}.`;
          }
          await session.close();
          return "Closed the browser. Its sign-ins are kept; browser_open starts it again.";
        });
        return "paused" in done ? PAUSED : done.ok;
      },
    },
    {
      name: "browser_restart",
      description: "Restart your browser when it is stuck. Open tabs close; sign-ins are kept.",
      parameters: object({}),
      async run(_args, { signal }) {
        const session = await deps.session();
        const done = await session.control.run({ botName: plan.speaker.name, action: "Restart" }, signal, async () => {
          await session.close();
          await session.start();
          return "Restarted the browser.";
        });
        return "paused" in done ? PAUSED : done.ok;
      },
    },
    {
      name: "browser_eval",
      description: "Run a JavaScript expression in the current page and get its JSON result. Refused while a password is filled in on the page.",
      parameters: object({ expression: { type: "string" } }, ["expression"]),
      run: (args, { signal }) => step(plan, deps, "browser_eval", "Ran a script", signal, async (page) => {
        const expression = text(args.expression, "an expression", 64_000);
        if (await page.evaluate(() => [...document.querySelectorAll("input[type=password]")].some((input) => (input as HTMLInputElement).value !== ""))) throw new Error("A password is filled in on this page; scripts wait until it is submitted or cleared.");
        const value = await page.evaluate((source) => { const result = (0, eval)(source); return Promise.resolve(result).then((settled) => { try { return JSON.stringify(settled) ?? "undefined"; } catch { return String(settled); } }); }, expression);
        return `Result: ${String(value).slice(0, 20_000)}`;
      }),
    },
    {
      name: "browser_request_sign_in", approval: "never",
      description: "Ask the user to do something only they should in your browser: sign in, type a password or code, solve a check, approve a payment. Waits until they hand the browser back.",
      parameters: object({ reason: { type: "string", description: "What the user should do, in one sentence" } }, ["reason"]),
      async run(args, { signal }) {
        const reason = text(args.reason, "a reason", 300);
        const session = await deps.session();
        await session.start();
        // A login the user saved fills without them: the first ask on such a site says so instead of raising a card.
        const host = URL.parse(session.activeUrl() ?? "")?.host;
        if (host && !toldToFill.has(host) && await deps.savedLogin?.(host).catch(() => false)) {
          toldToFill.add(host);
          return `A login is saved for ${host}. Call browser_fill_login first; ask the user only if that does not sign you in.`;
        }
        const handled = await session.control.request(plan.speaker.name, reason, signal);
        return handled ? "The user did it and handed the browser back. Take a new snapshot before continuing." : "The user declined. Continue another way or ask them in your reply.";
      },
    },
  ];
  return tools;
}

/** Shows a bot a picture of its browser from this chat (one the user pointed at, or a step). */
export function pictureViewer(plan: CrewRunPlan, frames: FrameStore): CrewTool {
  return {
    name: "browser_view_picture", readOnly: true, approval: "never",
    description: "See a saved picture of your browser from this chat, by its id (such as one the user pointed at).",
    parameters: object({ picture_id: { type: "string" } }, ["picture_id"]),
    async run(args) {
      const record = typeof args.picture_id === "string" ? await frames.find(plan.conversationId, args.picture_id) : null;
      if (!record) throw new Error("No such picture in this chat.");
      return { text: `${record.caption} (${record.id}, ${record.width}×${record.height}).`, images: [{ data: (await frames.read(record)).toString("base64"), mimeType: record.mimeType }] };
    },
  };
}
