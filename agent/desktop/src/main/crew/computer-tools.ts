import type { CrewRunPlan, CrewTool, CrewToolResult } from "../crew-features/types.js";
import { HAND_OFF_KINDS, HAND_OFF_MINUTES, type ComputerControl, type ComputerActionMeta, type HandOffKind } from "./computer/control.js";
import type { FrameRecord, FrameStore } from "./computer/frames.js";
import type { LocalSandboxes } from "./computer/sandbox.js";
import { displaysOf, parseKeys, permissionsReady, type ComputerDriver, type MouseButton, type Point } from "./computer/types.js";

/** Width of the pictures the model sees. Click coordinates are pixels of this picture. */
export const MODEL_FRAME_WIDTH = 1280;
/** How long an action's effect gets before the follow-up picture. */
const SETTLE_MS = 450;
const MAX_TEXT = 4000;

export interface ComputerToolsDeps {
  driver: () => ComputerDriver;
  control: ComputerControl;
  frames: FrameStore;
  sandboxes: LocalSandboxes;
  /** The bot's own sandbox folder (mounted at /work). */
  sandboxFolder(botId: string): string;
  /** A frame was saved: the Screen tab and the transcript show it. */
  framed(record: FrameRecord): void;
  settleMs?: number;
  /** For a sandbox bot: its private desktop's driver and its own lease (not the Mac's). */
  desktop?: { driver: () => ComputerDriver; control: ComputerControl };
  /** What the tool descriptions call the screen. */
  screenName?: string;
  /** A bot pointed somewhere on the real screen (the cursor mark). */
  pointed?(at: Point, botName: string): void;
  /** The display the bot looks at unless it names one (its Screen tab choice). */
  displayFor?(botId: string): string | undefined;
  /** A bot could not use this Mac, and why (the menu-bar item says so, with the one fix). */
  blocked?(botName: string, reason: string): void;
}

const number = (value: unknown, name: string): number => {
  if (typeof value !== "number" || !Number.isFinite(value)) throw new Error(`${name} must be a number.`);
  return value;
};
const text = (value: unknown, name: string, limit: number): string => {
  if (typeof value !== "string" || !value.trim()) throw new Error(`Give ${name}.`);
  if (value.length > limit) throw new Error(`${name} is longer than ${limit} characters.`);
  return value;
};
const optionalTarget = (value: unknown): string | undefined => typeof value === "string" && value.trim() ? value.trim().slice(0, 160) : undefined;
const pause = (ms: number, signal: AbortSignal) => new Promise<void>((resolve, reject) => {
  if (signal.aborted) { reject(signal.reason); return; }
  const timer = setTimeout(() => { signal.removeEventListener("abort", stop); resolve(); }, ms);
  const stop = () => { clearTimeout(timer); reject(signal.reason); };
  signal.addEventListener("abort", stop, { once: true });
});

/** A shell word: the text in single quotes, safe for sh. */
const quote = (value: string) => `'${value.replaceAll("'", "'\\''")}'`;

const PAUSED = "The user took control of the screen while this waited, then handed it back. Nothing was done. Take a new screenshot before acting.";
const target = { type: "string", description: "What you act on, in a few words a person recognizes, such as \"Send button in Mail\". Shown on the approval." };
const point = (what: string) => ({
  x: { type: "number", description: `${what}: pixels from the left of the latest screenshot` },
  y: { type: "number", description: `${what}: pixels from the top of the latest screenshot` },
});

/** The computer-use tools a bot gets when it may use this Mac (`mac`), or its sandbox (`sandbox`). */
export function computerTools(plan: CrewRunPlan, deps: ComputerToolsDeps, place: "mac" | "sandbox"): CrewTool[] {
  const bot = plan.speaker;
  const meta = (action: string, targetText?: string): ComputerActionMeta => ({ conversationId: plan.conversationId, botId: bot.id, botName: bot.name, action, ...(targetText ? { target: targetText } : {}) });
  const settle = deps.settleMs ?? SETTLE_MS;

  async function ready(): Promise<ComputerDriver> {
    const driver = deps.driver();
    const permissions = await driver.permissions();
    if (!permissions.supported) throw new Error(permissions.problem ?? "Computer use works on macOS and Linux (X11) only.");
    if (!permissionsReady(permissions)) {
      deps.blocked?.(bot.name, permissions.screen !== "granted" ? "Screen Recording isn't allowed for this app." : "Accessibility isn't allowed for this app.");
      throw new Error(permissions.problem ?? "Computer use needs Screen Recording and Accessibility for this app. Ask the user to allow them in the bot's Screen tab.");
    }
    return driver;
  }
  async function picture(driver: ComputerDriver, caption: string, signal: AbortSignal, displayId?: string): Promise<{ record: FrameRecord; unchanged: boolean; image: CrewToolResult["images"] }> {
    // Actions look again at the display the bot last saw; a screenshot may name another.
    const display = displayId ?? (await deps.frames.latest(plan.conversationId))?.display?.id ?? deps.displayFor?.(bot.id);
    const frame = await driver.capture(MODEL_FRAME_WIDTH, "jpeg", signal, display);
    // The user may have taken the screen while it was captured: that picture is theirs, never the bot's.
    if (deps.control.isTaken) throw new Error("The user took control of the screen. Wait until they hand it back, then look again.");
    const saved = await deps.frames.add(plan.conversationId, bot.id, frame, caption);
    if (!saved.unchanged) deps.framed(saved.record);
    return { ...saved, image: [{ data: frame.data.toString("base64"), mimeType: frame.mimeType }] };
  }
  /** Converts picture pixels to screen points, from the latest frame the bot saw. */
  async function toScreen(driver: ComputerDriver, x: number, y: number): Promise<Point> {
    const latest = await deps.frames.latest(plan.conversationId);
    if (!latest) throw new Error("Take a screenshot first; coordinates are pixels of the latest screenshot.");
    if (x < 0 || y < 0 || x > latest.width || y > latest.height) throw new Error(`That point is outside the latest screenshot (${latest.width}×${latest.height}).`);
    const display = latest.display ?? displaysOf(driver).find((entry) => entry.primary)!;
    return { x: Math.round(display.x + x * display.width / latest.width), y: Math.round(display.y + y * display.height / latest.height) };
  }
  /** Runs one input action under the screen lease, then shows the model what changed. */
  function act(name: string, label: string, description: string, properties: Record<string, unknown>, required: string[],
    perform: (driver: ComputerDriver, args: Record<string, unknown>, signal: AbortSignal) => Promise<string>, targetOf: (args: Record<string, unknown>) => string | undefined = (args) => optionalTarget(args.target)): CrewTool {
    return {
      name, description, parameters: { type: "object", properties, required, additionalProperties: false },
      async run(args, { signal }) {
        const driver = await ready();
        const done = await (deps.control.run(meta(label, targetOf(args)), signal, async (active) => {
          const summary = await perform(driver, args, active);
          await pause(settle, active);
          const after = await picture(driver, `${label}${targetOf(args) ? ` · ${targetOf(args)}` : ""}`, active);
          return after.unchanged ? { text: `${summary} The screen looks the same as in ${after.record.id}.` }
            : { text: `${summary} Screenshot ${after.record.id} (${after.record.width}×${after.record.height}) shows the screen now.`, images: after.image };
        }));
        return "paused" in done ? PAUSED : done.ok;
      },
    };
  }

  if (place === "sandbox") {
    const desktopTools = deps.desktop ? computerTools(plan, { ...deps, driver: deps.desktop.driver, control: deps.desktop.control, screenName: "your private desktop", desktop: undefined, pointed: undefined }, "mac") : [];
    return [...desktopTools, {
      name: "sandbox_exec",
      description: "Run a shell command in your private Linux sandbox on this computer (Debian, user root). Its /work folder is your own folder; nothing else of the user's computer is visible. Use it for installs, builds and experiments that should not touch the user's Mac.",
      parameters: { type: "object", properties: { command: { type: "string", description: "A shell command (sh -lc)" }, timeout_seconds: { type: "number", description: "Up to 600; default 120" },
        background: { type: "boolean", description: "Start it and return at once with a job id (for servers and long builds)" } }, required: ["command"], additionalProperties: false },
      async run(args, { signal }) {
        const command = text(args.command, "a command", 8000);
        if (args.background === true) {
          const job = `job-${Date.now().toString(36)}`;
          // The job writes its output and, when it ends, its exit code into the bot's folder.
          const result = await deps.sandboxes.run(bot.id, `mkdir -p /work/.jobs && (sh -lc ${quote(command)} > /work/.jobs/${job}.log 2>&1; echo $? > /work/.jobs/${job}.code) > /dev/null 2>&1 &`, 15_000, signal);
          if (result.code !== 0) throw new Error(result.output || "The job did not start.");
          return `Started ${job} in the background. Check it with sandbox_exec_status.`;
        }
        const timeout = Math.min(600, Math.max(1, typeof args.timeout_seconds === "number" ? args.timeout_seconds : 120));
        const result = await deps.sandboxes.run(bot.id, command, timeout * 1000, signal);
        return `${result.output || "(no output)"}\n[exit code ${result.code}]`;
      },
    }, {
      name: "sandbox_copy",
      description: "Copy a file or folder between your own folder (the sandbox's /work) and the rest of your private sandbox, such as its desktop (~/Desktop). to_sandbox copies from your folder to a sandbox path; to_folder copies a sandbox path into your folder.",
      parameters: { type: "object", properties: {
        direction: { type: "string", enum: ["to_sandbox", "to_folder"] },
        from: { type: "string", description: "to_sandbox: a path inside your folder; to_folder: an absolute sandbox path or one under ~" },
        to: { type: "string", description: "to_sandbox: an absolute sandbox path or one under ~ (default ~/Desktop); to_folder: a path inside your folder (default its top)" },
      }, required: ["direction", "from"], additionalProperties: false },
      async run(args, { signal }) {
        const inFolder = (value: unknown, name: string) => {
          const path = typeof value === "string" ? value.trim().replace(/^\.\//, "") : "";
          if (!path || path.startsWith("/") || path.split("/").includes("..") || path.length > 1000) throw new Error(`${name} must be a path inside your folder, without "..".`);
          return `/work/${path}`;
        };
        const inSandbox = (value: unknown, name: string) => {
          const path = typeof value === "string" ? value.trim() : "";
          if (!/^(\/|~\/|~$)/.test(path) || path.length > 1000) throw new Error(`${name} must be an absolute sandbox path or one under ~.`);
          return path.startsWith("~") ? `"$HOME"${quote(path.slice(1))}` : quote(path);
        };
        const out = args.direction === "to_folder";
        if (!out && args.direction !== "to_sandbox") throw new Error("direction is to_sandbox or to_folder.");
        const from = out ? inSandbox(args.from, "from") : quote(inFolder(args.from, "from"));
        const to = out ? quote(args.to === undefined ? "/work/" : inFolder(args.to, "to")) : args.to === undefined ? `"$HOME"/Desktop/` : inSandbox(args.to, "to");
        const result = await deps.sandboxes.run(bot.id, `mkdir -p "$(dirname -- ${to})" && cp -R -- ${from} ${to}`, 60_000, signal);
        if (result.code !== 0) throw new Error(result.output.trim().slice(0, 400) || "The copy did not finish.");
        return `Copied ${String(args.from)} ${out ? "into your folder" : "into the sandbox"}${args.to === undefined ? "" : ` at ${String(args.to)}`}.`;
      },
    }, {
      name: "sandbox_exec_status", readOnly: true, approval: "never",
      description: "See a background sandbox job: whether it ended, its exit code and the end of its output.",
      parameters: { type: "object", properties: { job: { type: "string" } }, required: ["job"], additionalProperties: false },
      async run(args, { signal }) {
        const job = typeof args.job === "string" && /^job-[a-z0-9]{4,16}$/.test(args.job) ? args.job : null;
        if (!job) throw new Error("Give a job id from sandbox_exec, such as job-abc123.");
        const result = await deps.sandboxes.run(bot.id, `test -f /work/.jobs/${job}.log || { echo "No such job."; exit 3; }; if test -f /work/.jobs/${job}.code; then echo "Ended with exit code $(cat /work/.jobs/${job}.code)."; else echo "Still running."; fi; tail -c 6000 /work/.jobs/${job}.log`, 15_000, signal);
        return result.output;
      },
    }];
  }
  const screen = deps.screenName ?? "this Mac's screen";

  const button = (value: unknown): MouseButton => value === undefined ? "left" : value === "left" || value === "right" || value === "middle" ? value : (() => { throw new Error("button is left, right or middle."); })();
  return [
    {
      name: "computer_screenshot", readOnly: true,
      description: `See ${screen} now. Returns a picture; every other computer tool takes pixel coordinates from the latest one.`,
      parameters: { type: "object", properties: { display: { type: "string", description: "A display id, to look at another display (see the list in the answer)" } }, additionalProperties: false },
      async run(args, { signal }) {
        const driver = await ready();
        const displays = displaysOf(driver);
        const asked = typeof args.display === "string" && args.display ? args.display : deps.displayFor?.(bot.id);
        if (typeof args.display === "string" && args.display && !displays.some((entry) => entry.id === args.display)) throw new Error(`No display "${args.display}". Displays: ${displays.map((entry) => entry.id).join(", ")}.`);
        const done = await (deps.control.run(meta("Screenshot"), signal, (active) => picture(driver, "Screenshot", active, asked && displays.some((entry) => entry.id === asked) ? asked : undefined), true));
        if ("paused" in done) return PAUSED;
        const { record, unchanged, image } = done.ok;
        const others = displays.length > 1 ? ` Displays: ${displays.map((entry) => `${entry.id} ${entry.name}${entry.id === record.display?.id ? " (this one)" : ""}`).join(", ")}.` : "";
        return { text: `Screenshot ${record.id} (${record.width}×${record.height} pixels).${unchanged ? " Nothing changed since the last one." : ""}${others}`, images: image };
      },
    },
    {
      name: "computer_displays", readOnly: true, approval: "never",
      description: `List the displays of ${screen}: ids, names, sizes in points and which is the main one.`,
      parameters: { type: "object", properties: {}, additionalProperties: false },
      async run() {
        const driver = await ready();
        return displaysOf(driver).map((entry) => `${entry.id}: ${entry.name}, ${entry.width}×${entry.height} points at ${entry.x},${entry.y}${entry.primary ? " (main)" : ""}`).join("\n");
      },
    },
    act("computer_click", "Click", "Click a point of the screen. Double-click with clicks: 2.",
      { ...point("Where to click"), button: { type: "string", enum: ["left", "right", "middle"] }, clicks: { type: "number", description: "1 to 3; default 1" }, target }, ["x", "y", "target"],
      async (driver, args, signal) => {
        const at = await toScreen(driver, number(args.x, "x"), number(args.y, "y"));
        const count = Math.min(3, Math.max(1, Math.round(typeof args.clicks === "number" ? args.clicks : 1)));
        deps.pointed?.(at, bot.name);
        await driver.click(at, button(args.button), count, signal);
        return `Clicked ${optionalTarget(args.target) ?? "the screen"}.`;
      }),
    act("computer_move", "Move", "Move the pointer without clicking, to hover over something.", { ...point("Where to move"), target }, ["x", "y"],
      async (driver, args, signal) => { const to = await toScreen(driver, number(args.x, "x"), number(args.y, "y")); deps.pointed?.(to, bot.name); await driver.move(to, signal); return "Moved the pointer."; }),
    act("computer_drag", "Drag", "Press at one point, drag to another and release.",
      { from_x: { type: "number" }, from_y: { type: "number" }, to_x: { type: "number" }, to_y: { type: "number" }, target }, ["from_x", "from_y", "to_x", "to_y", "target"],
      async (driver, args, signal) => {
        await driver.drag(await toScreen(driver, number(args.from_x, "from_x"), number(args.from_y, "from_y")), await toScreen(driver, number(args.to_x, "to_x"), number(args.to_y, "to_y")), signal);
        return `Dragged ${optionalTarget(args.target) ?? ""}.`.replace(" .", ".");
      }),
    act("computer_scroll", "Scroll", "Scroll at a point. Positive dy scrolls down, positive dx scrolls right, in pixels.",
      { ...point("Where to scroll"), dx: { type: "number" }, dy: { type: "number" }, target }, ["x", "y"],
      async (driver, args, signal) => {
        const dx = Math.max(-5000, Math.min(5000, typeof args.dx === "number" ? args.dx : 0));
        const dy = Math.max(-5000, Math.min(5000, typeof args.dy === "number" ? args.dy : 0));
        await driver.scroll(await toScreen(driver, number(args.x, "x"), number(args.y, "y")), dx, dy, signal);
        return "Scrolled.";
      }),
    act("computer_type", "Type", "Type text into whatever has focus. Click the field first. Never type passwords: use request_hand_off.",
      { text: { type: "string" }, target }, ["text", "target"],
      async (driver, args, signal) => { await driver.type(text(args.text, "text", MAX_TEXT), signal); return `Typed ${String(args.text).length} characters.`; }),
    act("computer_key", "Press keys", "Press a key or a shortcut, such as \"return\", \"escape\", \"tab\", \"cmd+c\" or \"cmd+shift+t\".",
      { keys: { type: "string" }, target }, ["keys"],
      async (driver, args, signal) => { const keys = parseKeys(args.keys); await driver.key(keys, signal); return `Pressed ${String(args.keys)}.`; },
      (args) => optionalTarget(args.target) ?? optionalTarget(args.keys)),
    act("computer_open_app", "Open app", "Open (or bring forward) an app by name, such as \"Notes\" or \"Safari\".",
      { name: { type: "string" } }, ["name"],
      async (driver, args, signal) => {
        const name = text(args.name, "an app name", 80);
        if (!/^[\p{L}\p{N} ._&'()+-]+$/u.test(name)) throw new Error("Give just the app's name.");
        await driver.openApp(name, signal);
        return `Opened ${name}.`;
      }, (args) => optionalTarget(args.name)),
    act("computer_open_url", "Open page", "Open a web address in the default browser.",
      { url: { type: "string", description: "An http or https address" } }, ["url"],
      async (driver, args, signal) => {
        const url = new URL(text(args.url, "an address", 2000));
        if (url.protocol !== "https:" && url.protocol !== "http:") throw new Error("Only http and https addresses open.");
        await driver.openUrl(url.href, signal);
        return `Opened ${url.host}.`;
      }, (args) => optionalTarget(args.url)),
    {
      name: "computer_wait", readOnly: true, approval: "never",
      description: "Wait for the screen to settle (a page loading, an app starting), up to 30 seconds, then see it.",
      parameters: { type: "object", properties: { seconds: { type: "number" } }, required: ["seconds"], additionalProperties: false },
      async run(args, { signal }) {
        const seconds = Math.min(30, Math.max(0.5, typeof args.seconds === "number" ? args.seconds : 2));
        const driver = await ready();
        const done = await (deps.control.run(meta("Wait"), signal, async (active) => { await pause(seconds * 1000, active); return picture(driver, "After waiting", active); }, true));
        if ("paused" in done) return PAUSED;
        return { text: `Waited ${seconds} seconds. Screenshot ${done.ok.record.id}.`, images: done.ok.image };
      },
    },
    {
      name: "request_hand_off", approval: "never",
      description: "Ask the user to take the screen for something only they should do: sign in, enter a password or code, approve a payment, solve a check. Waits until they hand it back.",
      parameters: { type: "object", properties: {
        kind: { type: "string", enum: HAND_OFF_KINDS, description: "sign_in, check (a captcha or a human check), payment, approval or other" },
        reason: { type: "string", description: "What the user should do, in one sentence" },
      }, required: ["reason"], additionalProperties: false },
      async run(args, { signal }) {
        const reason = text(args.reason, "a reason", 300);
        const kind = typeof args.kind === "string" && (HAND_OFF_KINDS as readonly string[]).includes(args.kind) ? args.kind as HandOffKind : "other";
        const answer = await (deps.control.handOff({ conversationId: plan.conversationId, botId: bot.id, botName: bot.name, reason, kind }, signal));
        const note = answer.note ? ` Their note: ${answer.note}` : "";
        if (answer.expired) return `The user did not answer within ${HAND_OFF_MINUTES} minutes. Continue another way or ask them in your reply.`;
        return answer.done ? `The user did it and handed the screen back.${note} Take a new screenshot before continuing.` : `The user skipped this.${note} Continue another way or ask them in your reply.`;
      },
    },
  ];
}

/** Shows the bot a frame the user pointed at (point and ask). Offered to every bot: frames are the chat's own. */
export function frameViewer(plan: CrewRunPlan, frames: FrameStore): CrewTool {
  return {
    name: "computer_view_frame", readOnly: true, approval: "never",
    description: "See a saved picture of the screen from this chat, by its id (such as one the user pointed at).",
    parameters: { type: "object", properties: { frame_id: { type: "string" } }, required: ["frame_id"], additionalProperties: false },
    async run(args) {
      const record = typeof args.frame_id === "string" ? await frames.find(plan.conversationId, args.frame_id) : null;
      if (!record) throw new Error("No such picture in this chat.");
      return { text: `${record.caption} (${record.id}, ${record.width}×${record.height}).`, images: [{ data: (await frames.read(record)).toString("base64"), mimeType: record.mimeType }] };
    },
  };
}
