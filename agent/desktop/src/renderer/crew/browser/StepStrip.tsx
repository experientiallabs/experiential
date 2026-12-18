import { Check, Globe, LoaderCircle, X } from "lucide-react";
import type { Turn } from "../../../shared.js";
import { turnView, type ToolView } from "../../events.js";
import { t, useT } from "../locales/use-locale.js";
import { browserOverlay, stepIdsIn, useStepUrl } from "./state.js";

/** Every browser tool the strip folds into one card per turn. */
export const BROWSER_TOOLS = ["browser_status", "browser_open", "browser_navigate", "browser_snapshot", "browser_read", "browser_screenshot", "browser_click", "browser_fill",
  "browser_type", "browser_press", "browser_select", "browser_check", "browser_hover", "browser_drag", "browser_scroll", "browser_upload", "browser_wait", "browser_dialog",
  "browser_tabs", "browser_close", "browser_restart", "browser_eval", "browser_request_sign_in", "browser_view_picture"] as const;

/** Each tool's step key: `<key>` alone, `<key>.with` with its subject. */
const stepKeys: Record<string, string> = {
  browser_status: "browser.step.status", browser_open: "browser.step.open", browser_navigate: "browser.step.navigate", browser_snapshot: "browser.step.snapshot", browser_read: "browser.step.read",
  browser_screenshot: "browser.step.screenshot", browser_click: "browser.step.click", browser_fill: "browser.step.fill", browser_type: "browser.step.type", browser_press: "browser.step.press", browser_select: "browser.step.select",
  browser_check: "browser.step.check", browser_hover: "browser.step.hover", browser_drag: "browser.step.drag", browser_scroll: "browser.step.scroll", browser_upload: "browser.step.upload", browser_wait: "browser.step.wait",
  browser_tabs: "browser.step.tabs", browser_close: "browser.step.close", browser_restart: "browser.step.restart", browser_eval: "browser.step.eval",
  browser_request_sign_in: "browser.step.signIn", browser_view_picture: "browser.step.viewPicture",
};

/** A plain step label: "Clicked Search button", "Opened example.com". */
export function browserStepLabel(tool: ToolView): string {
  const args = tool.args;
  if (tool.name === "browser_navigate" && typeof args.action === "string") return args.action === "back" ? t("browser.step.back") : args.action === "forward" ? t("browser.step.forward") : t("browser.step.reload");
  if (tool.name === "browser_check" && args.checked === false) return typeof args.target === "string" ? t("browser.step.uncheck.with", { subject: args.target }) : t("browser.step.uncheck");
  if (tool.name === "browser_dialog") return args.accept ? t("browser.step.dialogAccepted") : t("browser.step.dialogDismissed");
  const key = stepKeys[tool.name];
  const url = typeof args.url === "string" ? URL.parse(/^https?:/.test(args.url) ? args.url : `https://${args.url}`)?.host ?? args.url : undefined;
  const subject = typeof args.target === "string" ? args.target : tool.name === "browser_press" ? args.key
    : tool.name === "browser_request_sign_in" ? args.reason : url;
  if (!key) return typeof subject === "string" && subject ? `${tool.name} ${subject}` : tool.name;
  return typeof subject === "string" && subject ? t(`${key}.with`, { subject }) : t(key);
}

function Step({ conversationId, tool, running }: { conversationId: string; tool: ToolView; running: boolean }) {
  const t = useT();
  const frameId = stepIdsIn(tool.output).at(-1) ?? null;
  const url = useStepUrl(conversationId, frameId);
  const label = browserStepLabel(tool);
  return <li className="screen-step" data-error={tool.error || undefined}>
    {frameId ? <button type="button" className="screen-step-thumb" aria-label={t("browser.step.openPicture", { label })} onClick={() => browserOverlay.open({ kind: "steps", conversationId, frameId })}>
      {url ? <img src={url} alt="" /> : null}
    </button> : <span className="screen-step-thumb" aria-hidden><Globe size={14} /></span>}
    <span className="min-w-0 flex-1">
      <span className="block truncate text-[12px]" title={label}>{label}</span>
      {tool.error ? <span className="block truncate text-[11px] text-danger" title={tool.output}>{tool.output || t("browser.step.failed")}</span>
        : tool.done && tool.output?.startsWith("The user took the browser") ? <span className="block truncate text-[11px] text-muted">{t("browser.step.paused")}</span> : null}
    </span>
    {tool.error ? <X size={13} className="text-danger" aria-label={t("browser.step.failed")} /> : tool.done ? <Check size={13} className="text-muted" aria-label={t("browser.step.done")} />
      : <LoaderCircle size={13} className={running ? "animate-spin text-muted" : "text-muted"} aria-label={running ? t("browser.step.working") : t("browser.step.stopped")} />}
  </li>;
}

/** The browser steps of one turn as one card, each with its picture. Drawn at the turn's first browser tool. */
export function StepStrip({ toolId, turn, running, conversationId }: { toolId: string; turn: Turn; running: boolean; conversationId: string | null }) {
  const t = useT();
  const steps = turnView(turn.events).tools.filter(([, tool]) => (BROWSER_TOOLS as readonly string[]).includes(tool.name));
  if (!conversationId || steps[0]?.[0] !== toolId) return null;
  return <section className="screen-steps" aria-label={t("browser.overlay.steps")}>
    <ol>{steps.map(([id, tool]) => <Step key={id} conversationId={conversationId} tool={tool} running={running} />)}</ol>
  </section>;
}
