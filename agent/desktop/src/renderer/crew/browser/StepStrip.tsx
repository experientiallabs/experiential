import { Check, Globe, LoaderCircle, X } from "lucide-react";
import type { Turn } from "../../../shared.js";
import { turnView, type ToolView } from "../../events.js";
import { browserOverlay, stepIdsIn, useStepUrl } from "./state.js";

/** Every browser tool the strip folds into one card per turn. */
export const BROWSER_TOOLS = ["browser_status", "browser_open", "browser_navigate", "browser_snapshot", "browser_read", "browser_screenshot", "browser_click", "browser_fill",
  "browser_type", "browser_press", "browser_select", "browser_check", "browser_hover", "browser_drag", "browser_scroll", "browser_upload", "browser_wait", "browser_dialog",
  "browser_tabs", "browser_close", "browser_restart", "browser_eval", "browser_request_sign_in", "browser_view_picture"] as const;

const verbs: Record<string, string> = {
  browser_status: "Checked the browser", browser_open: "Opened", browser_navigate: "Went to", browser_snapshot: "Read the page outline", browser_read: "Read the page",
  browser_screenshot: "Looked at the page", browser_click: "Clicked", browser_fill: "Filled", browser_type: "Typed into", browser_press: "Pressed", browser_select: "Chose in",
  browser_check: "Checked", browser_hover: "Pointed at", browser_drag: "Dragged", browser_scroll: "Scrolled", browser_upload: "Uploaded files to", browser_wait: "Waited",
  browser_dialog: "Answered a dialog", browser_tabs: "Managed tabs", browser_close: "Closed", browser_restart: "Restarted the browser", browser_eval: "Ran a script",
  browser_request_sign_in: "Asked you", browser_view_picture: "Looked at your picture",
};

/** A plain step label: "Clicked Search button", "Opened example.com". */
export function browserStepLabel(tool: ToolView): string {
  const verb = verbs[tool.name] ?? tool.name;
  const args = tool.args;
  if (tool.name === "browser_navigate" && typeof args.action === "string") return args.action === "back" ? "Went back" : args.action === "forward" ? "Went forward" : "Reloaded the page";
  if (tool.name === "browser_check" && args.checked === false) return `Unchecked${typeof args.target === "string" ? ` ${args.target}` : ""}`;
  if (tool.name === "browser_dialog") return args.accept ? "Accepted a dialog" : "Dismissed a dialog";
  const url = typeof args.url === "string" ? URL.parse(/^https?:/.test(args.url) ? args.url : `https://${args.url}`)?.host ?? args.url : undefined;
  const subject = typeof args.target === "string" ? args.target : tool.name === "browser_press" ? args.key
    : tool.name === "browser_request_sign_in" ? args.reason : url;
  if (typeof subject !== "string" || !subject) return verb;
  return tool.name === "browser_request_sign_in" ? `${verb}: ${subject}` : `${verb} ${subject}`;
}

function Step({ conversationId, tool, running }: { conversationId: string; tool: ToolView; running: boolean }) {
  const frameId = stepIdsIn(tool.output).at(-1) ?? null;
  const url = useStepUrl(conversationId, frameId);
  const label = browserStepLabel(tool);
  return <li className="screen-step" data-error={tool.error || undefined}>
    {frameId ? <button type="button" className="screen-step-thumb" aria-label={`Open picture: ${label}`} onClick={() => browserOverlay.open({ kind: "steps", conversationId, frameId })}>
      {url ? <img src={url} alt="" /> : null}
    </button> : <span className="screen-step-thumb" aria-hidden><Globe size={14} /></span>}
    <span className="min-w-0 flex-1">
      <span className="block truncate text-[12px]" title={label}>{label}</span>
      {tool.error ? <span className="block truncate text-[11px] text-danger" title={tool.output}>{tool.output || "Failed"}</span>
        : tool.done && tool.output?.startsWith("The user took the browser") ? <span className="block truncate text-[11px] text-muted">Paused while you had the browser; nothing was done</span> : null}
    </span>
    {tool.error ? <X size={13} className="text-danger" aria-label="Failed" /> : tool.done ? <Check size={13} className="text-muted" aria-label="Done" />
      : <LoaderCircle size={13} className={running ? "animate-spin text-muted" : "text-muted"} aria-label={running ? "Working" : "Stopped"} />}
  </li>;
}

/** The browser steps of one turn as one card, each with its picture. Drawn at the turn's first browser tool. */
export function StepStrip({ toolId, turn, running, conversationId }: { toolId: string; turn: Turn; running: boolean; conversationId: string | null }) {
  const steps = turnView(turn.events).tools.filter(([, tool]) => (BROWSER_TOOLS as readonly string[]).includes(tool.name));
  if (!conversationId || steps[0]?.[0] !== toolId) return null;
  return <section className="screen-steps" aria-label="Browser steps">
    <ol>{steps.map(([id, tool]) => <Step key={id} conversationId={conversationId} tool={tool} running={running} />)}</ol>
  </section>;
}
