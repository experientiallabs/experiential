import { useEffect, useId, useRef, useState, type KeyboardEvent } from "react";
import { ChevronDown } from "lucide-react";
import { toolDisplayName, toolRequestAction } from "../../connector-writes.js";
import type { ToolApproval, ToolDecision, ConnectorStatus } from "../../shared.js";
import githubMark from "../assets/github.svg";
import slackMark from "../assets/slack.svg";
import { connectorLogos } from "../assets/connectors/index.js";
import { BrandMark } from "./BrandMark.js";

const marks: Record<string, string> = { ...connectorLogos, github: githubMark, slack: slackMark };

/** Whether a connector ships its own logo; rows without one show no tile at all. */
export function hasConnectorMark(id: string): boolean { return id in marks; }

/** A connector's bundled logo. Custom connectors, which have none, get a neutral monogram tile. */
export function ConnectorMark({ id, name, className = "" }: { id: string; name: string; className?: string }) {
  const icon = marks[id];
  if (icon) return <span className={"connector-mark " + className}><img className={id} src={icon} alt="" /></span>;
  const letters = name.replace(/[^\p{L}\p{N} ]/gu, "").split(" ").filter(Boolean).slice(0, 2).map(word => word[0]!.toUpperCase()).join("") || "?";
  return <span className={"connector-mark monogram " + className} aria-hidden="true">{letters}</span>;
}

export function useConnectors() {
  const [rows, setRows] = useState<ConnectorStatus[]>([]);
  const [problem, setProblem] = useState("");
  const [reviews, setReviews] = useState<ToolApproval[]>([]);
  useEffect(() => {
    let statusVersion = 0, reviewVersion = 0;
    function readStatus() {
      const v = ++statusVersion;
      void window.desktop.connectors().then(result => { if (v === statusVersion) { setRows(result); setProblem(""); } },
        (error: Error) => { if (v === statusVersion) { setRows([]); setProblem(error.message); } });
    }
    function readReview() {
      const v = ++reviewVersion;
      void window.desktop.toolReviews().then(result => { if (v === reviewVersion) setReviews(result); },
        (error: Error) => { if (v === reviewVersion) setProblem(error.message); });
    }
    const stop = window.desktop.onEvent(event => {
      if (event.type === "connectors-changed") readStatus();
      if (event.type === "tool-review") readReview();
    });
    readStatus(); readReview();
    return () => { statusVersion++; reviewVersion++; stop(); };
  }, []);
  // Each conversation answers its own requests in order, so its first waiting request is the one to show.
  const reviewFor = (conversationId: string | null | undefined) => reviews.find(entry => entry.conversationId === conversationId) ?? null;
  return { rows, problem, reviews, review: reviews[0] ?? null, reviewFor };
}

function AllowToolButton({ disabled, decide, always, sensitive }: { disabled: boolean; decide: (decision: ToolDecision) => void; always?: ToolApproval["alwaysAllow"]; sensitive?: ToolApproval["sensitive"] }) {
  const menuId = useId();
  const toggle = useRef<HTMLButtonElement>(null);
  const menu = useRef<HTMLDivElement>(null);

  function navigate(event: KeyboardEvent<HTMLDivElement>) {
    const popup = menu.current;
    if (!popup) return;
    const open = popup.matches(":popover-open");
    if (event.key === "Escape" && open) {
      event.preventDefault();
      event.stopPropagation();
      popup.hidePopover();
      toggle.current?.focus();
      return;
    }
    if (!open && (event.target !== toggle.current || !["ArrowDown", "ArrowUp"].includes(event.key))) return;
    const items = Array.from(popup.querySelectorAll("button"));
    const current = items.indexOf(document.activeElement as HTMLButtonElement);
    let next: number;
    switch (event.key) {
      case "ArrowDown": next = (current + 1) % items.length; break;
      case "ArrowUp": next = current <= 0 ? items.length - 1 : current - 1; break;
      case "Home": next = 0; break;
      case "End": next = items.length - 1; break;
      default: return;
    }
    event.preventDefault();
    if (!open) toggle.current?.click();
    items[next]?.focus();
  }

  // Sending something out or writing outside the chat's folder is asked every time.
  if (sensitive) return <button type="button" className="button primary" disabled={disabled} onClick={() => decide("allow-once")}>Allow once</button>;
  return <div className="tool-allow-split" onKeyDown={navigate} onBlur={event => {
    if (!event.currentTarget.contains(event.relatedTarget) && menu.current?.matches(":popover-open")) menu.current.hidePopover();
  }}>
    <button type="button" className="button primary" disabled={disabled} onClick={() => decide("allow-chat")}>Allow for this chat</button>
    <button type="button" className="button primary tool-allow-toggle" ref={toggle} disabled={disabled}
      aria-label="Approval options" title="Approval options" aria-haspopup="menu" popoverTarget={menuId}><ChevronDown aria-hidden size={13} /></button>
    <div ref={menu} id={menuId} popover="auto" className="tool-allow-menu" role="menu" aria-label="Approval options"
      onToggle={event => {
        const popup = event.currentTarget;
        if (event.newState === "open" && !popup.contains(document.activeElement)) popup.querySelector("button")?.focus({ preventScroll: true });
      }}>
      <button type="button" role="menuitem" tabIndex={-1} disabled={disabled} onClick={() => decide("allow-once")}>Allow once</button>
      <button type="button" role="menuitem" tabIndex={-1} disabled={disabled} onClick={() => decide("allow-chat")}>Allow for this chat</button>
      {always && <button type="button" role="menuitem" tabIndex={-1} disabled={disabled} title="Remembered until the server's settings change. Remove it in Settings, Connectors."
        onClick={() => decide("allow-always")}>{always === "bot" ? "Always allow for this bot" : "Always allow in this conversation"}</button>}
    </div>
  </div>;
}

/** The one argument a person needs to judge a local request: the command, file, address or query. */
export function requestTarget(args: Record<string, unknown> | undefined): string | null {
  for (const key of ["command", "path", "file_path", "url", "query", "pattern", "target"]) {
    const value = args?.[key];
    if (typeof value === "string" && value.trim()) return value.trim();
  }
  return null;
}

export function ToolReview({ review, focusComposer }: { review: ToolApproval; focusComposer: () => void }) {
  const [expanded, setExpanded] = useState(false);
  const [deciding, setDeciding] = useState(false);
  const [problem, setProblem] = useState("");
  const providerName = review.provider === "local" ? null : review.providerName ?? review.provider;
  // Crew features name what their action touches (a computer click names the button) in `target`.
  const target = review.provider === "local" || review.provider.startsWith("crew-") ? requestTarget(review.arguments) : null;
  async function decide(decision: ToolDecision) {
    if (deciding) return;
    setDeciding(true);
    setProblem("");
    focusComposer();
    try { await window.desktop.decideTool(review.id, decision); }
    catch (error) { setProblem((error as Error).message); setDeciding(false); }
  }
  return <section className="tool-review" aria-label="Tool approval" aria-describedby="tool-scope"
    onKeyDown={event => { if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); void decide("deny"); } }}>
    <div className="tool-review-bar">
      <div className="tool-review-heading">
        {providerName ? <span className="tool-review-mark" role="img" aria-label={providerName}><ConnectorMark id={review.provider} name={providerName} /></span>
          : <span className="tool-review-mark"><BrandMark /></span>}
        <div>
          <h2>{toolRequestAction(review)}</h2>
          <p id="tool-scope">exp-code wants to use <code title={review.tool}>{toolDisplayName(review.tool)}</code>. {review.sensitive === "outbound" ? "It sends or posts outside this computer, so it is asked each time." : review.sensitive === "outside-workspace" ? "It writes outside this chat's folder, so it is asked each time." : "Allow it once or for the rest of this chat."}</p>
        </div>
      </div>
      <div className="tool-review-actions">
        <button type="button" className="tool-review-details" aria-expanded={expanded} aria-controls="tool-request-arguments" onClick={() => setExpanded(!expanded)}>
          Details <ChevronDown aria-hidden size={13} />
        </button>
        <button type="button" className="button" disabled={deciding} onClick={() => void decide("deny")}>Decline</button>
        <AllowToolButton disabled={deciding} decide={decide} always={review.alwaysAllow} sensitive={review.sensitive} />
      </div>
    </div>
    {review.serverSaysReadOnly && review.sensitive === "outbound" && <p className="tool-review-hint">The server says this tool only reads. That is its own claim; mark the server read-only in Settings to stop asking.</p>}
    {target && <div className="tool-review-target" title={target}>{review.tool === "bash" && <span aria-hidden>$ </span>}{target}</div>}
    <div id="tool-request-arguments" hidden={!expanded}>
      {expanded && <>
        <p>{providerName ?? "exp-code"} · {review.account} · <code>{review.tool}</code></p>
        {review.provider === "local" && review.tool === "bash" && <p>Shell commands run with your user permissions.</p>}
        <pre>{JSON.stringify(review.arguments, null, 2)}</pre>
      </>}
    </div>
    {problem && <p role="alert">{problem}</p>}
  </section>;
}
