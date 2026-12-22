import { useId, useState, type ReactNode } from "react";
import { ChevronDown } from "lucide-react";
import { BrandMark } from "../components/BrandMark.js";
import { Button } from "./Button.js";
import { Menu, useMenu } from "./Menu.js";
import { useUiText } from "./text.js";

export type ApprovalDecision = "deny" | "allow-once" | "allow-turn" | "allow-chat" | "allow-always";

/**
 * The one approval card for every kind of request: a local tool, a connector, the computer, voice or
 * the browser. Our mark, a human title ("Click Send in Mail", never a tool id), one plain line naming
 * who asks for what, and the target on its own line (a command or path in mono, otherwise plain).
 * No monogram, no inner hairline, no nested box. Escape declines.
 *
 * Actions: Details, Decline, Allow once and the primary "Allow for this chat"; when `alwaysLabel` is
 * given, the primary gets a menu half with that always-allow choice; `turnLabel` adds the choice that
 * allows this tool for the rest of the turn ("Allow for this request") to the same menu. `onCancel`
 * adds a quiet action that stops the turn that asked.
 */
export function ApprovalCard({ title, summary, notes, target, targetIsCode = false, position, details, alwaysLabel, turnLabel, cancelLabel, onCancel, onceOnly = false, answers, deciding = false, problem, mark, onDecide }: {
  title: string; summary: string;
  /** Muted lines under the summary (why this request always asks, a server's own read-only claim). */
  notes?: readonly string[];
  /** A sensitive request: Allow once is the only way to allow it (no Allow for this chat, no Always). */
  onceOnly?: boolean;
  /** A destructive request's own two answers ("Keep", "Delete"): the allow button turns danger. Implies `onceOnly`. */
  answers?: { decline: string; allow: string };
  target?: string; targetIsCode?: boolean; position?: { index: number; count: number };
  details?: ReactNode; alwaysLabel?: string; turnLabel?: string; cancelLabel?: string; onCancel?(): void; deciding?: boolean; problem?: string; mark?: ReactNode; onDecide(decision: ApprovalDecision): void;
}) {
  const words = useUiText();
  const [open, setOpen] = useState(false);
  const menu = useMenu();
  const detailsId = useId();
  const lineId = useId();
  const more = [...turnLabel ? [{ id: "turn", label: turnLabel, run: () => onDecide("allow-turn") }] : [],
    ...alwaysLabel ? [{ id: "always", label: alwaysLabel, run: () => onDecide("allow-always") }] : []];
  return <section className="ui-approval" aria-label={title} aria-describedby={lineId}
    onKeyDown={(event) => {
      if (event.key !== "Escape" || event.defaultPrevented || deciding) return;
      event.preventDefault();
      event.stopPropagation();
      onDecide("deny");
    }}>
    <div className="ui-approval-head">
      <span className="ui-approval-mark" aria-hidden="true">{mark ?? <BrandMark className="h-4 w-4" />}</span>
      <h2>{title}</h2>
      {position && position.count > 1 && <span className="ui-approval-position">{words.position(position.index, position.count)}</span>}
    </div>
    <p id={lineId} className="ui-approval-line">{summary}</p>
    {notes?.map((note) => <p key={note} className="ui-approval-note">{note}</p>)}
    {target && <p className="ui-approval-target" data-code={targetIsCode || undefined} title={target}>{target}</p>}
    {details && <div id={detailsId} className="ui-approval-details" hidden={!open}>{open && details}</div>}
    <div className="ui-approval-actions">
      {details && <Button variant="ghost" size="sm" aria-expanded={open} aria-controls={detailsId} onClick={() => setOpen(!open)}
        className="ui-approval-toggle">{words.details} <ChevronDown size={14} aria-hidden="true" data-open={open || undefined} /></Button>}
      {onCancel && cancelLabel && <Button variant="ghost" size="sm" disabled={deciding} onClick={onCancel}>{cancelLabel}</Button>}
      <span className="ui-approval-spacer" />
      <Button size="sm" disabled={deciding} onClick={() => onDecide("deny")}>{answers?.decline ?? words.decline}</Button>
      <Button size="sm" variant={answers ? "danger" : onceOnly ? "primary" : "secondary"} disabled={deciding} onClick={() => onDecide("allow-once")}>{answers?.allow ?? words.allowOnce}</Button>
      {!onceOnly && !answers && <span className="ui-split" data-split={more.length ? "" : undefined}>
        <Button size="sm" variant="primary" disabled={deciding} onClick={() => onDecide("allow-chat")}>{words.allowForChat}</Button>
        {more.length > 0 && <Button size="sm" variant="primary" disabled={deciding} aria-label={words.moreWaysToAllow} aria-haspopup="menu" aria-expanded={menu.anchor !== null}
          className="ui-split-toggle" onClick={(event) => menu.toggle(event.currentTarget)}><ChevronDown size={14} aria-hidden="true" /></Button>}
      </span>}
    </div>
    {menu.anchor && more.length > 0 && !onceOnly && !answers && <Menu label={words.allowForChat} anchor={menu.anchor} close={menu.close} side="above" align="end" entries={more} />}
    {problem && <p role="alert" className="ui-approval-problem">{problem}</p>}
  </section>;
}
