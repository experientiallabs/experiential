import { useEffect, useState } from "react";
import { Redo2, RotateCcw, Undo2 } from "lucide-react";
import type { ActivityApi, TurnChanges } from "../../../../crew-chat-activity-types.js";
import type { ChatApi } from "../../../../crew-chat-types.js";
import type { CrewChat, Turn } from "../../../../shared.js";
import { crewFeature } from "../../view.js";
import { restorable, resultLine, turnWroteFiles } from "./put-back.js";
import { useT } from "../../locales/use-locale.js";
import { Button } from "../../../ui/index.js";

const activity = crewFeature<ActivityApi>("chat");
const chatApi = crewFeature<ChatApi>("chat");

type Phase = { kind: "idle" } | { kind: "confirm"; redo: boolean } | { kind: "working"; words: string } | { kind: "done"; line: string };

/**
 * A finished turn that changed files: "Put files back" (as they were before the turn, with Undo) and
 * "Redo this step" (put back, then answer the message again), as the first items of the reply's one
 * action row. They show with the rest of the row on hover or focus; "Put files back" stays visible on
 * the latest turn that changed files (`pinned`). Nothing while the chat works.
 */
export function PutBack({ chat, conversationId, turn, working, pinned, report }: {
  chat: CrewChat; conversationId: string; turn: Turn; working: boolean; pinned: boolean; report?(problem: string): void;
}) {
  const t = useT();
  const BUSY = t("chatui.putback.busy");
  const [changes, setChanges] = useState<TurnChanges | null>(null);
  const [phase, setPhase] = useState<Phase>({ kind: "idle" });
  const wrote = turnWroteFiles(turn);
  useEffect(() => {
    if (!wrote || working) return;
    let current = true;
    void activity.turnChanges(conversationId, turn.id).then((next) => { if (current) setChanges(next); }, () => {});
    return () => { current = false; };
  }, [wrote, working, conversationId, turn.id]);
  if (!wrote || !changes || working && phase.kind !== "done") return null;
  const putBack = changes.state === "put-back";
  const count = restorable(changes);
  if (!putBack && count === 0) return null;

  async function run(redo: boolean) {
    setPhase({ kind: "working", words: t("chatui.putback.putting") });
    try {
      const result = await activity.putBack(conversationId, turn.id);
      setChanges(await activity.turnChanges(conversationId, turn.id));
      if (redo) {
        await chatApi.regenerate(chat, turn.id);
        setPhase({ kind: "idle" });
      } else setPhase({ kind: "done", line: resultLine(result, false) });
    } catch (error) {
      setPhase({ kind: "idle" });
      report?.((error as Error).message);
    }
  }
  async function undo() {
    setPhase({ kind: "working", words: t("chatui.putback.bringing") });
    try {
      const result = await activity.redoChanges(conversationId, turn.id);
      setChanges(await activity.turnChanges(conversationId, turn.id));
      setPhase({ kind: "done", line: resultLine(result, true) });
    } catch (error) {
      setPhase({ kind: "idle" });
      report?.((error as Error).message);
    }
  }

  return <div className="crew-putback">
    {phase.kind === "working" ? <p className="crew-end-note" role="status">{phase.words}</p>
      : phase.kind === "confirm" ? <div className="crew-putback-ask" role="group" aria-label={phase.redo ? t("chatui.putback.redoStep") : t("chatui.putback.putFilesBack")}>
        <p>{phase.redo ? t("chatui.putback.askRedo") : t("chatui.putback.ask")}</p>
        {changes.commands.length > 0 && <p className="crew-end-note">{t("chatui.putback.commands")}</p>}
        <div className="crew-end-actions">
          <Button size="sm" disabled={working} onClick={() => void run(phase.redo)}>{phase.redo ? t("chatui.putback.redo") : t("chatui.putback.putBack")}</Button>
          <Button variant="ghost" size="sm" onClick={() => setPhase({ kind: "idle" })}>{t("common.cancel")}</Button>
        </div>
      </div>
      : putBack ? <div className="crew-end-actions">
        <span className="crew-end-note" role="status">{phase.kind === "done" ? phase.line : t("chatui.putback.done")}</span>
        <Button variant="ghost" size="sm" className="crew-turn-action" icon={<Redo2 size={14} />} disabled={working} title={working ? BUSY : undefined} onClick={() => void undo()}>{t("chatui.putback.undo")}</Button>
      </div>
      // Quiet per-turn actions in the message's action row: on hover or focus, Put files back pinned on the latest turn that changed files (see ending.css).
      : <div className="crew-end-actions crew-turn-actions">
        {phase.kind === "done" && <span className="crew-end-note" role="status">{phase.line}</span>}
        <Button variant="ghost" size="sm" className="crew-turn-action" data-pinned={pinned || undefined} icon={<Undo2 size={14} />} disabled={working} title={working ? BUSY : t("chatui.putback.changed", { count })}
          onClick={() => setPhase({ kind: "confirm", redo: false })}>{t("chatui.putback.putFilesBack")}</Button>
        <Button variant="ghost" size="sm" className="crew-turn-action" icon={<RotateCcw size={14} />} disabled={working} title={working ? BUSY : undefined}
          onClick={() => setPhase({ kind: "confirm", redo: true })}>{t("chatui.putback.redoStep")}</Button>
      </div>}
  </div>;
}
