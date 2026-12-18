import { useEffect, useState } from "react";
import type { ActivityApi, TurnChanges } from "../../../../crew-chat-activity-types.js";
import type { ChatApi } from "../../../../crew-chat-types.js";
import type { CrewChat, Turn } from "../../../../shared.js";
import { crewFeature } from "../../view.js";
import { restorable, resultLine, turnWroteFiles } from "./put-back.js";

const activity = crewFeature<ActivityApi>("chat");
const chatApi = crewFeature<ChatApi>("chat");
const BUSY = "Wait for the chat to finish.";

type Phase = { kind: "idle" } | { kind: "confirm"; redo: boolean } | { kind: "working"; words: string } | { kind: "done"; line: string };

/**
 * Under a finished turn that changed files: "Put files back" (as they were before the turn, with
 * Undo) and "Redo this step" (put back, then answer the message again). Nothing while the chat works.
 */
export function PutBack({ chat, conversationId, turn, working, report }: {
  chat: CrewChat; conversationId: string; turn: Turn; working: boolean; report?(problem: string): void;
}) {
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
    setPhase({ kind: "working", words: "Putting files back…" });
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
    setPhase({ kind: "working", words: "Bringing files back…" });
    try {
      const result = await activity.redoChanges(conversationId, turn.id);
      setChanges(await activity.turnChanges(conversationId, turn.id));
      setPhase({ kind: "done", line: resultLine(result, true) });
    } catch (error) {
      setPhase({ kind: "idle" });
      report?.((error as Error).message);
    }
  }

  const files = `${count} ${count === 1 ? "file" : "files"}`;
  return <div className="crew-putback">
    {phase.kind === "working" ? <p className="crew-end-note" role="status">{phase.words}</p>
      : phase.kind === "confirm" ? <div className="crew-putback-ask" role="group" aria-label={phase.redo ? "Redo this step" : "Put files back"}>
        <p>{phase.redo ? "Put the files this turn changed back as they were, then answer again?" : "Put the files this turn changed back as they were? Undo brings them back."}</p>
        {changes.commands.length > 0 && <p className="crew-end-note">Commands it ran can't be undone.</p>}
        <div className="crew-end-actions">
          <button type="button" className="crew-end-button" disabled={working} onClick={() => void run(phase.redo)}>{phase.redo ? "Redo" : "Put back"}</button>
          <button type="button" className="crew-quiet" onClick={() => setPhase({ kind: "idle" })}>Cancel</button>
        </div>
      </div>
      : putBack ? <div className="crew-end-actions">
        <span className="crew-end-note" role="status">{phase.kind === "done" ? phase.line : "Files put back."}</span>
        <button type="button" className="crew-quiet" disabled={working} title={working ? BUSY : undefined} onClick={() => void undo()}>Undo</button>
      </div>
      : <div className="crew-end-actions">
        {phase.kind === "done" && <span className="crew-end-note" role="status">{phase.line}</span>}
        <button type="button" className="crew-quiet" disabled={working} title={working ? BUSY : `Changed ${files}`} onClick={() => setPhase({ kind: "confirm", redo: false })}>Put files back</button>
        <button type="button" className="crew-quiet" disabled={working} title={working ? BUSY : undefined} onClick={() => setPhase({ kind: "confirm", redo: true })}>Redo this step</button>
      </div>}
  </div>;
}
