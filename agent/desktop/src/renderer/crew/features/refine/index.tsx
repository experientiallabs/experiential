/**
 * A skill review's turn ("Review this now" in the chat menu, or /refine) says how it went under it:
 * Reviewing… while it runs, then how many skill files changed, Nothing to change, or Couldn't review.
 */
import { Check, LoaderCircle, X } from "lucide-react";
import type { Turn } from "../../../../shared.js";
import { REFINE_START } from "../../composer/commands.js";
import { promptOf } from "../../chat/message-model.js";
import { turnDecorations } from "../../slots/turns.js";
import { useT } from "../../locales/use-locale.js";

const SKILL_PATH = /(^|[\\/])skills[\\/].+|(^|[\\/])SKILL\.md$/i;
const WRITES = new Set(["write", "edit", "multi_edit", "apply_patch"]);

/** The skill files a turn wrote or changed, each once. */
export function skillsChanged(turn: Pick<Turn, "events">): number {
  const failed = new Set(turn.events.flatMap((event) => event.type === "tool_end" && event.isError ? [event.id] : []));
  const paths = turn.events.flatMap((event) => {
    if (event.type !== "tool_start" || !WRITES.has(event.name) || failed.has(event.id)) return [];
    const path = event.args.path ?? event.args.file_path;
    return typeof path === "string" && SKILL_PATH.test(path) ? [path] : [];
  });
  return new Set(paths).size;
}

function RefineStatus({ turn, running }: { turn: Turn; running: boolean }) {
  const t = useT();
  if (!promptOf(turn).text.startsWith(REFINE_START)) return null;
  const end = turn.events.findLast((event) => event.type === "run_end");
  if (running || !end) return <p className="crew-refine" role="status"><LoaderCircle size={13} className="animate-spin" aria-hidden="true" />{t("chatActions.refineReviewing")}</p>;
  if (end.type === "run_end" && end.status !== "complete") return <p className="crew-refine" role="status"><X size={13} aria-hidden="true" />{t("chatActions.refineFailed")}</p>;
  const count = skillsChanged(turn);
  return <p className="crew-refine" role="status"><Check size={13} aria-hidden="true" />{count ? t("chatActions.refineChanged", { count }) : t("chatActions.refineNothing")}</p>;
}

turnDecorations.register({ id: "refine-status", order: 70, below: ({ turn, running }) => <RefineStatus key={`refine-${turn.id}`} turn={turn} running={running} /> });
