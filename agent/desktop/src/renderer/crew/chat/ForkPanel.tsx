import { useEffect, useMemo, useRef, useState } from "react";
import { X } from "lucide-react";
import type { CrewBot, CrewChat, Turn } from "../../../shared.js";
import { mergeTurns } from "../../events.js";
import { useModelName } from "../../components/ModelPicker.js";
import { useCrewView } from "../view.js";
import { CrewComposer, type ComposerHandle } from "../composer/CrewComposer.js";
import type { CommandContext } from "../composer/commands.js";
import { TurnActivity } from "./activity/TurnActivity.js";
import { TurnEnding } from "./ending/TurnEnding.js";
import { RichMarkdown } from "./markdown/RichMarkdown.js";
import { Transcript } from "./Transcript.js";
import { chatApi, problemText, useConversation } from "./useConversation.js";
import { useT } from "../locales/use-locale.js";
import { Button, IconButton } from "../../ui/index.js";

export interface OpenFork { conversationId: string; title: string; runId: string; side?: boolean }

/**
 * A fork or a side question beside the chat: its own transcript and message box, answered by the
 * same bot. A side question is discarded on close unless the user keeps it as a fork.
 */
export function ForkPanel({ fork, chat, speaker, close, report }: { fork: OpenFork; chat: CrewChat; speaker: CrewBot | undefined; close(): void; report(problem: string): void }) {
  const t = useT();
  const view = useCrewView();
  const modelName = useModelName();
  const [turns, setTurns] = useState<Turn[] | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [kept, setKept] = useState(!fork.side);
  const composer = useRef<ComposerHandle>(null);
  const id = fork.conversationId;
  const runs = useMemo(() => (turns ?? []).map((turn) => turn.id), [turns]);
  // The panel shows what happened in the fork; the inherited history stays in the chat beside it.
  const inherited = view.state.conversations.find((entry) => entry.id === id)?.forkedFrom?.runCount ?? 0;
  const own = useMemo(() => (turns ?? []).filter((turn) => turn.index >= inherited), [turns, inherited]);
  const { meta, queue, path } = useConversation(id, runs);
  const activeRunId = view.state.active.find((run) => run.conversationId === id)?.runId ?? null;
  const working = activeRunId !== null || view.state.queued.some((entry) => entry.conversationId === id);

  useEffect(() => {
    let current = true;
    setTurns(null); setProblem(null);
    void window.desktop.history(id).then((history) => { if (current) setTurns((existing) => mergeTurns(existing ?? [], history)); },
      (error) => { if (current) setProblem(problemText(error)); });
    const stop = window.desktop.onEvent((event) => {
      if (event.type === "events" && event.conversationId === id) setTurns((existing) => mergeTurns(existing ?? [], [{ id: event.runId, index: event.index, events: event.events }]));
    });
    return () => { current = false; stop(); };
  }, [id]);

  function dismiss() {
    if (!kept) void chatApi.discardFork(chat, id).catch((error) => report(problemText(error)));
    close();
  }
  const noop = async () => {};
  const command: CommandContext = { busy: working, hasReply: false, startFresh: noop, compact: noop, fork: noop, sideQuestion: noop, openContext: () => {}, goal: noop, prompt: noop };

  return <aside className="crew-fork" aria-label={fork.side ? t("chatui.fork.sideQuestion") : t("chatui.fork.forked")}>
    <header className="crew-fork-head">
      <span className="min-w-0 flex-1">
        <span className="block truncate text-[13px] font-semibold">{fork.side ? t("chatui.fork.sideQuestion") : fork.title || t("chatui.fork.forked")}</span>
        <span className="block truncate text-[12px] text-muted">{fork.side && !kept ? t("chatui.fork.notAdded") : t("chatui.fork.forked")}</span>
      </span>
      {fork.side && !kept && fork.runId && <Button variant="ghost" size="sm" onClick={() => {
        void chatApi.keepFork(chat, fork.runId, id, fork.title === "Side question" ? "Side question" : fork.title).then(() => setKept(true), (error) => report(problemText(error)));
      }}>{t("chatui.fork.keep")}</Button>}
      <IconButton label={fork.side ? t("chatui.fork.closeSide") : t("chatui.fork.close")} icon={<X size={15} />} onClick={dismiss} />
    </header>
    {problem ? <div className="p-4 text-[13px] text-muted"><p>{t("chatui.fork.unavailable")}</p><p className="mt-1">{problem}</p></div>
      : !turns ? <p className="p-4 text-[13px] text-muted">{t("chatui.fork.loading")}</p>
      : <Transcript chat={chat} conversationId={id} turns={own} path={path} meta={meta} speakerOf={() => speaker} activeRunId={activeRunId} busy={working}
        showAll={false} seenBefore={null} limited reply={(quote) => composer.current?.reply(quote)} openFile={() => {}} openFork={() => {}} report={report}
        renderActivity={(turn, running) => <TurnActivity turn={turn} running={running} speaker={speaker} bots={view.roster.bots} queuedCount={0} />}
        renderCards={() => null}
        renderEnding={(turn, latest, later) => <TurnEnding turn={turn} latest={latest && !working} laterMessages={later} speakerName={speaker?.name ?? t("crew.app.theBot")}
          models={view.state.models} openCredits={() => void window.desktop.openCredits()} retry={() => void chatApi.regenerate(chat, turn.id).catch(() => {})} switchModel={() => {}} />}
        markdown={(text, streaming) => <RichMarkdown content={text} streaming={streaming} conversationId={id} />}
        empty={<p className="pt-8 text-center text-[13px] text-muted">{fork.side ? t("chatui.fork.sideEmpty") : t("chatui.fork.forkEmpty")}</p>} />}
    <div className="shrink-0 px-4 pb-5 pt-3">
      <CrewComposer ref={composer} draftKey={`fork:${id}`} conversationId={id} name={speaker?.name ?? t("chatui.fork.theBot")} mentionable={[]} skills={[]} models={view.state.models}
        botModel={speaker?.model ?? ""} modelName={modelName} connected={view.state.connected} working={working} running={activeRunId !== null} blocked={null}
        queue={queue} context={{ percent: null, tokens: 0, window: null }} editLast={() => false} command={command}
        send={async (text, options) => { await chatApi.send(chat, text, { ...options, conversationId: id }); }}
        stop={() => void window.desktop.stop(id)} />
    </div>
  </aside>;
}
