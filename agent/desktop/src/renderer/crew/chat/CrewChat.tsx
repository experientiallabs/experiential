import { Fragment, useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { crewAgentName, type CrewBot, type CrewChat as CrewChatRef, type SkillSummary, type ToolApproval, type Turn } from "../../../shared.js";
import type { ChatSendOptions } from "../../../crew-chat-types.js";
import { useModelName } from "../../components/ModelPicker.js";
import { messageRenderers } from "../slots/messages.js";
import { composerAccessories, composerAddons, composerBanners, composerChips, composerGoals } from "../slots/composer.js";
import { closeSidePane, sidePanes, useSidePane } from "../slots/side-panes.js";
import { slashCommands } from "../slots/slash.js";
import type { ComposerChipItem, SlashCommandItem } from "../slots/types.js";
import { SidePaneFrame } from "./SidePaneFrame.js";
import { useCrewView } from "../view.js";
import { CrewComposer, type ComposerHandle } from "../composer/CrewComposer.js";
import { preparedPrompt, type CommandContext } from "../composer/commands.js";
import { TurnActivity } from "./activity/TurnActivity.js";
import { PresenceLine } from "./activity/PresenceLine.js";
import { ActivityPanel } from "./activity/ActivityPanel.js";
import { closeActivityPanel, useActivityPanelOpen } from "./activity/panel-model.js";
import { PutBack } from "./ending/PutBack.js";
import { TurnEnding, announcement } from "./ending/TurnEnding.js";
import { RichMarkdown } from "./markdown/RichMarkdown.js";
import { ApprovalCard, ApprovalLevelChip, APPROVAL_BLOCKED_PLACEHOLDER, FilePane, PendingCards, QuestionCard, closeFilePane, openFilePane, useFilePaneTarget } from "./cards/index.js";
import { FindBar } from "./FindBar.js";
import { SelectionQuote } from "./SelectionQuote.js";
import { ForkPanel, type OpenFork } from "./ForkPanel.js";
import { promptOf } from "./message-model.js";
import { Transcript, type TranscriptHandle } from "./Transcript.js";
import { reportFind, useChatRequests } from "./commands-bus.js";
import { useChatPreferences } from "./preferences.js";
import { chatApi, problemText, useConversation } from "./useConversation.js";
import "./cards/register.js";

export interface CrewChatProps {
  chat: CrewChatRef;
  conversationId: string;
  turns: Turn[];
  speakerOf(runId: string): CrewBot | undefined;
  /** The bot that answers by default (the bot, or the channel's lead). */
  lead: CrewBot | undefined;
  /** This chat's message is being handed to the host. */
  starting: boolean;
  signingIn: boolean;
  review: ToolApproval | undefined;
  notice?: ReactNode;
  status: ReactNode;
  openFile(path: string): void;
  composerRef: React.RefObject<ComposerHandle | null>;
  empty: ReactNode;
}

/** One bot's or channel's conversation: find, transcript, cards, and the message box. */
export function CrewChat(props: CrewChatProps) {
  const view = useCrewView();
  const { chat, conversationId, turns, lead } = props;
  const modelName = useModelName();
  const runs = useMemo(() => turns.map((turn) => turn.id), [turns]);
  const { meta, queue, path, loaded } = useConversation(conversationId, runs);
  const activeRunId = view.state.active.find((run) => run.conversationId === conversationId)?.runId ?? null;
  const running = activeRunId !== null;
  const waiting = view.state.queued.some((entry) => entry.conversationId === conversationId);
  const working = running || waiting || props.starting;
  const transcript = useRef<TranscriptHandle>(null);
  const column = useRef<HTMLDivElement>(null);
  const [finding, setFinding] = useState(false);
  const [searchAll, setSearchAll] = useState(false);
  const [fork, setFork] = useState<OpenFork | null>(null);
  const [skills, setSkills] = useState<SkillSummary[]>([]);
  const [context, setContext] = useState<{ tokens: number; model: string | null }>({ tokens: 0, model: null });
  const [spoken, setSpoken] = useState("");
  const [seenBefore, setSeenBefore] = useState<string | null>(null);
  const filePath = useFilePaneTarget(conversationId);
  const activityOpen = useActivityPanelOpen(conversationId);
  const side = useSidePane(conversationId);
  const sidePane = side ? sidePanes.entries().find((entry) => entry.id === side.id) : undefined;
  // One pane beside the chat at a time: a feature's pane, the file pane or the Activity panel.
  useEffect(() => { if (side) { closeFilePane(); closeActivityPanel(); } }, [side?.nonce]);
  useEffect(() => { if (filePath || activityOpen) closeSidePane(conversationId); }, [filePath, activityOpen]);
  const chips = useFeatureChips(chat, view);
  const commands = useFeatureCommands(chat, view);
  const preferences = useChatPreferences();
  const [suggestion, setSuggestion] = useState<string | null>(null);
  const [toast, setToast] = useState<{ text: string; undo?: () => void } | null>(null);
  useEffect(() => { if (!toast) return; const timer = setTimeout(() => setToast(null), 6000); return () => clearTimeout(timer); }, [toast]);
  const name = view.bot?.name ?? view.channel?.name ?? "the bot";
  const reviews = view.reviews.filter((entry) => entry.conversationId === conversationId);
  const pathKey = path.join(",");
  const lastRun = path.at(-1) ?? null;

  useEffect(() => { setFinding(false); setFork(null); closeFilePane(); }, [conversationId]);
  useEffect(() => { void window.desktop.skills(conversationId).then(setSkills, () => setSkills([])); }, [conversationId, running]);
  useEffect(() => { void chatApi.context(conversationId).then(setContext, () => {}); }, [conversationId, running, pathKey]);
  // The "New" divider marks the first reply the user had not seen when they opened the chat.
  useEffect(() => { if (loaded) setSeenBefore(meta.lastSeen && meta.lastSeen !== lastRun ? meta.lastSeen : null); }, [loaded, conversationId]);
  useEffect(() => {
    if (!loaded || running || !lastRun || meta.lastSeen === lastRun) return;
    void chatApi.seen(conversationId, lastRun).catch(() => {});
  }, [loaded, running, lastRun, conversationId, meta.lastSeen]);
  // One suggested next message per reply, when the user turned suggestions on.
  useEffect(() => {
    setSuggestion(null);
    if (!preferences.suggestReplies || working || !lastRun) return;
    let current = true;
    void chatApi.suggest(chat).then((text) => { if (current) setSuggestion(text); }, () => {});
    return () => { current = false; };
  }, [preferences.suggestReplies, working, lastRun, conversationId]);
  // Screen readers hear how each turn ended.
  const previousActive = useRef<string | null>(null);
  useEffect(() => {
    const ended = previousActive.current;
    previousActive.current = activeRunId;
    if (!ended || ended === activeRunId) return;
    const turn = turns.find((entry) => entry.id === ended);
    // The outcome only: the reply itself is in the log (role="log"), so it is never read twice.
    if (turn) setSpoken((announcement(turn, props.speakerOf(ended)?.name ?? name) ?? "").replace(/: [\s\S]*$/, ""));
  }, [activeRunId, turns]);
  useEffect(() => { if (!spoken) return; const timer = setTimeout(() => setSpoken(""), 1500); return () => clearTimeout(timer); }, [spoken]);
  useEffect(() => { if (reviews.length) setSpoken(`${props.speakerOf(activeRunId ?? "")?.name ?? name} needs your approval`); }, [reviews.length]);

  const report = view.report;
  const act = (action: () => Promise<unknown>) => void action().catch((error) => report(problemText(error)));
  const send = useCallback(async (text: string, options: ChatSendOptions) => {
    await chatApi.send(chat, text, options);
    transcript.current?.scrollToEnd();
    void view.refresh();
  }, [chat, view]);
  const startFresh = async (text: string) => {
    await chatApi.startFresh(conversationId);
    if (text.trim()) await send(text, {});
  };
  useEffect(() => { reportFind(conversationId, finding); }, [conversationId, finding]);
  useEffect(() => () => reportFind(conversationId, null), [conversationId]);
  useChatRequests((request) => {
    if (request.conversationId && request.conversationId !== conversationId) return;
    if (request.type === "find") setFinding(true);
    else if (request.type === "close-find") setFinding(false);
    else if (request.type === "focus") props.composerRef.current?.focus();
    else if (request.type === "start-fresh") act(() => startFresh(""));
    else if (request.type === "compact") act(() => chatApi.compact(chat));
    else if (request.type === "reveal") transcript.current?.reveal(request.key);
    else if (request.type === "toast") setToast({ text: request.text, undo: request.undo });
  });
  useEffect(() => {
    const keys = (event: KeyboardEvent) => {
      const mod = event.metaKey || event.ctrlKey;
      if (mod && !event.shiftKey && event.key.toLowerCase() === "f") { event.preventDefault(); setFinding(true); }
      else if (mod && !event.shiftKey && event.key.toLowerCase() === "l") { event.preventDefault(); props.composerRef.current?.focus(); }
      else if (mod && event.shiftKey && event.key.toLowerCase() === "k") { event.preventDefault(); if (!working) act(() => startFresh("")); }
      else if (event.key === "Escape" && !event.defaultPrevented && fork && !(event.target as HTMLElement).closest("textarea, input")) setFork(null);
    };
    window.addEventListener("keydown", keys);
    return () => window.removeEventListener("keydown", keys);
  });

  // One goal concept: a feature that runs goals for this chat (automations, for a bot) takes them.
  const goalOwner = composerGoals.entries().find((entry) => entry.applies({ chat, view }));
  const startGoal = goalOwner ? (text: string) => goalOwner.start(text, { chat, view }) : undefined;
  const latestReply = [...path].reverse().find((id) => turns.find((turn) => turn.id === id)?.events.some((event) => event.type === "text"));
  const command: CommandContext = {
    busy: working,
    hasReply: !!latestReply,
    startFresh,
    compact: async () => { await chatApi.compact(chat); },
    fork: async () => { if (latestReply) setFork({ ...await chatApi.fork(chat, latestReply), runId: latestReply }); },
    sideQuestion: async (text) => {
      if (!latestReply) throw new Error("Ask a side question once there is a reply.");
      const side = await chatApi.fork(chat, latestReply, { side: true });
      setFork({ ...side, runId: latestReply, side: true, title: "Side question" });
      if (text.trim()) await chatApi.send(chat, text, { conversationId: side.conversationId });
    },
    openContext: () => document.querySelector<HTMLButtonElement>("[aria-label^='Context ']")?.click(),
    goal: async (text) => {
      if (!text.trim()) throw new Error("Describe the goal after /goal.");
      // A channel's members finish a goal together: its rounds read the /goal message themselves.
      if (chat.kind === "channel") { await send(`/goal ${text}`, {}); return; }
      if (startGoal) { await startGoal(text.trim()); return; }
      await send(`${text}\n\n(Work until this goal is complete. Keep going without asking me unless you are blocked, and say "Goal complete" when it is done.)`, {});
    },
    prompt: async (kind, text) => { await send(preparedPrompt(kind, text, name), {}); },
  };

  const hiddenTools = useMemo(() => new Set(messageRenderers.entries().flatMap((entry) => "tool" in entry ? [entry.tool] : [])), []);
  const toolCards = (turn: Turn, isRunning: boolean) => {
    const renderers = messageRenderers.entries();
    const tools = new Map<string, { name: string; args: Record<string, unknown>; output: string; done: boolean; error: boolean }>();
    for (const event of turn.events) {
      if (event.type === "tool_start") tools.set(event.id, { name: event.name, args: event.args, output: "", done: false, error: false });
      if (event.type === "tool_update") { const tool = tools.get(event.id); if (tool) tool.output = event.output; }
      if (event.type === "tool_end") { const tool = tools.get(event.id); if (tool) Object.assign(tool, { output: event.output, done: true, error: event.isError }); }
    }
    const cards = [...tools.entries()].flatMap(([id, tool]) => {
      const entry = renderers.find((item) => "tool" in item && item.tool === tool.name);
      return entry && "tool" in entry ? [<Fragment key={`tool-${id}`}>{entry.render({ tool, toolId: id, turn, running: isRunning, view })}</Fragment>] : [];
    });
    const events = turn.events.flatMap((event) => renderers.flatMap((entry) => "event" in entry && entry.event === event.type
      ? [<Fragment key={`event-${entry.id}-${event.seq}`}>{entry.render({ event, turn, running: isRunning, view })}</Fragment>] : []));
    const question = turn.events.findLast((event) => event.type === "question");
    const index = path.indexOf(turn.id);
    const next = index >= 0 ? turns.find((entry) => entry.id === path[index + 1]) : undefined;
    const ended = turn.events.findLast((event) => event.type === "run_end");
    return <>
      {cards}
      {question?.type === "question" && <QuestionCard question={question} botName={props.speakerOf(turn.id)?.name ?? name} running={working}
        answered={next ? promptOf(next).text || null : null} stopped={ended?.type === "run_end" && ended.status === "aborted"}
        answer={(text) => act(() => send(text, {}))} />}
      {events}
    </>;
  };

  const queuedCount = queue.items.length;
  const contextWindow = (() => {
    const model = view.state.models.find((entry) => entry.id === (context.model ?? lead?.model) || entry.resolvesTo?.id === context.model);
    return model?.contextWindow ?? null;
  })();
  const percent = contextWindow && context.tokens ? Math.min(100, Math.round((context.tokens / contextWindow) * 100)) : null;
  const mentionable = view.channel ? view.roster.bots.filter((bot) => bot.id === view.channel!.leadId || view.channel!.memberIds.includes(bot.id))
    .map((bot) => ({ name: bot.name, handle: crewAgentName(bot), role: bot.role })) : [];
  const review = props.review;

  return <div className="flex min-h-0 flex-1">
    <div ref={column} className="crew-chat-column flex min-w-0 flex-1 flex-col" data-blank={!path.length && !working && !finding ? "" : undefined}
      data-finding={searchAll ? "" : undefined}>
      {finding && <FindBar conversationId={conversationId} root={column} close={() => { setFinding(false); props.composerRef.current?.focus(); }}
        onSearch={setSearchAll} openBranch={(runId) => act(() => chatApi.switchBranch(conversationId, runId))} />}
      <div className="px-7"><div className="mx-auto max-w-[760px]"><PendingCards conversationId={conversationId} botName={name} /></div></div>
      <Transcript ref={transcript} chat={chat} conversationId={conversationId} turns={turns} path={path} meta={meta} speakerOf={props.speakerOf}
        activeRunId={activeRunId} busy={working} showAll={searchAll} seenBefore={seenBefore}
        reply={(quote) => props.composerRef.current?.reply(quote)} openFile={(file) => openFilePane(conversationId, file)}
        openFork={(next) => setFork({ ...next, runId: "" })} report={report}
        approveByReaction={(runId) => {
          if (runId !== activeRunId || !review) return false;
          act(() => window.desktop.decideTool(review.id, "allow-once"));
          return true;
        }}
        renderActivity={(turn, isRunning) => preferences.toolActivity && <TurnActivity turn={turn} running={isRunning} speaker={props.speakerOf(turn.id)} bots={view.roster.bots} queuedCount={queuedCount} hiddenTools={hiddenTools} />}
        renderCards={toolCards}
        renderEnding={(turn, latest, later) => {
          const prompt = promptOf(turn);
          // A feature that draws a turn's error as its own card (a usage limit, for example) replaces the ending row.
          const replaced = turn.events.some((event) => event.type === "error" && messageRenderers.entries().some((entry) => "event" in entry && entry.event === "error" && entry.replaces?.(event)));
          return <>{!replaced && <TurnEnding turn={turn} latest={latest && !working} laterMessages={later} speakerName={props.speakerOf(turn.id)?.name ?? name}
            models={view.state.models} openCredits={() => act(() => window.desktop.openCredits())}
            retry={() => act(async () => { try { await chatApi.regenerate(chat, turn.id); } catch { await send(prompt.text, {}); } })}
            switchModel={(model) => act(() => send(prompt.text, { model }))} />}
            <PutBack chat={chat} conversationId={conversationId} turn={turn} working={working} report={report} /></>;
        }}
        markdown={(text, streaming) => <RichMarkdown content={text} streaming={streaming} conversationId={conversationId} botNames={view.roster.bots.map((bot) => bot.name)}
          onInsert={(value) => props.composerRef.current?.insert(value)} onOpenFile={(file) => openFilePane(conversationId, file)} />}
        empty={props.empty}
        after={running && activeRunId ? <div className="mt-6"><PresenceLine turn={turns.find((turn) => turn.id === activeRunId) ?? { id: activeRunId, index: 0, events: [] }}
          speaker={props.speakerOf(activeRunId)} running queuedCount={queuedCount} chat={chat} models={view.state.models} report={report} /></div>
          : queuedCount > 0 && <p className="mt-6 text-[12px] text-muted">{queue.paused ? "Queued messages wait for you." : ""}</p>} />
      {toast && <div className="crew-toast" role="status"><span className="min-w-0 flex-1">{toast.text}</span>
        {toast.undo && <button type="button" onClick={() => { const undo = toast.undo!; setToast(null); undo(); }}>Undo</button>}</div>}
      <SelectionQuote root={column} quote={(text) => props.composerRef.current?.reply(text)} />
      <p className="sr-only" aria-live="polite" role="status">{spoken}</p>
      <div className="crew-dock mx-auto w-full max-w-[816px] shrink-0 px-7 pb-5 pt-3">
        {props.notice}
        <CrewComposer ref={props.composerRef} draftKey={conversationId} conversationId={conversationId} name={view.bot?.name ?? view.channel?.name ?? "the channel"}
          mentionable={mentionable} skills={skills} models={view.state.models} botModel={lead?.model ?? ""} modelName={modelName}
          connected={view.state.connected && !props.signingIn} working={working} running={running}
          blocked={review ? APPROVAL_BLOCKED_PLACEHOLDER : null} queue={queue} context={{ percent, tokens: context.tokens, window: contextWindow }}
          send={send} startGoal={startGoal} stop={() => act(() => window.desktop.stop(conversationId))} editLast={() => transcript.current?.editLast() ?? false} command={command}
          above={<>{composerBanners.entries().map((entry) => <Fragment key={entry.id}>{entry.render({ chat, view })}</Fragment>)}
            {review && <ApprovalCard key={review.id} review={review} botName={props.speakerOf(activeRunId ?? "")?.name ?? name}
            position={{ index: reviews.indexOf(review) + 1, count: reviews.length }} focusComposer={() => props.composerRef.current?.focus()}
            decide={(decision) => window.desktop.decideTool(review.id, decision)} />}</>}
          accessories={<><ApprovalLevelChip conversationId={conversationId} botName={name} />
            {composerAccessories.entries().map((entry) => <Fragment key={entry.id}>{entry.render({ chat, view })}</Fragment>)}</>}
          addons={(field) => composerAddons.entries().map((addon) => addon.render ? <Fragment key={addon.id}>{addon.render({ chat, view, ...field })}</Fragment> : null)}
          idlePlaceholder={composerAddons.entries().reduce<string | undefined>((found, addon) => found ?? addon.placeholder?.({ chat, view }), undefined)}
          mentionMenu={!(chat.kind === "channel" && composerAddons.entries().some((addon) => addon.mentions))}
          chips={chips} extraCommands={commands}
          suggestion={suggestion} dismissSuggestion={() => setSuggestion(null)}
          status={props.status} />
      </div>
    </div>
    {filePath && <FilePane conversationId={conversationId} path={filePath} onClose={closeFilePane} />}
    {side && sidePane && <SidePaneFrame key={`${conversationId}:${side.nonce}`} pane={sidePane}
      props={{ chat, conversationId, payload: side.payload, view, close: () => closeSidePane(conversationId) }} />}
    {activityOpen && <ActivityPanel conversationId={conversationId} turns={turns} close={closeActivityPanel} />}
    {fork && <ForkPanel fork={fork} chat={chat} speaker={lead} close={() => setFork(null)} report={report} />}
  </div>;
}


/** Every chip source's chips for the open chat; the sources are fixed at load, so the hooks run in one order. */
function useFeatureChips(chat: CrewChatRef, view: ReturnType<typeof useCrewView>): ComposerChipItem[] {
  return composerChips.entries().flatMap((source) => source.use({ chat, view }));
}
/** Every slash source's commands for the open chat, in the same fixed hook order. */
function useFeatureCommands(chat: CrewChatRef, view: ReturnType<typeof useCrewView>): SlashCommandItem[] {
  return slashCommands.entries().flatMap((source) => source.use({ chat, view }));
}
