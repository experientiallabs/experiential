import { useEffect, useImperativeHandle, useLayoutEffect, useMemo, useRef, useState, type ClipboardEvent, type DragEvent, type KeyboardEvent, type ReactNode, type Ref, type RefObject } from "react";
import { mentionPattern as createMentionPattern } from "./mentions.js";
import { ArrowUp, AtSign, ChevronDown, Clock, CornerDownRight, MessageSquare, Paperclip, Plus, Square, Target, X } from "lucide-react";
import type { AttachmentRef, ChatSendOptions, ConversationQueue, SendMode } from "../../../crew-chat-types.js";
import type { DesktopModel, SkillSummary } from "../../../shared.js";
import { Button, IconButton, Menu, MOD, useMenu, type MenuEntry } from "../../ui/index.js";
import { chatApi, problemText } from "../chat/useConversation.js";
import { requestChat } from "../chat/commands-bus.js";
import { emptyDraft, readDraft, writeDraft, type Draft } from "./drafts.js";
import { applyTrigger, continueList, indentList, isLongPaste, triggerAt, type Trigger } from "./keys.js";
import { ComposerMenuContext, menuShape, type ComposerMenuRegistry } from "./accessory-menu.js";
import { AttachmentTray, composerAnchor, ContextRing, QueueList, SuggestList, type Suggestion } from "./pieces.js";
import { useWaitingReason } from "../bot-panel/QueueStrip.js";
import { builtinCommands, type CommandContext } from "./commands.js";
import { chatPreferences } from "../chat/preferences.js";
import type { ComposerChipItem, SlashCommandItem } from "../slots/types.js";
import { t, useT } from "../locales/use-locale.js";
import { queuesFollowUp } from "../../steering.js";
import { ModelPicker } from "../../components/ModelPicker.js";
import { composerMenuItems } from "../slots/composer.js";
import { exposed, useDiscovery } from "../discovery/store.js";
import { Nudge } from "../discovery/Nudge.js";
import { useChatEffort } from "./chat-effort.js";
import { CitationChips } from "./Citations.js";
import { withCitations, type Citation } from "../chat/message-model.js";
import { threadReference, type ThreadRef } from "./thread-refs.js";

export interface ComposerHandle {
  focus(): void; insert(text: string): void; setText(text: string): void; reply(quote: string): void;
  /** Adds a cited passage (with an optional comment); `send` sends the message right away. */
  cite(quote: string, comment: string, send: boolean): void;
  /** While a new thread is being made the box takes no typing and sends nothing, so nothing lands in the chat being left. */
  hold(opening: boolean): void;
}

export interface CrewComposerProps {
  ref?: Ref<ComposerHandle>;
  draftKey: string;
  conversationId: string | null;
  name: string;
  /** The chat's other threads, which "#" references (none: "#" is plain text). */
  threadRefs?: ThreadRef[];
  /** Bots that can be mentioned with @ (a channel's members). */
  mentionable: { name: string; handle: string; role: string }[];
  skills: SkillSummary[];
  models: DesktopModel[];
  /** The bot's own model; the message box can pick another for this chat. */
  botModel: string;
  modelName(id: string): string;
  /** The conversation has no turn yet: a message that cannot start says the conversation could not start. */
  fresh?: boolean;
  /** Scrolls to where a quoted passage came from (the reply strip's Jump to original message). */
  jumpToQuote?(quote: string): void;
  connected: boolean;
  /** Running, starting, or waiting for a run slot. */
  working: boolean;
  /** Actually running: a message can steer it. */
  running: boolean;
  /** False where the send key waits instead of steering (a channel's round); Steer stays in the send options. */
  steersByDefault?: boolean;
  queue: ConversationQueue;
  context: { percent: number | null; tokens: number; window: number | null };
  send(text: string, options: ChatSendOptions): Promise<void>;
  /** Starts a goal ("Work until done") through the feature that runs goals for this chat; absent, the goal is sent as a message. */
  startGoal?(text: string): Promise<void>;
  stop(): void;
  editLast(): boolean;
  command: CommandContext;
  above?: ReactNode;
  /** Inside the frame, above the field: a call in progress, attached pictures (composer banners marked `inside`). */
  inside?: ReactNode;
  /** Feature controls over the box (a channel's @ menu, "Finish together"): they read and change the text. */
  addons?(field: { input: RefObject<HTMLTextAreaElement | null>; value: string; setValue(value: string): void }): ReactNode;
  /** The idle placeholder a feature gives this chat ("Mention a bot with @..."), instead of "Message <name>". */
  idlePlaceholder?: string;
  /** False when a feature draws its own @ menu: mentions stay highlighted, the built-in list stays closed. */
  mentionMenu?: boolean;
  /** A suggested next message, shown faded in the empty field; Tab uses it. */
  suggestion?: string | null;
  dismissSuggestion?(): void;
  accessories?: ReactNode;
  status?: ReactNode;
  /** Features' chips beside the model chip (`composerChips`); their text goes before the message. */
  chips?: readonly ComposerChipItem[];
  /** Features' "/" commands (`slashCommands`), listed after the built-in ones and before the skills. */
  extraCommands?: readonly SlashCommandItem[];
}


export function CrewComposer(props: CrewComposerProps) {
  const { draftKey, conversationId, working, running, queue } = props;
  const steerDefault = props.steersByDefault ?? true;
  const t = useT();
  const discovery = useDiscovery();
  const goalShown = exposed(discovery, "first-reply") || exposed(discovery, "goals");
  // A first message sent into a working bot: one hint that Tab keeps it for after instead.
  const [steered, setSteered] = useState(false);
  const waitingReason = useWaitingReason();
  const chips = props.chips ?? [];
  const extraCommands = props.extraCommands ?? [];
  const chipText = chips.flatMap((chip) => chip.text?.trim() ? [chip.text.trim()] : []);
  const [draft, setDraftState] = useState<Draft>(() => readDraft(draftKey));
  // Citations travel first in the message, beside the features' chip text.
  const sendText = [...draft.citations?.length ? [withCitations(draft.citations, "")] : [], ...chipText];
  const [sendCited, setSendCited] = useState(0);
  const [compacting, setCompacting] = useState(false);
  const [trigger, setTrigger] = useState<Trigger | null>(null);
  const [index, setIndex] = useState(0);
  const [attaching, setAttaching] = useState(0);
  const [dragging, setDragging] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const [opening, setOpening] = useState(false);
  const [failed, setFailed] = useState<{ text: string; problem: string }[]>([]);
  const [model, setModel] = useState<string | null>(() => { try { return localStorage.getItem(`crew-model:${draftKey}`); } catch { return null; } });
  const field = useRef<HTMLTextAreaElement>(null);
  const mirror = useRef<HTMLDivElement>(null);
  // Mentions of the chat's bots are drawn highlighted under the field's text.
  const mentionPattern = createMentionPattern(props.mentionable.flatMap((bot) => [bot.name, bot.handle]));
  const lastQueued = useRef<{ id: string; at: number } | null>(null);
  const plus = useMenu(), follow = useMenu(), gauge = useMenu();
  // The accessories' rows of the "+" menu (attach pictures, dictation, where the bot works, ...).
  const accessoryRows = useRef(new Map<string, { order: number; entries: readonly MenuEntry[]; shape: string }>());
  const [, setAccessoryVersion] = useState(0);
  const accessoryMenu = useMemo<ComposerMenuRegistry>(() => ({
    set(id, order, entries) {
      const shape = menuShape(entries);
      const before = accessoryRows.current.get(id);
      if (entries) accessoryRows.current.set(id, { order, entries, shape }); else accessoryRows.current.delete(id);
      if ((before?.shape ?? "") !== shape) setAccessoryVersion((version) => version + 1);
    },
  }), []);
  // Every composer menu opens above the whole box, never over the field.
  const toggleAbove = (menu: ReturnType<typeof useMenu>, trigger: Element) => menu.anchor ? menu.close() : menu.open(composerAnchor(trigger));

  useEffect(() => {
    setDraftState(readDraft(draftKey)); setTrigger(null); setProblem(null); setFailed([]);
    try { setModel(localStorage.getItem(`crew-model:${draftKey}`)); } catch { setModel(null); }
  }, [draftKey]);
  const setDraft = (change: (current: Draft) => Draft) => setDraftState((current) => { const next = change(current); writeDraft(draftKey, next); return next; });
  // The caret goes where an edit put it in the same commit as the text: a frame later it would move a
  // selection the person (or a test's select-all) made in between, and what they typed next would land in the middle.
  const pendingCaret = useRef<{ text: string; caret: number } | null>(null);
  const setText = (text: string, caret?: number) => {
    // The same text renders nothing new, so its caret goes now.
    if (caret !== undefined && field.current?.value === text) { pendingCaret.current = null; field.current.setSelectionRange(caret, caret); return; }
    setDraft((current) => ({ ...current, text }));
    pendingCaret.current = caret === undefined ? null : { text, caret };
  };
  useLayoutEffect(() => {
    const pending = pendingCaret.current;
    pendingCaret.current = null;
    if (pending && field.current && field.current.value === pending.text) field.current.setSelectionRange(pending.caret, pending.caret);
  }, [draft.text]);
  useEffect(() => {
    const element = field.current;
    if (!element) return;
    element.style.height = "auto";
    element.style.height = `${Math.min(element.scrollHeight, 280)}px`;
  }, [draft.text]);
  useImperativeHandle(props.ref, () => ({
    focus: () => field.current?.focus(),
    insert: (text) => { setDraft((current) => ({ ...current, text: current.text ? `${current.text}${/\s$/.test(current.text) ? "" : " "}${text}` : text })); field.current?.focus(); },
    setText: (text) => { setText(text); field.current?.focus(); },
    hold: (next) => setOpening(next),
    reply: (quote) => { setDraft((current) => ({ ...current, reply: quote })); field.current?.focus(); },
    cite: (quote, comment, send) => {
      const added: Citation = { quote, ...comment.trim() ? { comment: comment.trim() } : {} };
      setDraft((current) => ({ ...current, citations: [...current.citations ?? [], added] }));
      if (send) setSendCited((count) => count + 1); else field.current?.focus();
    },
  }));
  // "Add and send" from a citation: sends once the citation is in the draft.
  useEffect(() => { if (sendCited) void submit("auto"); }, [sendCited]);

  const chosenModel = model && props.models.some((entry) => entry.id === model) ? model : null;
  const chatEffort = useChatEffort(draftKey, props.models.find((entry) => entry.id === (chosenModel ?? props.botModel)), working);
  // "Switch them too" in a bot's settings clears the chats' own models.
  useEffect(() => {
    const reread = () => { try { setModel(localStorage.getItem(`crew-model:${draftKey}`)); } catch { setModel(null); } };
    window.addEventListener("crew-chat-models", reread);
    return () => window.removeEventListener("crew-chat-models", reread);
  }, [draftKey]);
  const placeholder = (opening ? t("chatui.composer.openingThread") : attaching ? t("chatui.composer.attaching") : draft.goal ? t("chatui.composer.goalPlaceholder", { name: props.name })
    : draft.reply ? t("chatui.composer.reply") : props.suggestion && !working ? t("chatui.composer.suggestion", { text: props.suggestion }) : running && steerDefault ? t("discovery.composerWorking", { name: props.name }) : working ? t("chatui.composer.workingQueue", { name: props.name }) : props.idlePlaceholder ?? t("chatui.composer.message", { name: props.name }));

  async function attach(work: () => Promise<AttachmentRef[]>) {
    setAttaching((count) => count + 1); setProblem(null);
    try {
      const refs = await work();
      setDraft((current) => ({ ...current, attachments: [...current.attachments, ...refs].slice(0, 20) }));
    } catch (error) {
      // Some picked files may have attached even though others were refused.
      const partial = (error as { attached?: AttachmentRef[] }).attached;
      if (partial?.length) setDraft((current) => ({ ...current, attachments: [...current.attachments, ...partial].slice(0, 20) }));
      setProblem(problemText(error));
    }
    finally { setAttaching((count) => count - 1); }
  }
  const attachFiles = (files: File[]) => void attach(() => Promise.all(files.map(async (file) => chatApi.stageBytes(file.name || "pasted", new Uint8Array(await file.arrayBuffer())))));

  async function submit(mode: SendMode = "auto") {
    const text = draft.text.trim();
    if (opening || attaching || !props.connected) return;
    if (!text && !draft.attachments.length && !sendText.length) {
      // The send key again right after queueing a message sends it into the running turn.
      const recent = lastQueued.current;
      if (recent && Date.now() - recent.at < 1500 && running) { lastQueued.current = null; void chatApi.steerQueued(conversationId!, recent.id).catch((error) => setProblem(problemText(error))); }
      return;
    }
    if (running && mode !== "queue") setSteered(true);
    if (text.startsWith("/")) {
      const [name, ...rest] = text.slice(1).split(/\s+/);
      const extra = extraCommands.find((entry) => entry.name === name && entry.run);
      if (extra?.run) {
        if (draft.attachments.length && extra.refusesAttachments) { setProblem(extra.refusesAttachments); return; }
        const kept = draft;
        setDraft(() => emptyDraft()); setTrigger(null);
        try { await extra.run(rest.join(" ")); } catch (error) { setProblem(problemText(error)); setDraft(() => kept); }
        return;
      }
    }
    if (text.startsWith("/") && !draft.attachments.length) {
      const [name, ...rest] = text.slice(1).split(/\s+/);
      const command = builtinCommands(props.command, props.name).find((entry) => entry.name === name);
      if (command) {
        setText("");
        try { await command.run(rest.join(" ")); } catch (error) { setProblem(problemText(error)); setText(text); }
        return;
      }
      const skill = props.skills.find((entry) => entry.name === name);
      if (skill) return dispatch(rest.join(" "), mode, { scope: skill.scope, name: skill.name });
    }
    return dispatch(text, mode);
  }
  async function dispatch(text: string, mode: SendMode, skill?: { scope: SkillSummary["scope"]; name: string }) {
    const sent: Draft = draft;
    const sentChips = chips.filter((chip) => chip.text?.trim());
    const withChips = [...sendText, text].filter(Boolean).join("\n\n");
    const body = sent.reply ? `${sent.reply.trim().split("\n").slice(0, 6).map((line) => `> ${line}`).join("\n")}\n\n${withChips}` : withChips;
    if (sent.goal && props.startGoal) {
      // A goal a feature runs starts from the text alone; attached files go in a message first.
      if (sent.attachments.length) { setProblem(t("autoChat.goalNoAttachments")); return; }
      setDraft(() => emptyDraft()); setTrigger(null); setProblem(null);
      try { await props.startGoal(body); } catch (error) { setDraft((current) => current.text ? current : sent); setProblem(problemText(error)); }
      return;
    }
    const goal = sent.goal ? `${body}\n\n(Work until this goal is complete. Keep going without asking me unless you are blocked, and say "Goal complete" when it is done.)` : body;
    setDraft(() => emptyDraft()); setTrigger(null); setProblem(null);
    try {
      await props.send(goal, { mode, attachments: sent.attachments, ...(chosenModel ? { model: chosenModel } : {}), ...(chatEffort.effort ? { effort: chatEffort.effort } : {}), ...(skill ? { skill } : {}) });
      for (const chip of sentChips) chip.sent?.();
    } catch (error) {
      const message = problemText(error);
      if (message === "Stopped before it started.") return;
      // The message goes back into the box so nothing the user wrote is lost.
      setDraft((current) => current.text || current.attachments.length ? current : sent);
      setFailed((current) => [...current, { text, problem: message }].slice(-3));
    }
  }
  useEffect(() => {
    if (!queue.items.length) lastQueued.current = null;
    else if (!lastQueued.current || !queue.items.some((item) => item.id === lastQueued.current!.id)) {
      const last = queue.items.at(-1)!;
      if (Date.now() - last.createdAt < 1500) lastQueued.current = { id: last.id, at: last.createdAt };
    }
  }, [queue]);

  const suggestions: Suggestion[] = (() => {
    if (!trigger) return [];
    const query = trigger.query.toLowerCase();
    const insert = (text: string) => () => {
      const caret = field.current?.selectionStart ?? draft.text.length;
      const edit = applyTrigger(draft.text, trigger, caret, text);
      setText(edit.value, edit.caret); setTrigger(null);
    };
    if (trigger.kind === "thread") {
      return (props.threadRefs ?? []).filter((ref) => ref.title.toLowerCase().includes(query))
        .map((ref): Suggestion => ({ id: `thread-${ref.id}`, label: `#${ref.title}`, icon: <MessageSquare size={15} />, run: insert(threadReference(ref)) }));
    }
    if (trigger.kind === "mention") {
      if (props.mentionMenu === false) return [];
      const rows: Suggestion[] = props.mentionable.map((bot) => ({ id: bot.handle, label: bot.name, hint: bot.role || `@${bot.handle}`, icon: <AtSign size={15} />, run: insert(`@${bot.handle}`) }));
      if (props.mentionable.length > 1) rows.push({ id: "all", label: t("chatui.composer.everyone"), hint: t("chatui.composer.allBots", { count: props.mentionable.length }), icon: <AtSign size={15} />, run: insert("@all") });
      return rows.filter((row) => row.label.toLowerCase().includes(query) || row.id.includes(query));
    }
    const commands = trigger.atStart ? builtinCommands(props.command, props.name).filter((entry) => !entry.hidden).map((entry): Suggestion => ({
      id: `cmd-${entry.name}`, label: `/${entry.name}`, hint: entry.description, icon: entry.icon,
      run: () => { if (entry.takesText) { const edit = applyTrigger(draft.text, trigger, field.current?.selectionStart ?? draft.text.length, `/${entry.name}`); setText(edit.value, edit.caret); setTrigger(null); }
        else { setText(""); setTrigger(null); void entry.run("").catch((error) => setProblem(problemText(error))); } },
    })) : [];
    const extras = trigger.atStart ? extraCommands.map((entry): Suggestion => ({
      id: `extra-${entry.name}`, label: `/${entry.name}`, hint: entry.hint ? `${entry.description} · ${entry.hint}` : entry.description, icon: entry.icon, tag: entry.tag,
      run: () => { if (entry.takesText || !entry.run) { const edit = applyTrigger(draft.text, trigger, field.current?.selectionStart ?? draft.text.length, `/${entry.name}`); setText(edit.value, edit.caret); setTrigger(null); }
        else { setText(""); setTrigger(null); void Promise.resolve(entry.run("")).catch((error) => setProblem(problemText(error))); } },
    })) : [];
    const skills = [...props.skills].sort((a, b) => a.name.localeCompare(b.name)).map((skill): Suggestion => ({ id: `skill-${skill.scope}-${skill.name}`, label: `/${skill.name}`, hint: skill.description, tag: t("chatui.composer.skillTag"), run: insert(`/${skill.name}`) }));
    return [...commands, ...extras, ...skills].filter((row) => row.label.slice(1).toLowerCase().startsWith(query) || (query.length > 1 && row.label.toLowerCase().includes(query)));
  })();
  useEffect(() => setIndex(0), [trigger?.kind, trigger?.query]);

  function keyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.nativeEvent.isComposing) return;
    const element = event.currentTarget;
    if (trigger && suggestions.length) {
      if (event.key === "ArrowDown" || event.key === "ArrowUp") { event.preventDefault(); setIndex((current) => (current + (event.key === "ArrowDown" ? 1 : -1) + suggestions.length) % suggestions.length); return; }
      if (event.key === "Enter" || event.key === "Tab") { event.preventDefault(); suggestions[index]?.run(); return; }
    }
    if (event.key === "Tab" && !draft.text && props.suggestion && !working && !event.shiftKey) {
      event.preventDefault(); setText(props.suggestion, props.suggestion.length); props.dismissSuggestion?.(); return;
    }
    if (event.key === "Escape") {
      if (trigger) { event.preventDefault(); setTrigger(null); return; }
      if (!draft.text && props.suggestion) { event.preventDefault(); props.dismissSuggestion?.(); return; }
      if (draft.reply) { event.preventDefault(); setDraft((current) => ({ ...current, reply: null })); return; }
      if (running && !draft.text) { event.preventDefault(); props.stop(); return; }
      element.blur();
      return;
    }
    if (event.key === "ArrowUp" && !draft.text && !draft.attachments.length && !working) {
      if (props.editLast()) event.preventDefault();
      return;
    }
    const mod = event.metaKey || event.ctrlKey;
    // While the turn works, a follow-up key queues the message for after it (the shared steering keys);
    // Tab on a list item still indents.
    // "Queue" while working (Settings, Chat) swaps the two: the send key queues and the follow-up key steers.
    const queueFirst = running && chatPreferences().whileWorking === "queue" && (draft.text.trim() || draft.attachments.length) && event.key === "Enter" && !event.shiftKey && !event.altKey;
    if (queueFirst) {
      const sendKey = chatPreferences().sendKey === "mod-enter" ? mod : !mod;
      event.preventDefault(); void submit(sendKey ? "queue" : "steer"); return;
    }
    if (working && (draft.text.trim() || draft.attachments.length) && queuesFollowUp(event, working, chatPreferences().sendKey === "mod-enter")
      && !(event.key === "Tab" && indentList(draft.text, element.selectionStart, false))) {
      event.preventDefault(); void submit("queue"); return;
    }
    if (event.key === "Enter") {
      const sendKey = chatPreferences().sendKey;
      if (mod) { event.preventDefault(); void submit("auto"); return; }
      if (event.shiftKey || sendKey === "mod-enter") {
        if (sendKey === "mod-enter" && !event.shiftKey) {
          const edit = continueList(draft.text, element.selectionStart);
          if (edit) { event.preventDefault(); setText(edit.value, edit.caret); }
        }
        return;
      }
      // Inside a list, Enter adds the next item; on an empty item it ends the list. The next Enter sends.
      const edit = element.selectionStart === element.selectionEnd ? continueList(draft.text, element.selectionStart) : null;
      event.preventDefault();
      if (edit) { setText(edit.value, edit.caret); return; }
      void submit("auto");
      return;
    }
    if (event.key === "Tab" && !mod) {
      const edit = indentList(draft.text, element.selectionStart, event.shiftKey);
      if (edit) { event.preventDefault(); setText(edit.value, edit.caret); }
    }
  }

  function paste(event: ClipboardEvent<HTMLTextAreaElement>) {
    const files = [...event.clipboardData.files];
    if (files.length) { event.preventDefault(); attachFiles(files); return; }
    const text = event.clipboardData.getData("text/plain");
    if (isLongPaste(text)) { event.preventDefault(); void attach(async () => [await chatApi.stagePaste(text)]); }
  }

  const followEntries: MenuEntry[] = [
    { id: "steer", label: t("chatui.composer.steerNow"), hint: t("chatui.composer.steerHint"), disabled: !running, ...(running && steerDefault ? { shortcut: "↵" } : {}), run: () => void submit("steer") },
    { id: "queue", label: t("chatui.composer.queue"), hint: t("chatui.composer.queueHint"), shortcut: steerDefault ? `${MOD}↵` : "↵", run: () => void submit("queue") },
    { id: "restart", label: t("chatui.composer.restart"), hint: t("chatui.composer.restartHint"), run: () => void submit("restart") },
  ];
  function pickModel(id: string | null) {
    setModel(id);
    try { if (id) localStorage.setItem(`crew-model:${draftKey}`, id); else localStorage.removeItem(`crew-model:${draftKey}`); } catch { /* Kept for this session. */ }
  }
  const context = props.context;
  const full = context.percent !== null && context.percent >= 80;
  const compactNow = () => { setCompacting(true); void props.command.compact().catch((error) => setProblem(problemText(error))).finally(() => setCompacting(false)); };
  // While the bot works these say why they wait instead of sitting greyed out.
  const contextEntries: MenuEntry[] = [
    { kind: "heading", id: "use", label: full ? t("chatActions.contextFull", { name: props.name, percent: context.percent! })
      : context.window ? t("chatui.composer.tokensOf", { tokens: context.tokens, window: context.window }) : t("chatui.composer.tokens", { count: context.tokens }) },
    ...compacting ? [{ kind: "heading" as const, id: "compacting", label: t("chatActions.compacting") }]
      : working ? [{ kind: "heading" as const, id: "wait", label: t("chatActions.stopFirst", { name: props.name }) }]
      : [{ id: "compact", label: full ? t("chatActions.compactNow") : t("chatui.heading.compact"), hint: t("chatui.command.compact"), run: compactNow },
        { id: "fresh", label: t("chatui.heading.fresh"), hint: t("chatui.heading.freshHint"), run: () => void props.command.startFresh("").catch((error) => setProblem(problemText(error))) }],
  ];
  const accessories = [...accessoryRows.current.values()].sort((a, b) => a.order - b.order);
  // Accessories below order 100 add to the message (pictures, dictation); the rest are how the chat runs.
  const adding = accessories.filter((entry) => entry.order < 100).flatMap((entry) => entry.entries);
  const settingRows = accessories.filter((entry) => entry.order >= 100).flatMap((entry) => entry.entries);
  // "+" holds actions only, one line each: what adds to the message, then a run's own setting rows
  // (where a bot works), "Work until done" and features' actions. Approval mode and context are chips.
  const oneLine = (entry: MenuEntry): MenuEntry => entry.kind === "separator" || entry.kind === "heading" ? entry : { ...entry, hint: undefined };
  const plusEntries: MenuEntry[] = ([
    { id: "attach", label: t("chatui.composer.attach"), icon: <Paperclip size={15} />, run: () => void attach(async () => {
      const { attached, refused } = await chatApi.pickFiles();
      if (refused.length) throw Object.assign(new Error(t("chatui.composer.refused", { names: refused.join(", ") })), { attached });
      return attached;
    }) },
    ...adding,
    { kind: "separator", id: "modes" },
    ...settingRows,
    ...(chatEffort.entry ? [chatEffort.entry] : []),
    // "Work until done" once the person has seen a bot answer (discovery); /goal reaches it any time.
    ...(goalShown || draft.goal ? [{ id: "goal", label: t("chatui.composer.goal"), icon: <Target size={15} />, checked: draft.goal, run: () => setDraft((current) => ({ ...current, goal: !current.goal })) }] : []),
    // Rows other features add (Review security reports...), after the composer's own.
    ...composerMenuItems.entries().filter((item) => !item.hidden?.()).map((item): MenuEntry => ({ id: `slot-${item.id}`, label: item.label(), ...item.icon ? { icon: item.icon } : {}, run: () => item.run({ conversationId }) })),
  ] satisfies MenuEntry[]).map(oneLine);
  const hasContent = !!(draft.text.trim() || draft.attachments.length || sendText.length);
  const sendable = hasContent && !attaching && props.connected;

  return <div className="crew-composer-wrap" onDragEnter={(event: DragEvent) => { if (event.dataTransfer.types.includes("Files")) { event.preventDefault(); setDragging(true); } }}
    onDragOver={(event) => { if (event.dataTransfer.types.includes("Files")) event.preventDefault(); }}
    onDragLeave={(event) => { if (!event.currentTarget.contains(event.relatedTarget as Node)) setDragging(false); }}
    onDrop={(event) => { if (!event.dataTransfer.files.length) return; event.preventDefault(); setDragging(false); attachFiles([...event.dataTransfer.files]); }}>
    {failed.map((entry, at) => <div key={at} role="alert" className="crew-failed">
      <span className="min-w-0 flex-1 truncate">{props.fresh ? t("chatActions.couldNotStart", { problem: entry.problem }) : t("chatui.composer.notSent", { text: entry.text, problem: entry.problem })}</span>
      <Button variant="ghost" size="sm" onClick={() => { setFailed((current) => current.filter((_, item) => item !== at)); void dispatch(entry.text, "auto"); }}>{t("queue.retry")}</Button>
      <IconButton size={24} label={t("chatui.question.dismiss")} icon={<X size={13} />} onClick={() => setFailed((current) => current.filter((_, item) => item !== at))} />
    </div>)}
    {props.above}
    {props.addons?.({ input: field, value: draft.text, setValue: (text) => setText(text) })}
    {trigger && (suggestions.length > 0 || (trigger.kind === "mention" && props.mentionMenu !== false)) && <SuggestList title={trigger.kind === "slash" ? t("chatui.composer.commands") : trigger.kind === "thread" ? t("chatui.threadRef.title") : t("chatui.composer.mention")} items={suggestions} index={index} setIndex={setIndex}
      empty={trigger.kind === "mention" ? t("chatui.composer.noOne", { query: trigger.query }) : undefined} />}
    <div className="crew-composer" data-dragging={dragging || undefined}>
      {dragging && <div className="crew-drop" aria-hidden="true">{t("chatui.composer.drop")}</div>}
      {props.inside}
      {/* Waiting messages: the frame's top strip, under a call or the voice attachments. */}
      {conversationId && <QueueList queue={queue} running={running}
        edit={(id) => { const item = queue.items.find((entry) => entry.id === id); if (!item) return;
          void chatApi.removeQueued(conversationId, id).then(() => { setDraft((current) => ({ ...current, text: item.text, attachments: [...current.attachments, ...item.attachments] })); field.current?.focus(); }); }}
        remove={(id) => {
          const item = queue.items.find((entry) => entry.id === id);
          void chatApi.removeQueued(conversationId, id).then(() => item && requestChat({ type: "toast", text: t("chatui.composer.removedQueue"), undo: () => {
            void chatApi.restoreQueued(conversationId, id).catch((error) => setProblem(problemText(error)));
          } }), (error) => setProblem(problemText(error)));
        }}
        steer={(id) => void chatApi.steerQueued(conversationId, id).catch((error) => setProblem(problemText(error)))}
        resume={() => void chatApi.resumeQueue(conversationId).catch((error) => setProblem(problemText(error)))}
        reason={waitingReason} retry={(id) => void window.desktop.crew.retryQueued(id).catch((error) => setProblem(problemText(error)))} />}
      <CitationChips citations={draft.citations ?? []} change={(citations) => setDraft((current) => ({ ...current, citations }))} />
      {draft.reply && <div className="crew-reply-strip">
        <CornerDownRight size={14} aria-hidden="true" className="flex-none text-muted" />
        <span className="min-w-0 flex-1"><span className="block text-[12px] text-muted">{t("chatui.composer.replyingTo", { name: props.name })}</span><span className="block truncate text-[13px]">{draft.reply}</span></span>
        {props.jumpToQuote && <button type="button" className="crew-card-link flex-none" onClick={() => props.jumpToQuote!(draft.reply!)}>{t("chatActions.jumpOriginal")}</button>}
        <IconButton size={24} label={t("chatui.composer.cancelReply")} icon={<X size={14} />} onClick={() => setDraft((current) => ({ ...current, reply: null }))} />
      </div>}
      <AttachmentTray attachments={draft.attachments}
        remove={(ref) => { setDraft((current) => ({ ...current, attachments: current.attachments.filter((entry) => entry.id !== ref.id) })); void chatApi.discardStaged(ref.id).catch(() => {}); }}
        unpaste={(ref) => void chatApi.readStaged(ref.id).then((text) => {
          setDraft((current) => ({ ...current, text: current.text ? `${current.text}\n${text}` : text, attachments: current.attachments.filter((entry) => entry.id !== ref.id) }));
          void chatApi.discardStaged(ref.id).catch(() => {});
        }, (error) => setProblem(problemText(error)))} />
      <div className="relative">
      {mentionPattern && mentionPattern.test(draft.text) && <div ref={mirror} className="crew-mirror" aria-hidden="true">
        {draft.text.split(mentionPattern).map((part, at) => at % 2 ? <mark key={at} className="crew-mention">{part}</mark> : <span key={at}>{part}</span>)}{"\n"}
      </div>}
      <textarea ref={field} aria-label={t("chatui.composer.field")} rows={1} onScroll={(event) => { if (mirror.current) mirror.current.scrollTop = event.currentTarget.scrollTop; }} value={draft.text} placeholder={placeholder} readOnly={opening}
        aria-autocomplete="list" aria-controls={trigger ? "crew-suggest" : undefined} aria-activedescendant={trigger && suggestions.length ? `crew-suggest-${index}` : undefined}
        onChange={(event) => { setText(event.target.value); setTrigger(triggerAt(event.target.value, event.target.selectionStart)); }}
        onSelect={(event) => setTrigger(triggerAt(event.currentTarget.value, event.currentTarget.selectionStart))}
        onBlur={() => setTimeout(() => setTrigger(null), 120)}
        onKeyDown={keyDown} onPaste={paste} />
      </div>
      <Nudge id="queue" target={steered ? field.current?.parentElement ?? null : null} when={steered} text={t("discovery.nudgeQueue")} />
      <div className="crew-composer-row">
        <IconButton label={t("chatui.composer.add")} title={t("chatui.composer.addHint")} icon={<Plus size={16} />} aria-expanded={!!plus.anchor} onClick={(event) => toggleAbove(plus, event.currentTarget)} />
        {draft.goal && <span className="crew-mode-chip"><Target size={13} aria-hidden="true" />{t("chatui.composer.goal")}
          <button type="button" aria-label={t("chatui.composer.goalOff")} onClick={() => setDraft((current) => ({ ...current, goal: false }))}><X size={12} /></button></span>}
        {chatEffort.chip}
        {/* The model is the turn's: it is locked while this chat's turn runs. */}
        <span title={running ? t("chatActions.modelLocked") : chosenModel ? t("chatui.composer.ownModel") : t("chatui.composer.usesModel", { name: props.name })}>
          <ModelPicker models={props.models} promotionStatus="ready" value={chosenModel ?? ""} onChange={(id) => pickModel(id || null)} disabled={!props.models.length || running}
            inherit={{ label: t("chatui.composer.botModel", { name: props.name }), model: props.botModel }} side="above" variant="chip" triggerClassName="crew-chip model-trigger" label={t("chatui.composer.model")} /></span>
        {context.percent !== null && context.percent > 0 && <ContextRing percent={context.percent} expanded={!!gauge.anchor} onClick={(event) => toggleAbove(gauge, event.currentTarget)} />}
        {chips.map((chip) => <span key={chip.key} className="crew-mode-chip crew-feature-chip" title={chip.title ?? chip.label}>{chip.icon}<span className="truncate">{chip.label}</span>
          <button type="button" aria-label={t("slots.chip.remove", { label: chip.label })} onClick={chip.remove}><X size={12} /></button></span>)}
        <ComposerMenuContext.Provider value={accessoryMenu}>{props.accessories}</ComposerMenuContext.Provider>
        <div className="min-w-0 flex-1 truncate px-1 text-[12px] text-muted" role="status">{problem ? <span className="text-danger">{problem}</span> : compacting ? t("chatActions.compacting") : props.status}</div>
        {/* One button in the send slot: Stop while the bot works and the box is empty, Send (steer or queue) once there is something to send. */}
        {working && !hasContent ? <IconButton size={32} className="composer-stop" label={t("chatui.composer.stop")} title={t("chatui.composer.stopHint")} onClick={props.stop}
          icon={<Square size={11} className="fill-current" strokeWidth={0} />} />
        : <span className="crew-send-group">
          <IconButton size={32} className="composer-send" label={working ? (running && steerDefault ? t("chatui.composer.steerHint") : t("chatui.composer.queueMessage")) : t("chatui.message.send")} disabled={!sendable}
            title={working ? (running && steerDefault ? t("chatui.composer.sendsSteer") : t("chatui.composer.sendsQueue")) : t("chatui.message.send")} onClick={() => void submit("auto")}
            icon={working && !(running && steerDefault) ? <Clock size={15} /> : <ArrowUp size={16} strokeWidth={2.2} />} />
          {working && <IconButton size={32} className="composer-send crew-send-more" label={t("chatui.composer.moreWays")} title={t("chatui.composer.moreWaysHint", { mod: MOD })} disabled={!sendable} aria-expanded={!!follow.anchor}
            onClick={(event) => toggleAbove(follow, event.currentTarget.parentElement!)} icon={<ChevronDown size={13} />} />}
        </span>}
      </div>
    </div>
    {plus.anchor && <Menu label={t("chatui.composer.add")} anchor={plus.anchor} close={plus.close} side="above" entries={plusEntries} />}
    {follow.anchor && <Menu label={t("chatui.composer.sendOptions")} anchor={follow.anchor} close={follow.close} align="end" side="above" entries={followEntries} />}
    {gauge.anchor && <Menu label={t("chatui.composer.contextMenu")} anchor={gauge.anchor} close={gauge.close} side="above" align="end" entries={contextEntries} />}
  </div>;
}
