import { createElement, type ReactNode } from "react";
import { Archive, Eraser, Gauge, GitFork, Layers, MessageCircleQuestion, NotebookPen, Sparkles, SquarePlus, Target, Trash2 } from "lucide-react";
import { t } from "../locales/use-locale.js";

/** What the message box's built-in commands do; the chat supplies each action. */
export interface CommandContext {
  /** Clears the model's context for the next message; `text` (if any) is sent as that message. */
  startFresh(text: string): Promise<void>;
  compact(): Promise<void>;
  /** Forks the conversation from its latest reply. */
  fork(): Promise<void>;
  /** Asks a question in a side conversation that is not added to this chat. */
  sideQuestion(text: string): Promise<void>;
  openContext(): void;
  /** Turns on "Work until done" for the next message. */
  goal(text: string): Promise<void>;
  /** Sends one of the chat's prepared requests (interview, skill review, swarm). */
  prompt(kind: "setup" | "refine" | "swarm", text: string): Promise<void>;
  busy: boolean;
  hasReply: boolean;
  /** Archives or deletes the open thread (a bot's thread that is not its main conversation); absent elsewhere. */
  thread?: { archive(): Promise<void>; remove(): Promise<void> };
}

export interface BuiltinCommand {
  name: string;
  description: string;
  icon: ReactNode;
  /** Picking it leaves "/name " in the field for the text that follows. */
  takesText?: boolean;
  hidden?: boolean;
  run(text: string): Promise<void>;
}

const icon = (component: typeof Target) => createElement(component, { size: 15 });

/** Built-in commands, shown when "/" is the first character of the message. */
export function builtinCommands(context: CommandContext, name: string): BuiltinCommand[] {
  return [
    { name: "goal", description: t("chatui.command.goal", { name }), icon: icon(Target), takesText: true, run: (text) => context.goal(text) },
    { name: "fork", description: t("chatui.command.fork"), icon: icon(GitFork), hidden: !context.hasReply || context.busy, run: () => context.fork() },
    { name: "btw", description: t("chatui.command.btw"), icon: icon(MessageCircleQuestion), takesText: true, hidden: !context.hasReply, run: (text) => context.sideQuestion(text) },
    { name: "new", description: t("chatui.command.new"), icon: icon(SquarePlus), takesText: true, hidden: context.busy, run: (text) => context.startFresh(text) },
    { name: "compact", description: t("chatui.command.compact"), icon: icon(Eraser), hidden: context.busy || !context.hasReply, run: () => context.compact() },
    { name: "context", description: t("chatui.command.context"), icon: icon(Gauge), run: async () => context.openContext() },
    { name: "setup", description: t("chatui.command.setup", { name }), icon: icon(NotebookPen), run: (text) => context.prompt("setup", text) },
    { name: "refine", description: t("chatui.command.refine"), icon: icon(Sparkles), hidden: !context.hasReply, run: (text) => context.prompt("refine", text) },
    { name: "archive", description: t("chatActions.command.archive"), icon: icon(Archive), hidden: !context.thread || context.busy, run: () => context.thread!.archive() },
    { name: "delete", description: t("chatActions.command.delete"), icon: icon(Trash2), hidden: !context.thread || context.busy, run: () => context.thread!.remove() },
    { name: "swarm", description: t("chatui.command.swarm"), icon: icon(Layers), takesText: true, run: (text) => context.prompt("swarm", text) },
  ];
}

/** How a skill review's message starts: the transcript finds the review's turns by it. */
export const REFINE_START = "Review this conversation and improve your skills";

/** The messages behind the prepared requests. */
export function preparedPrompt(kind: "setup" | "refine" | "swarm", text: string, name: string): string {
  switch (kind) {
    case "setup":
      return `Interview me to set yourself up. Ask one short question at a time with ask_user (what I want you for, how I like answers, what you should never do), at most six. Then write your personality and standing instructions as one block I can paste into your profile.${text ? `\n\nStart from this: ${text}` : ""}`;
    case "refine":
      return `${REFINE_START}: where a skill was missing, wrong or slow, write or update a skill file with what you learned. Tell me in one list what changed, or say "Nothing to change".${text ? `\n\nFocus on: ${text}` : ""}`;
    case "swarm":
      if (!text.trim()) throw new Error(t("chatui.command.swarmNeedsText"));
      return `Split this job into 2 to 8 independent parts and run them at once with the swarm tool (one part per item, each self-contained, with the instructions every part needs), then merge the results into one answer for me:\n\n${text}`;
    default:
      return name;
  }
}
