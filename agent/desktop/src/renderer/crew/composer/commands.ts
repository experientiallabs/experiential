import { createElement, type ReactNode } from "react";
import { Eraser, Gauge, GitFork, Layers, MessageCircleQuestion, NotebookPen, Sparkles, SquarePlus, Target } from "lucide-react";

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
    { name: "goal", description: `Keep ${name} working until the goal is complete`, icon: icon(Target), takesText: true, run: (text) => context.goal(text) },
    { name: "fork", description: "Fork from the latest reply", icon: icon(GitFork), hidden: !context.hasReply || context.busy, run: () => context.fork() },
    { name: "btw", description: "Ask a side question without adding it to this chat", icon: icon(MessageCircleQuestion), takesText: true, hidden: !context.hasReply, run: (text) => context.sideQuestion(text) },
    { name: "new", description: "Start fresh: earlier messages stay visible but aren't sent", icon: icon(SquarePlus), takesText: true, hidden: context.busy, run: (text) => context.startFresh(text) },
    { name: "compact", description: "Summarize older messages to save context", icon: icon(Eraser), hidden: context.busy || !context.hasReply, run: () => context.compact() },
    { name: "context", description: "See how full the context is", icon: icon(Gauge), run: async () => context.openContext() },
    { name: "setup", description: `Have ${name} interview you and set itself up`, icon: icon(NotebookPen), run: (text) => context.prompt("setup", text) },
    { name: "refine", description: "Review this chat and improve the skills it used", icon: icon(Sparkles), hidden: !context.hasReply, run: (text) => context.prompt("refine", text) },
    { name: "swarm", description: "Run many parts of a job at once, then merge the results", icon: icon(Layers), takesText: true, run: (text) => context.prompt("swarm", text) },
  ];
}

/** The messages behind the prepared requests. */
export function preparedPrompt(kind: "setup" | "refine" | "swarm", text: string, name: string): string {
  switch (kind) {
    case "setup":
      return `Interview me to set yourself up. Ask one short question at a time with ask_user (what I want you for, how I like answers, what you should never do), at most six. Then write your personality and standing instructions as one block I can paste into your profile.${text ? `\n\nStart from this: ${text}` : ""}`;
    case "refine":
      return `Review this conversation and improve your skills: where a skill was missing, wrong or slow, write or update a skill file with what you learned. Tell me in one list what changed, or say "Nothing to change".${text ? `\n\nFocus on: ${text}` : ""}`;
    case "swarm":
      if (!text.trim()) throw new Error(`Describe the job after /swarm, for example "/swarm summarize each file in docs/".`);
      return `Split this job into independent parts and run them at once with the subagent tool (one task per part, each self-contained), then merge the results into one answer for me:\n\n${text}`;
    default:
      return name;
  }
}
