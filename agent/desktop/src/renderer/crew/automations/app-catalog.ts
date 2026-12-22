/**
 * GP-58 (O-1: mail and calendar triggers are built on the person's own connectors): the events an
 * app-event routine can wait for, named in words, from the connector's read-only tools. A tool that
 * lists messages offers "When a new message arrives"; one that lists events, "When a new event
 * appears". Picking one needs no arguments: the routine checks the tool with none. Pure.
 */
export type AppEventKind = "new-message" | "new-event";
export interface AppEventChoice { kind: AppEventKind; tool: string }

const PATTERNS: readonly [AppEventKind, RegExp][] = [
  ["new-message", /(?:^|[_.-])(?:list_|search_|recent_|latest_|unread_|new_)?(?:messages?|emails?|mail|inbox|threads)$/i],
  ["new-event", /(?:^|[_.-])(?:list_|upcoming_|search_)?(?:events|calendar|meetings)$/i],
];

/** At most one choice of each kind: the first tool that matches. */
export function appEventChoices(tools: readonly { name: string }[]): AppEventChoice[] {
  return PATTERNS.flatMap(([kind, pattern]) => {
    const tool = tools.find((entry) => pattern.test(entry.name));
    return tool ? [{ kind, tool: tool.name }] : [];
  });
}
