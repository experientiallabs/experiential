import { permitsTool, type ToolPolicy } from "../../../src/runner/tool-policy.js";
import type { ConnectorSession } from "./connector-tools.js";

/**
 * Host tools a run may list before the provider's tool-count limit (128 on most routes) leaves
 * too little room for exp-code's own tools, which are never trimmed.
 */
export const HOST_TOOL_BUDGET = 100;

/** Where a refused call is written. */
export type PolicyLog = (line: string) => void;
const defaultLog: PolicyLog = (line) => console.warn(line);

/**
 * The run's host tools (connectors' and Crew features') under its tool policy: tools the policy
 * removes are left out of the listing, and a call to one is refused again at call time, with a
 * log line, in case a stale model names it anyway.
 */
export function applyToolPolicy(sessions: ConnectorSession[], policy: ToolPolicy | undefined, log: PolicyLog = defaultLog): ConnectorSession[] {
  if (!policy) return sessions;
  // A session with nothing left stays in the list, so it still closes with the run.
  return sessions.map((session) => guarded(session, session.tools.filter((tool) => permitsTool(policy, tool)), policy, log));
}

function guarded(session: ConnectorSession, tools: ConnectorSession["tools"], policy: ToolPolicy, log: PolicyLog): ConnectorSession {
  const listed = new Map(session.tools.map((tool) => [tool.name, tool]));
  return {
    // Keeps what else the session offers (search wrapping for big servers, MCP App resources).
    ...(session.wrappable ? { wrappable: true } : {}),
    ...(session.appResource ? { appResource: session.appResource.bind(session) } : {}),
    ...(session.readResource ? { readResource: session.readResource.bind(session) } : {}),
    tools,
    close: () => session.close(),
    async call(name, args, signal, confirm, context) {
      const tool = listed.get(name);
      if (!tool || !permitsTool(policy, tool)) {
        log(`exp-code: refused a call to ${name}: this bot's tool settings do not allow it.`);
        throw new Error(`The tool ${name} is turned off for this bot.`);
      }
      return session.call(name, args, signal, confirm, context);
    },
  };
}

/**
 * Trims the host tools to the budget when there are more: each session lists at most its fair
 * share (a session under its share gives the rest to the others), keeping its tools in order.
 */
export function capHostTools(sessions: ConnectorSession[], budget = HOST_TOOL_BUDGET): ConnectorSession[] {
  const total = sessions.reduce((sum, session) => sum + session.tools.length, 0);
  if (total <= budget) return sessions;
  const allowance = new Map<ConnectorSession, number>();
  let left = budget;
  let open = [...sessions].sort((a, b) => a.tools.length - b.tools.length);
  while (open.length) {
    const share = Math.floor(left / open.length);
    const small = open.filter((session) => session.tools.length <= share);
    if (!small.length) {
      open.forEach((session, index) => allowance.set(session, share + (index < left - share * open.length ? 1 : 0)));
      break;
    }
    for (const session of small) { allowance.set(session, session.tools.length); left -= session.tools.length; }
    open = open.filter((session) => !small.includes(session));
  }
  return sessions.map((session) => {
    const keep = allowance.get(session) ?? session.tools.length;
    return keep >= session.tools.length ? session : { ...session, tools: session.tools.slice(0, keep), call: session.call.bind(session), close: session.close.bind(session) };
  });
}
