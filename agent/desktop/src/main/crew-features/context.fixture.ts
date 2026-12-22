import { missingServices } from "./services.js";
import type { CrewFeatureContext, CrewToolResult } from "./types.js";

/**
 * The context members a feature test does not exercise, each failing loudly if called. Spread it
 * first and override what the test needs: `{ ...unusedContext(), id: "shell", ... }`.
 */
/** A tool result's text (a tool may also return pictures beside it). */
export const textOf = (result: string | CrewToolResult): string => typeof result === "string" ? result : result.text;

export function unusedContext(): Omit<CrewFeatureContext, "id" | "dataDir" | "readJson" | "writeJson" | "roster" | "chatFor" | "setExtension" | "emit" | "send"> {
  const unused = (name: string) => () => { throw new Error(`The test context has no ${name}.`); };
  return {
    runTurn: unused("runTurn"), history: async () => [], stop: async () => {}, steer: async () => false, working: () => false, gateway: async () => null,
    newConversation: unused("newConversation"), forkConversation: unused("forkConversation"), deleteConversation: async () => {},
    saveChannel: unused("saveChannel"), saveBot: unused("saveBot"), removeBot: unused("removeBot"),
    app: missingServices, workingDirectory: async () => "/tmp",
    model: () => undefined, localApps: async () => [], stopLocalApp: async () => {}, transcribe: async () => { throw new Error("The test context has no transcribe."); },
    connectorSessions: async () => [], workspace: async () => ({ path: "/tmp", private: true, updatedAt: 0 }),
  };
}
