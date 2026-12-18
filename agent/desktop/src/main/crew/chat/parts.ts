import type { CrewFeatureContext, CrewHandler, CrewRunPlan, CrewTool } from "../../crew-features/types.js";

/**
 * A slice of the chat feature kept in its own file (web content, cards): handlers that join the
 * `chat` feature's IPC actions, and optionally tools, instructions and a start hook.
 */
export interface ChatPart {
  handlers: Record<string, CrewHandler>;
  tools?(plan: CrewRunPlan, ctx: CrewFeatureContext): CrewTool[];
  instructions?(plan: CrewRunPlan, ctx: CrewFeatureContext): string | undefined;
  onReady?(ctx: CrewFeatureContext): void | Promise<void>;
}
