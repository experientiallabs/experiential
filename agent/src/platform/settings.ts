/** Environment setting shared by the interactive CLI and desktop app. */
export const PLATFORM_TOOLS_ENV = "EXP_CODE_PLATFORM_TOOLS";

/** Enable read-only Platform tools by default in an interactive session. */
export function platformToolsEnabled(env: NodeJS.ProcessEnv): boolean {
  const value = env[PLATFORM_TOOLS_ENV]?.trim().toLowerCase() ?? "";
  return !["0", "false", "off", "no"].includes(value);
}
