/** The message that runs a saved workflow: `/name key=value key="two words"`; blank values keep the saved ones. */
export function runCommand(name: string, values: Readonly<Record<string, string>>): string {
  const args = Object.entries(values).flatMap(([key, value]) => {
    const text = value.trim();
    if (!text) return [];
    return [`${key}=${/^[^\s"'=]+$/.test(text) ? text : JSON.stringify(text)}`];
  });
  return [`/${name}`, ...args].join(" ");
}

/**
 * S14: the message that resumes a stopped run. The bot needs the run token, so it stays in the sent
 * text; the transcript draws it as "Continue from <step>" (`parseResume`), never the raw token.
 */
export const resumeText = (step: string, token: string): string => `Go on with the run from ${JSON.stringify(step)}: resume run ${token}.`;
/** The step a resume message continues from, or null when the text is anything else. */
export function parseResume(text: string): string | null {
  const match = /^Go on with the run from ("(?:[^"\\]|\\.)*"): resume run wr-[A-Za-z0-9]+\.$/.exec(text.trim());
  if (!match) return null;
  try { return JSON.parse(match[1]!) as string; } catch { return null; }
}
