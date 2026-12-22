/** Each running runner process and the conversation it works in, for Diagnostics' process list (service.ts keeps it). */
export const runnerPids = new Map<number, string>();
export function runnerProcesses(): { pid: number; conversationId: string }[] { return [...runnerPids].map(([pid, conversationId]) => ({ pid, conversationId })); }
