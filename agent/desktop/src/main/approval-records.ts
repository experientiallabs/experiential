import { randomUUID } from "node:crypto";
import { appendFile, readFile } from "node:fs/promises";
import { join } from "node:path";
import type { ApprovalOutcome, ApprovalRecord, ToolApproval } from "../shared.js";

/** Where a run keeps the approvals answered during it, one JSON line each. */
export const APPROVALS_FILE = "approvals.jsonl";
const OUTCOMES: readonly ApprovalOutcome[] = ["allow-chat", "allow-once", "allow-turn", "allow-always", "deny", "expired", "cancelled"];
/** The most records a turn keeps on screen. */
const MAX_RECORDS = 200;

/** The settled record of a shown approval; its arguments are the card's, already scrubbed. */
export function approvalRecord(review: ToolApproval, outcome: ApprovalOutcome, at = Date.now()): ApprovalRecord {
  return { id: randomUUID(), provider: review.provider, ...review.providerName ? { providerName: review.providerName } : {}, tool: review.tool, arguments: review.arguments, outcome, at };
}

export async function appendApprovalRecord(runDirectory: string, record: ApprovalRecord): Promise<void> {
  await appendFile(join(runDirectory, APPROVALS_FILE), `${JSON.stringify(record)}\n`, { mode: 0o600 });
}

/** A run's approval records; a missing or unreadable file has none, and a broken line is skipped. */
export async function readApprovalRecords(runDirectory: string): Promise<ApprovalRecord[]> {
  const text = await readFile(join(runDirectory, APPROVALS_FILE), "utf8").catch(() => "");
  const records: ApprovalRecord[] = [];
  for (const line of text.split("\n")) {
    if (!line.trim()) continue;
    try {
      const value = JSON.parse(line) as Partial<ApprovalRecord>;
      if (typeof value.id === "string" && typeof value.tool === "string" && typeof value.provider === "string" && OUTCOMES.includes(value.outcome as ApprovalOutcome)
        && value.arguments && typeof value.arguments === "object" && typeof value.at === "number") records.push(value as ApprovalRecord);
    } catch { /* A line cut by a crash is skipped. */ }
  }
  return records.slice(-MAX_RECORDS);
}
