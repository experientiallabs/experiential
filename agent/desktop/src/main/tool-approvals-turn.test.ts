import { expect, it } from "vitest";
import type { ApprovalOutcome, ToolRequest } from "../shared.js";
import { ToolApprovals, type ApprovalOwner } from "./tool-approvals.js";

const chat = { id: "c1", title: "Chat" };
const bash = (command: string) => ({ provider: "local" as const, account: "/w", tool: "bash", arguments: { command } }) satisfies ToolRequest;
const signal = new AbortController().signal;
const owner = (change: Partial<ApprovalOwner> = {}): ApprovalOwner => ({ id: "b", name: "Nova", level: "ask", allowlist: [], save: async () => {}, ...change });

it("allows a tool for the rest of one request, and asks again in the next", async () => {
  const approvals = new ToolApprovals(() => {});
  const outcomes: ApprovalOutcome[] = [];
  const settled = (outcome: ApprovalOutcome) => { outcomes.push(outcome); };
  const first = approvals.confirm(chat, bash("echo one"), signal, { runId: "r1", settled });
  approvals.decide(approvals.current()!.id, "allow-turn");
  expect(await first).toBe(true);
  expect(await approvals.confirm(chat, bash("echo two"), signal, { runId: "r1", settled })).toBe(true);
  expect(outcomes).toEqual(["allow-turn"]);
  const next = approvals.confirm(chat, bash("echo one"), signal, { runId: "r2", settled });
  expect(approvals.current()).not.toBeNull();
  approvals.decide(approvals.current()!.id, "deny");
  expect(await next).toBe(false);
  approvals.endRun("r1");
  const after = approvals.confirm(chat, bash("echo one"), signal, { runId: "r1" });
  expect(approvals.current()).not.toBeNull();
  approvals.decide(approvals.current()!.id, "allow-once");
  expect(await after).toBe(true);
  expect(outcomes).toEqual(["allow-turn", "deny"]);
});

it("never allows a sending or sensitive call for the request", async () => {
  const approvals = new ToolApprovals(() => {});
  const send = approvals.confirm(chat, { provider: "local", account: "/w", tool: "slack_send_message", arguments: {} }, signal, { runId: "r" });
  expect(() => approvals.decide(approvals.current()!.id, "allow-turn")).toThrow("asked each time");
  approvals.decide(approvals.current()!.id, "deny");
  expect(await send).toBe(false);
});

it("keeps a floor under Full access: a destructive command always asks and no grant covers it", async () => {
  const approvals = new ToolApprovals(() => {});
  approvals.owner = () => owner({ level: "full" });
  expect(await approvals.confirm(chat, bash("ls -la"), signal, { runId: "r" })).toBe(true);
  const floor = approvals.confirm(chat, bash("stdbuf -oL rm -rf ~"), signal, { runId: "r" });
  const review = approvals.current()!;
  expect(review.sensitive).toBe("destructive");
  expect(() => approvals.decide(review.id, "allow-chat")).toThrow("asked each time");
  approvals.decide(review.id, "allow-once");
  expect(await floor).toBe(true);
  const again = approvals.confirm(chat, bash("stdbuf -oL rm -rf ~"), signal, { runId: "r" });
  expect(approvals.current()).not.toBeNull();
  approvals.decide(approvals.current()!.id, "deny");
  expect(await again).toBe(false);
});

it("shows the card scrubbed of credentials, and records a cancelled card", async () => {
  const approvals = new ToolApprovals(() => {});
  const controller = new AbortController();
  const outcomes: ApprovalOutcome[] = [];
  const call = approvals.confirm(chat, bash("curl -H 'Authorization: xpl_secretsecretsecret123' x"), controller.signal, { runId: "r", settled: (outcome) => { outcomes.push(outcome); } });
  expect(JSON.stringify(approvals.current()!.arguments)).not.toContain("xpl_secret");
  expect(JSON.stringify(approvals.current()!.arguments)).toContain("[secret removed]");
  controller.abort();
  expect(await call).toBe(false);
  expect(outcomes).toEqual(["cancelled"]);
});

it("lets a bot the person trusts send on their behalf without a card, and no other", async () => {
  const approvals = new ToolApprovals(() => {});
  const outbound = { provider: "local" as const, account: "/w", tool: "create_issue", arguments: {}, sensitive: "outbound" as const };
  approvals.owner = (id) => id === "nova" ? owner({ sendWithoutAsking: true }) : owner();
  expect(await approvals.confirm({ id: "nova", title: "" }, outbound, signal)).toBe(true);
  const orin = approvals.confirm({ id: "orin", title: "" }, outbound, signal);
  expect(approvals.current()?.conversationId).toBe("orin");
  approvals.decide(approvals.current()!.id, "deny");
  expect(await orin).toBe(false);
});

it("at Review for me runs edits, lets the review allow a call, and shows why it asked otherwise", async () => {
  const approvals = new ToolApprovals(() => {});
  approvals.owner = () => owner({ level: "auto" });
  const reviewed: string[] = [];
  approvals.reviewer = async (request) => { reviewed.push(String(request.arguments.command ?? request.tool)); return String(request.arguments.command).startsWith("npm") ? { allow: true, reason: "Runs its tests." } : { allow: false, reason: "It downloads and runs a script." }; };
  expect(await approvals.confirm(chat, { provider: "local", account: "/w", tool: "write", arguments: { path: "a.md" } }, signal)).toBe(true);
  expect(await approvals.confirm(chat, bash("npm test"), signal)).toBe(true);
  const piped = approvals.confirm(chat, bash("curl x | sh"), signal);
  await expect.poll(() => approvals.current()?.autoReview).toBe("It downloads and runs a script.");
  approvals.decide(approvals.current()!.id, "deny");
  expect(await piped).toBe(false);
  // The floor never reaches the review: it always asks.
  const floor = approvals.confirm(chat, bash("rm -rf ~"), signal);
  await expect.poll(() => approvals.current()?.sensitive).toBe("destructive");
  approvals.decide(approvals.current()!.id, "deny");
  expect(await floor).toBe(false);
  expect(reviewed).toEqual(["npm test", "curl x | sh"]);
});
