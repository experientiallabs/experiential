import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { RunEvent, ToolApproval, Turn } from "../../../../shared.js";
import { CrewViewContext } from "../../view.js";
import { messageRenderers } from "../../slots/messages.js";
import type { CrewView } from "../../slots/types.js";
import { ApprovalCard, ResolvedApproval, approvalAction, approvalStatusLine } from "./ApprovalCard.js";
import { QuestionCard } from "./QuestionCard.js";
import { AppliedChangeCard, ConnectorCard, NoticeCard, SecretCard, SignInCard } from "./ToolCards.js";
import { TurnFiles } from "./TurnFiles.js";
import { FilePane } from "./FilePane.js";
import { parseTable } from "./table.js";
import { turnFileChanges } from "./turn-files.js";
import "./register.js";

beforeEach(() => { vi.stubGlobal("window", { desktop: { crew: { invoke: vi.fn(async () => []) }, onEvent: () => () => {}, preview: vi.fn(() => new Promise(() => {})) } }); });
afterEach(() => vi.unstubAllGlobals());

const event = (seq: number, body: Record<string, unknown>) => ({ seq, ts: 0, runId: "r", ...body }) as unknown as RunEvent;
const turn = (index: number, events: RunEvent[]): Turn => ({ id: `t${index}`, index, events });
const review: ToolApproval = { id: "a", conversationId: "c", conversationTitle: "Chat", provider: "local", account: "/work", tool: "write", arguments: { path: "notes/plan.md", content: "x" } };

it("draws an approval with the request whole, its position and three choices", () => {
  const html = renderToStaticMarkup(<ApprovalCard review={review} position={{ index: 2, count: 3 }} botName="Nova" focusComposer={() => {}} decide={async () => {}} />);
  expect(html).toContain("aria-label=\"Tool approval\"");
  expect(html).toContain("<h2>Write file</h2>");
  expect(html).toContain("Nova wants to write a file.");
  expect(html).toContain("notes/plan.md");
  expect(html).toContain("2 of 3");
  for (const label of ["Decline", "Allow once", "Allow for this chat", "Details"]) expect(html).toContain(label);
  expect(approvalAction({ provider: "linear", providerName: "Linear", tool: "save_issue", arguments: {} })).toBe("save issue in Linear");
  expect(approvalStatusLine("expired")).toContain("did not run");
  expect(renderToStaticMarkup(<ResolvedApproval title="Run a shell command" decision="deny" />)).toContain("Declined");
  const swarm = renderToStaticMarkup(<ApprovalCard review={{ ...review, tool: "subagent", arguments: { tasks: [{ agent: "writer", task: "Draft it" }, { task: "Check it" }] } }}
    position={{ index: 1, count: 1 }} botName="Nova" focusComposer={() => {}} decide={async () => {}} />);
  expect(swarm).toContain("2 tasks");
  expect(swarm).toContain("writer");
  expect(swarm).not.toContain("1 of 1");
});

it("draws a question open, answered, and stopped", () => {
  const question = { question: "Which plan?", options: ["Basic", "Pro"] };
  const open = renderToStaticMarkup(<QuestionCard question={question} answered={null} running={false} answer={() => {}} botName="Nova" />);
  expect(open).toContain("Nova has a question");
  expect(open).toContain("aria-keyshortcuts=\"2\"");
  expect(open).toContain("Something else");
  expect(renderToStaticMarkup(<QuestionCard question={question} answered="Pro" running={false} answer={() => {}} botName="Nova" />)).toContain("You chose: ");
  expect(renderToStaticMarkup(<QuestionCard question={question} answered="Neither" running={false} answer={() => {}} botName="Nova" />)).toContain("You answered: ");
  expect(renderToStaticMarkup(<QuestionCard question={question} answered={null} stopped running={false} answer={() => {}} botName="Nova" />)).toContain("Stopped before you answered");
  expect(renderToStaticMarkup(<QuestionCard question={{ question: "x".repeat(400), options: [] }} answered={null} running={false} answer={() => {}} botName="Nova" />)).toContain("Show more");
});

it("draws tool cards from the transcript and their settled states", () => {
  const tool = (name: string, args: Record<string, unknown>, output = "", done = false, error = false) => ({ name, args, output, done, error });
  const secretArgs = { name: "KEY", label: "Stripe key", why: "To read charges" };
  expect(renderToStaticMarkup(<SecretCard tool={tool("request_secret", secretArgs, "Saved. x", true)} running={false} conversationId="c" botName="Nova" />)).toContain("Saved securely as .secrets/KEY");
  expect(renderToStaticMarkup(<SecretCard tool={tool("request_secret", secretArgs, "The user declined. x", true)} running={false} conversationId="c" botName="Nova" />)).toContain("Declined");
  expect(renderToStaticMarkup(<SecretCard tool={tool("request_secret", secretArgs)} running={false} conversationId="c" botName="Nova" />)).toContain("No longer waiting");
  const signIn = renderToStaticMarkup(<SignInCard tool={tool("request_sign_in", { site: "Ads", why: "To pull spend" })} running conversationId="c" botName="Nova" />);
  expect(signIn).toContain("Sign in needed");
  expect(signIn).toContain("Nova needs you to sign in to Ads.");
  expect(renderToStaticMarkup(<ConnectorCard tool={tool("suggest_connector", { connector: "notion", why: "y" }, "Shown.", true)} running={false} conversationId="c" botName="Nova" dismissed={false} dismiss={() => {}} />))
    .toContain("Connect Notion so Nova can work with it directly");
  expect(renderToStaticMarkup(<NoticeCard title="Heads up" body="It is late" dismissed dismiss={() => {}} />)).toBe("");
  expect(renderToStaticMarkup(<AppliedChangeCard botName="Nova" summary="added a skill" undo={async () => {}} />)).toContain("Undo");
});

it("lists the files a turn created or changed, hiding dot folders", () => {
  const first = turn(0, [event(1, { type: "files", files: [{ path: "a.txt", size: 1 }, { path: "b.txt", size: 2 }] })]);
  const second = turn(1, [
    event(1, { type: "tool_start", id: "w", name: "write", args: { path: "./c.md" } }),
    event(2, { type: "tool_end", id: "w", output: "", isError: false }),
    event(3, { type: "files", files: [{ path: "a.txt", size: 1 }, { path: "b.txt", size: 5 }, { path: "c.md", size: 10 }, { path: ".secrets/KEY", size: 4 }] }),
  ]);
  expect(turnFileChanges(second, first)).toEqual([{ path: "b.txt", size: 5, status: "changed" }, { path: "c.md", size: 10, status: "new" }]);
  expect(turnFileChanges(first, undefined).map((file) => file.status)).toEqual(["new", "new"]);
  // An earlier turn without a listing: only the paths the tools named.
  expect(turnFileChanges(second, turn(0, [])).map((file) => file.path)).toEqual(["c.md"]);
  const html = renderToStaticMarkup(<TurnFiles turn={second} conversationId="c" previous={first} />);
  expect(html).toContain("1 created, 1 changed");
  expect(html).toContain("Show in folder");
  const view = { conversationId: "c", turns: [first, second] } as unknown as CrewView;
  const entry = messageRenderers.entries().find((item) => item.id === "card-turn-files");
  expect(entry && "event" in entry ? renderToStaticMarkup(<CrewViewContext.Provider value={view}>{entry.render({ event: second.events[2]!, turn: second, running: false, view })}</CrewViewContext.Provider>) : "").toContain("Files from this turn");
  expect(messageRenderers.entries().filter((item) => "tool" in item).map((item) => "tool" in item && item.tool)).toEqual(expect.arrayContaining(["request_secret", "request_sign_in", "suggest_connector", "show_notice"]));
});

it("parses tables within the preview limits and draws the file pane", () => {
  expect(parseTable("a,b\n\"1,5\",\"say \"\"hi\"\"\"\n", ",")).toEqual({ rows: [["a", "b"], ["1,5", "say \"hi\""]], columns: 2 });
  expect(parseTable("a\tb\r\n1\t2", "\t")).toEqual({ rows: [["a", "b"], ["1", "2"]], columns: 2 });
  expect(parseTable(Array.from({ length: 201 }, () => "x").join(","), ",")).toEqual({ tooLarge: "This table has more than 200 columns." });
  expect(parseTable("x\n".repeat(100_002), ",")).toMatchObject({ tooLarge: expect.stringContaining("100,000 rows") });
  const html = renderToStaticMarkup(<FilePane conversationId="c" path="out/report.csv" onClose={() => {}} />);
  expect(html).toContain("aria-label=\"report.csv beside the chat\"");
  for (const label of ["Save a copy", "Show in folder", "Close", "Resize the file panel"]) expect(html).toContain(label);
});
