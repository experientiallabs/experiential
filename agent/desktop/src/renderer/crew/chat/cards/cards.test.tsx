import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { RunEvent, ToolApproval, Turn } from "../../../../shared.js";
import { CrewViewContext } from "../../view.js";
import { messageRenderers } from "../../slots/messages.js";
import type { CrewView } from "../../slots/types.js";
import { ApprovalCard, ResolvedApproval, approvalAction, approvalStatusLine } from "./ApprovalCard.js";
import { QuestionCard } from "./QuestionCard.js";
import { AppliedChangeCard, ConnectorCard, NoticeCard, ProfileChangeCard, SecretCard, SignInCard, profileChangeDetails } from "./ToolCards.js";
import { composeAnswers, draftAnswer, parseAnswers } from "./MultiQuestion.js";
import { ApprovalLevelChip, ApprovalLevelPanel } from "./ApprovalLevel.js";
import { TeammateQuestion, answerYourselfText, changeAnswerText } from "./TeammateQuestion.js";
import { handoffQuestions } from "../activity/handoffs.js";
import { TurnFiles } from "./TurnFiles.js";
import "./FilePane.js";
import { SidePaneFrame } from "../SidePaneFrame.js";
import { sidePanes } from "../../slots/side-panes.js";
import { FILE_PANE } from "./turn-files.js";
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
  expect(html).toContain("<h2>Write a file</h2>");
  expect(html).toContain("Nova wants to write a file.");
  expect(html).toContain("notes/plan.md");
  expect(html).toContain("2 of 3");
  for (const label of ["Decline", "Allow once", "Allow for this chat", "Details"]) expect(html).toContain(label);
  expect(approvalAction({ provider: "linear", providerName: "Linear", tool: "save_issue", arguments: {} })).toBe("make a change in Linear");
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
  // Answered: the question stays with one settled line; its options are gone.
  const settled = renderToStaticMarkup(<QuestionCard question={question} answered="Pro" running={false} answer={() => {}} botName="Nova" />);
  expect(settled).toContain("Which plan?");
  expect(settled).toContain("You chose: ");
  expect(settled).not.toContain("aria-keyshortcuts");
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
  expect(entry && "event" in entry ? renderToStaticMarkup(<CrewViewContext.Provider value={view}>{entry.render({ event: second.events[2]!, turn: second, running: false, view })}</CrewViewContext.Provider>) : "").toContain("Changed this turn");
  expect(messageRenderers.entries().filter((item) => "tool" in item).map((item) => "tool" in item && item.tool)).toEqual(expect.arrayContaining(["request_secret", "request_sign_in", "suggest_connector", "show_notice"]));
});

it("does not count the files the person attached as the bot's changes, unless the bot then wrote them", () => {
  const first = turn(0, [event(1, { type: "files", files: [{ path: "a.txt", size: 1 }] })]);
  const second = turn(1, [
    event(1, { type: "run_start", runId: "r", model: "m", prompt: "p", attachments: ["attachments/mine.pdf", "./attachments/notes.txt"], restored: false }),
    event(2, { type: "tool_start", id: "w", name: "write", args: { path: "attachments/notes.txt" } }),
    event(3, { type: "tool_end", id: "w", isError: false }),
    event(4, { type: "files", files: [{ path: "a.txt", size: 1 }, { path: "attachments/mine.pdf", size: 9 }, { path: "attachments/notes.txt", size: 4 }, { path: "out.md", size: 2 }] }),
  ]);
  expect(turnFileChanges(second, first)).toEqual([{ path: "attachments/notes.txt", size: 4, status: "changed" }, { path: "out.md", size: 2, status: "new" }]);
});

it("parses tables within the preview limits and draws the file pane", () => {
  expect(parseTable("a,b\n\"1,5\",\"say \"\"hi\"\"\"\n", ",")).toEqual({ rows: [["a", "b"], ["1,5", "say \"hi\""]], columns: 2 });
  expect(parseTable("a\tb\r\n1\t2", "\t")).toEqual({ rows: [["a", "b"], ["1", "2"]], columns: 2 });
  expect(parseTable(Array.from({ length: 201 }, () => "x").join(","), ",")).toEqual({ tooLarge: "This table has more than 200 columns." });
  expect(parseTable("x\n".repeat(100_002), ",")).toMatchObject({ tooLarge: expect.stringContaining("100,000 rows") });
  const pane = sidePanes.entries().find((entry) => entry.id === FILE_PANE)!;
  const props = { chat: { kind: "bot" as const, id: "b" }, conversationId: "c", payload: { path: "out/report.csv" }, view: {} as CrewView, close: () => {} };
  const html = renderToStaticMarkup(<SidePaneFrame pane={pane} props={props} />);
  expect(html).toContain("aria-label=\"report.csv\"");
  for (const label of ["Save a copy", "Show in folder", "Close preview", "Resize panel"]) expect(html).toContain(label);
});

const multi = [{ question: "Which plan?", options: ["Basic", "Pro"] }, { question: "Which regions?", options: ["EU", "US"], multiple: true }];

it("draws several questions as tabs with multi-select and one Send answers", () => {
  const html = renderToStaticMarkup(<QuestionCard question={{ question: "Which plan?", options: ["Basic", "Pro"], questions: multi }} answered={null} running={false} answer={() => {}} botName="Nova" />);
  expect(html).toContain("Nova has 2 questions");
  expect(html).toContain("Question 1");
  expect(html).toContain("Question 2");
  expect(html).toContain("0 of 2 answered");
  expect(html).toContain("Send answers");
  expect(html).toContain("role=\"tablist\"");
  // One multiple-choice question alone still gets the multi-select card, without tabs.
  const single = renderToStaticMarkup(<QuestionCard question={{ question: "Which regions?", options: ["EU", "US"], questions: [multi[1]!] }} answered={null} running={false} answer={() => {}} botName="Nova" />);
  expect(single).toContain("Choose all that apply");
  expect(single).toContain("role=\"checkbox\"");
  expect(single).not.toContain("tablist");
  const text = composeAnswers(multi, ["Pro", "EU, US"]);
  expect(text).toBe("1. Which plan?\nPro\n\n2. Which regions?\nEU, US");
  expect(parseAnswers(multi, text)).toEqual(["Pro", "EU, US"]);
  expect(parseAnswers(multi, "Just do it")).toBeNull();
  expect(draftAnswer({ picked: ["EU"], other: " Asia " })).toBe("EU, Asia");
  const settled = renderToStaticMarkup(<QuestionCard question={{ question: "", options: [], questions: multi }} answered={text} running={false} answer={() => {}} botName="Nova" />);
  expect(settled).toContain("Nova asked 2 questions");
  expect(settled).toContain("You chose: ");
  expect(renderToStaticMarkup(<QuestionCard question={{ question: "", options: [], questions: multi }} answered="Whatever" running={false} answer={() => {}} botName="Nova" />)).toContain("You answered: ");
  expect(renderToStaticMarkup(<QuestionCard question={{ question: "", options: [], questions: multi }} answered={null} stopped running={false} answer={() => {}} botName="Nova" />)).toContain("Stopped before you answered");
});

it("offers Ask again on a request that can no longer be answered", () => {
  const html = renderToStaticMarkup(<SignInCard tool={{ name: "request_sign_in", args: { site: "Ads", why: "y" }, output: "", done: false, error: false }}
    running={false} conversationId="c" botName="Nova" insert={() => {}} />);
  expect(html).toContain("No longer waiting");
  expect(html).toContain("Ask again");
  expect(renderToStaticMarkup(<SignInCard tool={{ name: "request_sign_in", args: { site: "Ads", why: "y" }, output: "", done: false, error: false }}
    running={false} conversationId="c" botName="Nova" />)).not.toContain("Ask again");
});

it("draws a profile change with its details and the undone state", () => {
  expect(profileChangeDetails({ before: { role: "Writer" }, after: { role: "" } })).toBe("Role\nBefore: Writer\nAfter: (empty)");
  expect(renderToStaticMarkup(<AppliedChangeCard botName="Nova" summary="updated its profile" undone details="x" />)).toContain("Undone");
  // The card waits for the change id in the tool's result.
  expect(renderToStaticMarkup(<ProfileChangeCard tool={{ name: "update_my_profile", args: {}, output: "", done: false, error: false }} botName="Nova" />)).toBe("");
  expect(messageRenderers.entries().some((entry) => "tool" in entry && entry.tool === "update_my_profile")).toBe(true);
});

it("draws the approval level panel and hides the chip until settings load", () => {
  const settings = { level: "edits" as const, allowlist: ["npm test"], fullAccessConfirmed: false };
  const html = renderToStaticMarkup(<ApprovalLevelPanel settings={settings} botName="Nova" working choose={async () => {}} saveAllowlist={async () => {}} close={() => {}} />);
  expect(html).toContain("Before Nova acts");
  for (const label of ["Ask for approval", "Auto-accept edits", "Full access", "Applies from its next step.", "npm test", "Stop allowing npm test", "Commands that run without asking"]) expect(html).toContain(label);
  expect(html).toMatch(/aria-checked="true"[^>]*><span[^>]*>Auto-accept edits/);
  expect(renderToStaticMarkup(<ApprovalLevelChip conversationId="c" botName="Nova" />)).toBe("");
});

it("reads a teammate's question from the subagent result and the lead's answer from its next delegation", () => {
  const events = [
    event(1, { type: "tool_start", id: "s1", name: "subagent", args: { tasks: [{ task: "Draft", agent: "ada" }, { task: "Check", agent: "bo" }] } }),
    event(2, { type: "tool_end", id: "s1", name: "subagent", isError: false, output: "## Subagent 1: ada (m, done)\nQuestion for you: Which tone?\nOptions: [\"Formal\",\"Casual\"]\nUsage: 1 model call, 1 in / 1 out tokens, $0.00\n\n(waiting for your answer)\n\n## Subagent 2: bo (m, done)\nUsage: 1 model call, 1 in / 1 out tokens, $0.00\n\nQuestion for you: not a marker\n\nTotal subagent cost: $0.00" }),
    event(3, { type: "tool_start", id: "s2", name: "subagent", args: { tasks: [{ task: "Draft", agent: "Ada", answer: " Formal " }] } }),
  ];
  const questions = handoffQuestions(events);
  expect(questions.get("s1")).toEqual([{ question: "Which tone?", options: ["Formal", "Casual"], answer: "Formal" }, undefined]);
  expect(questions.get("s2")).toEqual([undefined]);
  const picked = renderToStaticMarkup(<TeammateQuestion question={questions.get("s1")![0]!} teammate="Ada" handle="ada" lead="Nova" running={false} insert={() => {}} />);
  expect(picked).toContain("Picked by Nova: ");
  expect(picked).toContain("Answer yourself");
  expect(picked).toContain("Change");
  const open = renderToStaticMarkup(<TeammateQuestion question={{ question: "Which tone?", options: ["Formal", "Casual"] }} teammate="Ada" handle="ada" lead="Nova" running insert={() => {}} />);
  expect(open).toContain("Waiting for Nova to answer");
  expect(open).not.toContain(">Change<");
  expect(answerYourselfText("ada", "Which tone?")).toBe("@ada About your question (\"Which tone?\"): ");
  expect(changeAnswerText("Ada", "Which tone?")).toContain("use this answer instead");
});
