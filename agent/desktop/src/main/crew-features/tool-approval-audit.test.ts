import { readdirSync, readFileSync } from "node:fs";
import { join, relative } from "node:path";
import { expect, it } from "vitest";

/**
 * Every Crew tool that runs without asking, and why. A tool that can send data off this computer is
 * `outbound` (asked every call); one that moves words to other people or chats asks once per chat.
 * The rest stay inside Crew on this computer: they read or change Crew's own data, raise a card the
 * person acts on, or reach only the person themselves. A teammate woken by a post still works under
 * its own approval level, and connector writes it makes are asked as outbound calls.
 * Adding a `never` tool means adding its reason here; the scan below fails otherwise.
 */
const NEVER: Record<string, string> = {
  board_add_card: "Crew's own board", board_list: "reads Crew's board", board_move_card: "Crew's own board", board_update_card: "Crew's own board",
  board_comment: "Crew's own board", problem_retry: "retries a Crew board problem in the app",
  computer_select: "picks the place; every action on the person's Mac asks per kind",
  request_connector: "raises a card; the person connects", request_login: "raises a card; the person signs in",
  data_load: "loads a local file into the bot's own database", data_describe: "reads the bot's database", data_sql: "queries the bot's own database",
  data_show: "shows a table in the chat", data_export: "writes inside the bot's folder (confined)",
  decide: "a judging model call through the same gateway the bot already uses", extract: "a reading model call through the same gateway",
  propose_department_memory: "a proposal the person reviews",
  team_files_list: "reads Crew's team files", team_files_read: "reads Crew's team files", team_files_write: "writes Crew's team files, gated by the bot's own permission",
  crew_show_page: "shows a page from the chat's folder in a sandbox with no network",
  meeting_notes_list: "reads meeting notes", meeting_notes_read: "reads meeting notes", post_meeting_notes: "writes a Crew meeting note",
  meeting_recording_stop: "stops a local recording", what_changed: "reads meeting history", room_plan: "the channel's shared plan in Crew",
  memory_update: "the bot's own memory", memory_recall: "reads memory", memory_log: "the bot's own memory", memory_topic: "the bot's own memory",
  propose_team_memory: "a proposal the person reviews", session_search: "reads transcripts", session_read: "reads transcripts",
  crew_share: "export returns text; import only opens the person's review of a link they typed",
  usage_read: "reads spend", secrets_list: "names only, never values",
  notifications_unread: "reads Crew's own notifications", notifications_mark_read: "marks Crew's own news notifications read; needs-you ones stay",
  skill_propose: "a staged change the person reviews", skill_manage: "a staged change the person reviews", skills_list: "reads skills",
  skill_teammates: "switches a shared skill for a lead's own teammates within the person's setting; the person's Off wins",
  swarm: "its card asks first: nothing runs until the person presses Run", rename_thread: "renames a Crew thread", set_main_thread: "a Crew thread setting", list_threads: "reads threads", list_models: "reads the catalog",
  message_person: "reaches only the person, in their own Inbox",
  show_widget: "shows a widget in the chat", attach_file: "shows a file from the bot's folder", send_voice_note: "plays to the person in the chat",
  EDIT_TOOL: "edits a saved workflow in Crew",
  assignment_status: "reads", usage_limits: "reads", request_credential: "raises a secure card; the value is encrypted and never shown to the bot",
  "AUTOMATION_TOOLS.info": "reads", "AUTOMATION_TOOLS.trigger": "schedules the bot; its runs ask as any run, and a script runs only after the person approves its source",
  "AUTOMATION_TOOLS.remove": "deletes an automation, with undo", "AUTOMATION_TOOLS.checkBack": "a follow-up turn later",
  "AUTOMATION_TOOLS.listWaits": "reads", "AUTOMATION_TOOLS.goalProgress": "a line in the chat", "AUTOMATION_TOOLS.goalDone": "ends a goal",
  "AUTOMATION_TOOLS.cancelWait": "stops a wait", "AUTOMATION_TOOLS.event": "starts the person's own event automations, which run as any run (deduplicated by id)",
  browser_request_sign_in: "raises a card; the person signs in", browser_view_picture: "reads a picture already shared",
  request_secret: "raises a secure card; the value is encrypted and never shown to the bot", request_sign_in: "raises a card",
  suggest_connector: "raises a card", show_notice: "a line in the chat",
  sandbox_exec_status: "reads", computer_displays: "reads", computer_wait: "waits", request_hand_off: "the person takes the screen", computer_view_frame: "reads a frame already captured",
  close_thread: "a Crew thread", list_rooms: "reads", list_room_targets: "reads", chat_folders: "the bot's own sidebar folders", report_bug: "a file in the app's own data folder, scrubbed, sent nowhere", show_draft: "a card in the transcript; nothing is sent", react: "a mark on a message in the same channel; wakes nobody",
  list_bots: "reads", list_team_setup: "reads", list_team_library: "reads",
  start_thread: "a thread in the same channel or the bot's own chat, read by its members or the bot only", post_to_thread: "a line into the same channel",
  retry_thread: "retries a Crew thread", coordination_status: "reads",
};

/** The tools a dynamic approval decides per call, and the rule. */
const DYNAMIC: Record<string, string> = {
  RUN_TOOL: "first-use to start a run (the app then writes its saved files and runs its saved commands in the chat's folder); never to resume one",
  "AUTOMATION_TOOLS.waitUntil": "outbound for a URL (fetched from this computer), never for a file, process or teammate",
  app_settings: "asked every time for set (it changes the app); never for reading a setting, the guide or the setup check",
};

function sources(dir: string): string[] {
  return readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) return sources(path);
    return /\.ts$/.test(entry.name) && !/\.(test|fixture)\.ts$/.test(entry.name) ? [path] : [];
  });
}

/** Each `approval:` in Crew's host code with the tool name declared nearest before it (or just after). */
function approvals(): { file: string; name: string; value: string }[] {
  const root = join(__dirname, "..");
  return sources(root).flatMap((file) => {
    const text = readFileSync(file, "utf8");
    return [...text.matchAll(/approval:\s*("never"|"first-use"|"outbound"|\(args\))/g)].map((match) => {
      const before = [...text.slice(Math.max(0, match.index - 3000), match.index).matchAll(/\bname:\s*(?:"([a-z_]+)"|([A-Z][A-Za-z_]*(?:\.[A-Za-z]+)?))\s*,/g)].at(-1);
      const after = /\bname:\s*(?:"([a-z_]+)"|([A-Z][A-Za-z_]*(?:\.[A-Za-z]+)?))\s*,/.exec(text.slice(match.index, match.index + 400));
      const found = before ?? after;
      return { file: relative(root, file), name: found ? found[1] ?? found[2]! : "?", value: match[1]!.replaceAll('"', "") };
    });
  });
}

it("justifies every Crew tool that runs without asking, and gates the outbound ones", () => {
  const all = approvals().filter((entry) => !entry.file.includes("hello.fixture"));
  const never = all.filter((entry) => entry.value === "never");
  expect(never.filter((entry) => entry.name === "?")).toEqual([]);
  expect(never.filter((entry) => !Object.hasOwn(NEVER, entry.name))).toEqual([]);
  expect(all.filter((entry) => entry.value === "(args)").map((entry) => entry.name).sort()).toEqual(Object.keys(DYNAMIC).sort());
  // The tools that send data off the computer or into another channel are never in the list above.
  for (const name of ["secrets_run", "post_to_room", "AUTOMATION_TOOLS.waitUntil"]) expect(Object.hasOwn(NEVER, name), name).toBe(false);
  expect(all.find((entry) => entry.name === "secrets_run")?.value).toBe("outbound");
  expect(all.find((entry) => entry.name === "post_to_room")?.value).toBe("first-use");
});
