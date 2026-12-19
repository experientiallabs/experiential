// Throwaway critic tour, part A: onboarding, shell, chats, composer. Not for commit.
import { test, expect } from "@playwright/test";
import { allow, box, burst, esc, freshRoot, gatewayUp, idle, launch, nav, openChat, say, seedCrew, setCounter, settle, shot, size, step } from "./zz-crit-lib.js";

test("A", async () => {
  test.setTimeout(900_000);
  setCounter(0);
  const root = await freshRoot();
  const gateway = await gatewayUp();
  const { app, page } = await launch("crew", root, gateway);
  try {
    await step("onboarding", async () => { await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible(); await shot(page, app, "crew-onboarding", "Build your crew (first run)", { narrow: true }); });
    await step("seed", () => seedCrew(page));
    await step("channel-empty", async () => { await openChat(page, "Launch team"); await shot(page, app, "channel-ready", "Launch team channel, freshly created", { narrow: true }); });
    await step("bot-empty", async () => { await openChat(page, "Ada"); await shot(page, app, "bot-empty", "A new bot's empty chat (Ada)"); });

    // Nova: approval, markdown reply, board card, memory, ask_user, error.
    await step("nova-approval", async () => {
      await openChat(page, "Nova");
      gateway.script([{ calls: [{ name: "write", arguments: { path: "plan.md", content: "# Launch plan\n\n- Beta: week 1\n- Launch: week 2\n" } }] },
        { text: "## Plan drafted\nI wrote **plan.md** with three milestones.\n\n| Week | Goal | Owner |\n| --- | --- | --- |\n| 1 | Private beta | Nova |\n| 2 | Public launch | Wren |\n| 3 | Retro | Orin |\n\n```ts\nexport const launch = new Date(\"2027-01-12\");\n```\n\nNext I can open a board card for each milestone." }]);
      await say(page, "Draft a short launch plan in plan.md");
      await page.getByRole("region", { name: "Tool approval" }).waitFor({ timeout: 20000 });
      await shot(page, app, "approval-local", "Local tool approval (write file)", { narrow: true });
    });
    await step("nova-reply", async () => { await allow(page); await page.getByText("Plan drafted").waitFor({ timeout: 20000 }); await idle(page); await shot(page, app, "reply-markdown", "Reply with heading, table, code block; file change card", { narrow: true }); });
    await step("nova-cards", async () => {
      gateway.script([{ calls: [{ name: "board_add_card", arguments: { title: "Write the launch post", detail: "Two paragraphs, one screenshot." } }] },
        { calls: [{ name: "memory_update", arguments: { action: "add", text: "Launch date is January 12" } }] },
        { calls: [{ name: "check_back", arguments: { in_minutes: 90, note: "See how the draft went." } }] },
        { text: "Added a card, remembered the date, and I'll check back in 90 minutes." }]);
      await say(page, "Track the launch post on the board and remember the date");
      await settle(page); await page.getByText("check back in 90 minutes").waitFor({ timeout: 25000 });
      await shot(page, app, "cards-board-memory-checkback", "Board card, memory and check-back cards in transcript");
    });
    await step("nova-ask", async () => {
      gateway.script([{ calls: [{ name: "ask_user", arguments: { question: "Which quarter should the report cover?", options: ["Q1", "Q2", "Q3"] } }] }, { text: "Q2 it is." }]);
      await say(page, "Write the quarterly report");
      for (let i = 0; i < 20 && !(await page.getByText("Which quarter should the report cover?").count()); i++) { const r = page.getByRole("region", { name: "Tool approval" }); if (await r.count()) { await shot(page, app, "approval-ask-user", "Approval shown before a question (ask_user)"); await r.getByRole("button", { name: /Allow for this chat|Allow once|^Allow/ }).first().click().catch(() => {}); } await page.waitForTimeout(700); }
      await page.getByText("Which quarter should the report cover?").first().waitFor({ timeout: 20000 });
      await shot(page, app, "ask-user", "Bot asks a question with options");
      await page.getByRole("button", { name: "Q2", exact: true }).first().click().catch(() => {});
      await settle(page);
    });
    await step("nova-queue", async () => {
      gateway.script([{ text: "Working through the checklist now, this takes a moment.", delayMs: 12000 }, { text: "Done with the follow-up." }, { text: "And the second follow-up." }]);
      await say(page, "Go through the release checklist");
      await page.getByRole("button", { name: "Stop", exact: true }).waitFor({ timeout: 10000 });
      await box(page).fill("Also bump the version"); await box(page).press("ControlOrMeta+Enter");
      await box(page).fill("And tag the release"); await box(page).press("ControlOrMeta+Enter");
      await box(page).fill("Skip the changelog for now");
      await shot(page, app, "running-queue", "Running turn with two queued messages and a draft (steer)", { narrow: true });
      await settle(page);
    });
    await step("nova-error", async () => {
      await openChat(page, "Wren");
      gateway.script([{ status: 400, error: "The model rejected this request." }]);
      await say(page, "Write the announcement");
      await page.waitForTimeout(3000);
      await shot(page, app, "error-turn", "Failed turn with Retry (Wren)");
    });
    await step("limits", async () => {
      await openChat(page, "Quinn");
      gateway.script([{ status: 402, error: "Insufficient credits. Add credits to keep going." }]);
      await say(page, "Answer the open tickets");
      await page.waitForTimeout(3000);
      await shot(page, app, "error-credits", "Out of credits / 402 error (Quinn)");
    });

    // Channel with hand-offs.
    await step("channel-handoff", async () => {
      await openChat(page, "Launch team");
      gateway.script([{ calls: [{ name: "subagent", arguments: { tasks: [{ task: "Find three facts about the launch market.", agent: "orin" }, { task: "Draft a two-line announcement.", agent: "wren" }] } }] },
        { text: "Orin's findings: the market grew 18% last year; two competitors shipped; buyers want self-serve." },
        { text: "Wren's draft: Meet Crew. Your team of bots, working together." },
        { text: "Orin and Wren are done. **The market is growing** and Wren drafted the announcement. I'll put both in plan.md." }]);
      await say(page, "Research the market and draft the announcement");
      await settle(page, 40000);
      await page.getByText("I'll put both in plan.md").waitFor({ timeout: 30000 });
      await shot(page, app, "channel-handoffs", "Channel conversation with hand-offs to Orin and Wren", { narrow: true });
    });
    await step("channel-talk", async () => {
      gateway.script([{ calls: [{ name: "talk_to_bot", arguments: { bot: "Orin", text: "Can you check the launch date?" } }] }, { text: "January 12 works, no conflicts." }, { text: "Orin confirmed January 12." }]);
      await say(page, "@Nova double check the date with Orin");
      await settle(page, 40000);
      await shot(page, app, "channel-talk-to-bot", "Bot-to-bot talk in channel");
    });

    // Composer surfaces.
    await step("composer-plus", async () => { await openChat(page, "Nova"); await page.getByRole("button", { name: "Add", exact: true }).first().click(); await shot(page, app, "composer-plus-menu", "Composer + menu"); await esc(page); });
    await step("composer-model", async () => { await page.getByRole("button", { name: /^Model/ }).first().click(); await shot(page, app, "composer-model-picker", "Composer model picker", { narrow: true }); await esc(page); });
    await step("composer-mention", async () => { await openChat(page, "Launch team"); await box(page).fill("@"); await page.waitForTimeout(500); await shot(page, app, "composer-mention", "@ mention menu in a channel"); await box(page).fill(""); await esc(page, 1); });
    await step("composer-slash", async () => { await openChat(page, "Nova"); await box(page).fill("/"); await page.waitForTimeout(500); await shot(page, app, "composer-slash", "Slash command menu"); await box(page).fill(""); await esc(page, 1); });
    await step("composer-paste", async () => {
      await box(page).focus();
      await page.evaluate(() => { const t = "line of a long log output that keeps going\n".repeat(400); const dt = new DataTransfer(); dt.setData("text/plain", t); document.activeElement!.dispatchEvent(new ClipboardEvent("paste", { clipboardData: dt, bubbles: true, cancelable: true })); });
      await page.waitForTimeout(800); await box(page).fill("Summarize this log");
      await shot(page, app, "composer-attachment", "Long paste becomes an attachment chip");
      await box(page).fill("");
    });

    // Sidebar surfaces.
    await step("sidebar-new", async () => { await nav(page).getByRole("button", { name: "New", exact: true }).click(); await shot(page, app, "sidebar-new-menu", "Sidebar + (New) menu"); await esc(page); });
    await step("sidebar-bot-ctx", async () => { await nav(page).getByRole("button", { name: "Nova actions" }).click(); await shot(page, app, "sidebar-bot-menu", "Bot row actions menu"); await esc(page); });
    await step("sidebar-channel-ctx", async () => { await nav(page).getByRole("button", { name: "Launch team actions" }).click(); await shot(page, app, "sidebar-channel-menu", "Channel row actions menu"); await esc(page); });
    await step("sidebar-rightclick", async () => { await nav(page).getByRole("button", { name: "Orin", exact: true }).click({ button: "right" }); await page.waitForTimeout(300); await shot(page, app, "sidebar-context-menu", "Right-click context menu on a bot row"); await esc(page); });
    await step("sidebar-search", async () => { await nav(page).getByRole("searchbox", { name: "Search" }).fill("launch"); await page.waitForTimeout(900); await shot(page, app, "sidebar-search", "Sidebar search for 'launch'"); await nav(page).getByRole("searchbox", { name: "Search" }).fill(""); await esc(page, 1); });

    // Palette, shortcuts, find.
    await step("palette", async () => { await page.keyboard.press("ControlOrMeta+K"); await page.getByRole("dialog", { name: "Command palette" }).waitFor(); await shot(page, app, "command-palette", "Command palette (empty query)", { narrow: true }); await page.keyboard.type("set"); await shot(page, app, "command-palette-query", "Command palette filtered 'set'"); await esc(page); });
    await step("shortcuts", async () => { await page.keyboard.press("ControlOrMeta+/"); await page.getByRole("dialog", { name: "Keyboard shortcuts" }).waitFor(); await shot(page, app, "shortcuts-sheet", "Keyboard shortcuts sheet"); await esc(page); });
    await step("find", async () => { await openChat(page, "Nova"); await page.keyboard.press("ControlOrMeta+F"); await page.waitForTimeout(300); await page.keyboard.type("plan"); await shot(page, app, "find-bar", "Find in chat"); await esc(page); });

    // Home and Inbox.
    await step("home", async () => { await nav(page).getByRole("button", { name: "Home", exact: true }).click(); await shot(page, app, "home", "Crew Home", { narrow: true }); });
    await step("inbox", async () => { await nav(page).getByRole("button", { name: /^Inbox/ }).click(); await shot(page, app, "inbox", "Inbox", { narrow: true }); });
    await step("inbox-row", async () => { const rows = page.locator(".crew-inbox-row, [role=listitem] button").first(); await rows.click(); await shot(page, app, "inbox-reading", "Inbox item opened"); });

    // Dialogs.
    await step("new-bot", async () => { await nav(page).getByRole("button", { name: "New", exact: true }).click(); await page.getByRole("menuitem", { name: "New bot", exact: true }).click(); await page.getByRole("dialog", { name: "New bot" }).waitFor(); await shot(page, app, "dialog-new-bot", "New bot dialog", { narrow: true }); });
    await step("new-bot-start", async () => { await page.getByRole("dialog", { name: "New bot" }).getByRole("button", { name: /^Start from/ }).click(); await shot(page, app, "dialog-new-bot-start-from", "New bot: Start from menu"); await esc(page, 3); });
    await step("new-channel", async () => { await nav(page).getByRole("button", { name: "New", exact: true }).click(); await page.getByRole("menuitem", { name: "New channel", exact: true }).click(); await page.getByRole("dialog", { name: "New channel" }).waitFor(); await shot(page, app, "dialog-new-channel", "New channel dialog"); await esc(page, 2); });
    await step("import", async () => { await nav(page).getByRole("button", { name: "New", exact: true }).click(); await page.getByRole("menuitem", { name: /^Import/ }).click(); await page.getByRole("dialog", { name: "Import" }).waitFor(); await shot(page, app, "dialog-import", "Import dialog"); await esc(page, 2); });
    await step("confirm-delete", async () => { await nav(page).getByRole("button", { name: "Quinn actions" }).click(); await page.getByRole("menuitem", { name: /^Delete/ }).click(); await page.waitForTimeout(400); await shot(page, app, "dialog-confirm-delete", "Confirm delete bot"); await esc(page, 2); });
    await step("toast", async () => { await nav(page).getByRole("button", { name: "Quinn actions" }).click(); await page.getByRole("menuitem", { name: /^Archive/ }).click(); await page.waitForTimeout(300); await shot(page, app, "toast-archive", "Toast after archiving a bot"); });
    await step("narrow-shell", async () => { await openChat(page, "Launch team"); await shot(page, app, "channel-populated", "Channel populated (wide + narrow)", { narrow: true }); });

    // Interaction quality: hover, focus, transitions, resize, theme switch in Settings.
    await step("hover-row", async () => { await openChat(page, "Nova"); await nav(page).getByRole("button", { name: "Orin", exact: true }).hover(); await shot(page, app, "hover-sidebar-row", "Hover on a sidebar bot row"); });
    await step("hover-message", async () => { await page.getByText("Plan drafted").first().hover(); await page.waitForTimeout(300); await shot(page, app, "hover-message", "Hover on a bot message (actions)"); });
    await step("hover-user-message", async () => { await page.getByText("Draft a short launch plan").first().hover(); await page.waitForTimeout(300); await shot(page, app, "hover-user-message", "Hover on own message"); });
    await step("hover-tooltip", async () => { await page.getByRole("button", { name: /^Call/ }).first().hover(); await page.waitForTimeout(1200); await shot(page, app, "hover-tooltip-call", "Tooltip on header call button"); });
    await step("focus-tab", async () => { await box(page).focus(); for (let i = 0; i < 3; i++) await page.keyboard.press("Tab"); await shot(page, app, "focus-ring-composer", "Keyboard focus after Tab from composer"); await page.keyboard.press("Shift+Tab"); await page.keyboard.press("Shift+Tab"); await page.keyboard.press("Shift+Tab"); await page.keyboard.press("Shift+Tab"); await shot(page, app, "focus-ring-back", "Keyboard focus after Shift+Tab"); });
    await step("focus-sidebar", async () => { await nav(page).getByRole("searchbox", { name: "Search" }).focus(); for (let i = 0; i < 4; i++) await page.keyboard.press("Tab"); await shot(page, app, "focus-ring-sidebar", "Keyboard focus walking the sidebar"); });
    await step("burst-plus", () => burst(page, "composer-plus-open", () => page.getByRole("button", { name: "Add", exact: true }).first().click()));
    await esc(page);
    await step("burst-palette", () => burst(page, "palette-open", () => page.keyboard.press("ControlOrMeta+K")));
    await esc(page);
    await step("burst-panel", () => burst(page, "panel-toggle", () => page.getByRole("button", { name: /Hide workspace|Show workspace/ }).first().click(), [0, 60, 120, 200, 350, 600]));
    await page.getByRole("button", { name: /Show workspace/ }).first().click().catch(() => {});
    await step("burst-chat-switch", () => burst(page, "chat-switch", () => nav(page).getByRole("button", { name: "Launch team", exact: true }).click(), [0, 40, 100, 200, 400]));
    await step("burst-settings", () => burst(page, "settings-open", () => app.evaluate(({ Menu }) => Menu.getApplicationMenu()!.getMenuItemById("settings")!.click())));
    await step("theme-dark-via-settings", async () => {
      const dlg = page.getByRole("dialog", { name: "Settings" }); await dlg.waitFor();
      await burst(page, "theme-switch-dark", () => dlg.getByRole("radio", { name: "Dark" }).or(dlg.getByRole("button", { name: "Dark", exact: true })).first().click(), [0, 80, 200, 500]);
      await esc(page, 2); await page.waitForTimeout(300);
      await page.screenshot({ path: "/Users/silen/.explabs-ops/desktop-ui/critic/round1/shots/theme-dark-from-settings-channel.png" });
      await app.evaluate(({ Menu }) => Menu.getApplicationMenu()!.getMenuItemById("settings")!.click());
      await page.getByRole("dialog", { name: "Settings" }).getByRole("radio", { name: "System" }).or(page.getByRole("dialog", { name: "Settings" }).getByRole("button", { name: "System", exact: true })).first().click();
      await esc(page, 2);
    });
    for (const [w, h] of [[1200, 800], [1000, 760], [820, 700], [700, 640]] as const) await step(`resize-${w}`, async () => { await size(app, w, h); await page.waitForTimeout(500); await page.screenshot({ path: `/Users/silen/.explabs-ops/desktop-ui/critic/round1/shots/resize-${w}x${h}-channel.png` }); });
    await size(app, 1440, 900);
    await step("scroll-up", async () => { await page.getByRole("log", { name: "Conversation" }).hover(); await page.mouse.wheel(0, -600); await page.waitForTimeout(500); await shot(page, app, "scroll-up-jump", "Scrolled up in a conversation (jump-to-latest affordance)"); });
  } finally {
    await app.close().catch(() => {}); await gateway.close();
  }
});
