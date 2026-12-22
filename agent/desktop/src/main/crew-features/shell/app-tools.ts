import { LANGUAGES, isLanguagePreference } from "../../../renderer/crew/locales/index.js";
import { appearancePrefs, changeAppearance } from "../appearance/index.js";
import { CHAT_WIDTHS, TEXT_SIZES, THEMES } from "../appearance/prefs.js";
import type { CrewFeatureContext, CrewRunPlan, CrewTool } from "../types.js";
import type { CrewShell } from "./core.js";
import { MAX_SUMMARY, writeBugReport } from "./reports.js";

/** One setting a bot may read and (after the person allows it) change. */
interface AppSetting {
  id: string;
  /** Where the person finds it, in the app's own words. */
  where: string;
  words: string[];
  values: readonly string[];
  get(shell: CrewShell): string;
  set(shell: CrewShell, value: string): Promise<void>;
}

const onOff = ["on", "off"] as const;
const LANGUAGE_VALUES = ["system", ...LANGUAGES.map((language) => language.code)] as const;

/** The settings a bot may change: how the window looks and reads, and whether notifications show. Nothing about money, keys or access. */
export const APP_SETTINGS: readonly AppSetting[] = [
  { id: "theme", where: "Settings > Appearance > Theme", words: ["theme", "color", "dark", "light", "contrast", "look"], values: THEMES.filter((theme) => theme !== "custom"),
    get: () => appearancePrefs().theme, set: async (_shell, value) => { await changeAppearance({ theme: value as typeof THEMES[number] }); } },
  { id: "chat-width", where: "Settings > Appearance > Chat width", words: ["width", "wide", "narrow", "column", "transcript"], values: CHAT_WIDTHS,
    get: () => appearancePrefs().chatWidth, set: async (_shell, value) => { await changeAppearance({ chatWidth: value as typeof CHAT_WIDTHS[number] }); } },
  { id: "text-size", where: "Settings > Appearance > Chat text size", words: ["text", "font", "size", "bigger", "smaller", "large", "small"], values: TEXT_SIZES,
    get: () => appearancePrefs().textSize, set: async (_shell, value) => { await changeAppearance({ textSize: value as typeof TEXT_SIZES[number] }); } },
  { id: "show-steps", where: "Settings > Appearance > Show a reply's steps", words: ["steps", "tools", "details"], values: onOff,
    get: () => appearancePrefs().showSteps ? "on" : "off", set: async (_shell, value) => { await changeAppearance({ showSteps: value === "on" }); } },
  { id: "language", where: "Settings > Language", words: ["language", "translate", ...LANGUAGES.map((language) => language.name.toLowerCase())], values: LANGUAGE_VALUES,
    get: (shell) => shell.settings.language, set: async (shell, value) => { if (!isLanguagePreference(value)) throw new Error("Choose a language Crew ships."); await shell.changeSettings({ language: value }); } },
  { id: "notifications", where: "Settings > Notifications > Show notifications", words: ["notifications", "banners", "alerts"], values: onOff,
    get: (shell) => shell.settings.notifications.enabled ? "on" : "off", set: async (shell, value) => { await shell.changeSettings({ notifications: { enabled: value === "on" } }); } },
  { id: "notification-sound", where: "Settings > Notifications > Play a sound", words: ["sound", "notifications", "quiet", "mute"], values: onOff,
    get: (shell) => shell.settings.notifications.sound ? "on" : "off", set: async (shell, value) => { await shell.changeSettings({ notifications: { sound: value === "on" } }); } },
];

/** Where things are in Crew, for a bot asked "where do I find ...". Our own short guide, matched by words. */
export const APP_GUIDE: readonly { place: string; text: string; words: string[] }[] = [
  { place: "Workspace > Board", text: "The team's shared board of cards: work in progress, waiting and done, with who owns each.", words: ["board", "cards", "tasks", "kanban", "todo"] },
  { place: "Workspace > Files", text: "Every file the bots made or were given, by bot and channel.", words: ["files", "documents", "attachments"] },
  { place: "Workspace > Automations", text: "Routines that run on a schedule or when something happens, and their runs.", words: ["automations", "routines", "schedule", "cron", "triggers"] },
  { place: "Workspace > Skills", text: "The skill library: skills every bot or one bot can use, and proposals waiting for review.", words: ["skills", "library", "procedures"] },
  { place: "Inbox", text: "What waits on the person: questions, approvals, sign-ins and finished work, with filters.", words: ["inbox", "questions", "approvals", "waiting"] },
  { place: "Settings > Usage", text: "Credits used by period, by bot and model, each run, spend caps and the CSV export.", words: ["usage", "credits", "spend", "cost", "cap", "budget"] },
  { place: "Settings > Notifications", text: "Which notifications show, their sound, and a test banner.", words: ["notifications", "sound", "banners"] },
  { place: "Settings > Appearance", text: "Theme, chat width, text size, font and the window frame.", words: ["appearance", "theme", "width", "font", "dark"] },
  { place: "Settings > Privacy and data", text: "Secrets and website logins the bots may use, and the data folder.", words: ["secrets", "vault", "passwords", "logins", "privacy"] },
  { place: "Settings > Diagnostics", text: "The app's recent events, bug reports kept on this computer, and a diagnostics export.", words: ["diagnostics", "logs", "bug", "report", "problem"] },
  { place: "A bot's settings > History", text: "Each change to the bot's instructions, profile, model and settings, with Undo.", words: ["history", "changes", "undo", "instructions"] },
  { place: "A bot's settings > Vault", text: "The secrets and logins this one bot may use.", words: ["vault", "secrets", "bot"] },
  { place: "The sidebar", text: "Bots, channels and their threads; a thread's menu has Pin, Rename, Move to folder and Mark done.", words: ["sidebar", "threads", "folders", "pin", "channels"] },
  { place: "Command palette (Mod+K)", text: "Finds bots, conversations and commands; Mod+/ lists every keyboard shortcut.", words: ["palette", "shortcuts", "keyboard", "search", "commands"] },
];

const matches = (query: string, words: readonly string[], extra: string) => {
  const wanted = query.toLowerCase().split(/\s+/).filter(Boolean);
  const haystack = `${words.join(" ")} ${extra}`.toLowerCase();
  return wanted.every((word) => haystack.includes(word));
};
const describe = (setting: AppSetting, shell: CrewShell) => `${setting.id}: ${setting.get(shell)} (${setting.values.join(", ")}) in ${setting.where}`;

/** A quick check of what Crew needs to work: sign-in, models, notifications, and bots that cannot start. */
async function doctor(shell: CrewShell, ctx: CrewFeatureContext): Promise<string> {
  const status = shell.status();
  const lines: string[] = [];
  const gateway = await ctx.gateway().catch(() => null);
  lines.push(gateway ? "Signed in: yes." : "Signed in: no. Sign in from the account menu at the bottom left.");
  const models = gateway ? await ctx.app.models().catch(() => []) : [];
  lines.push(models.length ? `Models: ${models.length} available.` : "Models: none available. Check the connection, then Refresh connection.");
  lines.push(status.notificationState === "blocked" ? "Notifications: blocked by the system. Allow Crew in the system's notification settings." : `Notifications: ${status.settings.notifications.enabled ? "on" : "off"}.`);
  const held = Object.entries(status.bots).filter(([, bot]) => bot.hold);
  lines.push(held.length ? `Bots that cannot start new work: ${held.map(([id, bot]) => `${ctx.roster().bots.find((entry) => entry.id === id)?.name ?? id} (${bot.hold})`).join(", ")}.` : "Every bot can start work.");
  if (status.held.length) lines.push(`${status.held.length} message${status.held.length === 1 ? "" : "s"} waiting behind a pause or a cap.`);
  return lines.join("\n");
}

/** app_settings and report_bug: what a bot may do for the person inside Crew itself. */
export function appTools(plan: CrewRunPlan, ctx: CrewFeatureContext, shell: () => CrewShell): CrewTool[] {
  return [
    {
      name: "app_settings",
      description: "Crew's own settings and guide. find: settings matching words. get: one setting by id. set: change one (the person approves every change). "
        + "about: where something is in the app, from Crew's guide. doctor: check that sign-in, models, notifications and the bots are ready.",
      parameters: { type: "object", required: ["action"], additionalProperties: false, properties: {
        action: { type: "string", enum: ["find", "get", "set", "about", "doctor"] },
        query: { type: "string", description: "For find and about: words to match." },
        id: { type: "string", description: "For get and set: a setting id from find." },
        value: { type: "string", description: "For set: one of the setting's values." },
      } },
      // Reading is free; every change is asked, on its own card, each time.
      approval: (args) => args.action === "set" ? "app-settings" : "never",
      run: async (args) => {
        const query = typeof args.query === "string" ? args.query.slice(0, 200) : "";
        const setting = () => {
          const found = APP_SETTINGS.find((entry) => entry.id === args.id);
          if (!found) throw new Error(`There is no setting ${String(args.id)} a bot can change. Use action find.`);
          return found;
        };
        switch (args.action) {
          case "find": {
            const found = APP_SETTINGS.filter((entry) => !query || matches(query, entry.words, `${entry.id} ${entry.where}`));
            return found.length ? found.map((entry) => describe(entry, shell())).join("\n") : "No setting a bot can change matches. Use action about to find where it is.";
          }
          case "get": return describe(setting(), shell());
          case "set": {
            const entry = setting();
            const value = typeof args.value === "string" ? args.value.trim() : "";
            if (!entry.values.includes(value)) throw new Error(`${entry.id} takes one of: ${entry.values.join(", ")}.`);
            await entry.set(shell(), value);
            return `Set ${entry.id} to ${value}.`;
          }
          case "about": {
            const found = APP_GUIDE.filter((entry) => matches(query, entry.words, `${entry.place} ${entry.text}`));
            return found.length ? found.slice(0, 5).map((entry) => `${entry.place}: ${entry.text}`).join("\n") : "Crew's guide has nothing on that. Say what you were looking for in other words.";
          }
          case "doctor": return doctor(shell(), ctx);
          default: throw new Error("Use one of: find, get, set, about, doctor.");
        }
      },
    },
    {
      name: "report_bug",
      description: "When the person reports a problem with Crew itself: saves a bug report on this computer with your short summary and the app's diagnostics "
        + "(never message text, keys or secret values). The person finds it in Settings > Diagnostics; nothing is sent anywhere.",
      parameters: { type: "object", required: ["summary"], additionalProperties: false, properties: {
        summary: { type: "string", description: `What went wrong and how to make it happen again, at most ${MAX_SUMMARY.toLocaleString("en-US")} characters. No private details.` },
      } },
      approval: "never",
      run: async (args) => {
        const summary = typeof args.summary === "string" ? args.summary.trim() : "";
        if (!summary) throw new Error("Give a short summary of the problem.");
        const running = shell();
        const report = await writeBugReport(ctx.dataDir, { summary, bot: plan.speaker.name, diagnostics: await running.diagnostics(), hide: (text) => running.vault.hide(text) });
        running.log.add("info", "report", "A bot saved a bug report.");
        ctx.emit("changed");
        return `Saved the bug report ${report.name}. The person finds it in Settings > Diagnostics, under Bug reports.`;
      },
    },
  ];
}
