import { readFile, realpath, stat } from "node:fs/promises";
import { isAbsolute, relative, resolve } from "node:path";
import { MAX_BLURB, type CrewBot, type CrewBotDraft } from "../../shared.js";
import type { CrewFeatureContext, CrewRunPlan } from "../crew-features/types.js";
import { projectFolder } from "./team-tools.js";
import { runningShell } from "../crew-features/shell/index.js";
import { notifyRules, type NotifyRule } from "../crew-features/shell/settings.js";
import { saveBotVoiceFromApp } from "../crew-features/voice.js";

/**
 * The fields `propose_profile` may change besides role and personality: the name, the one-line title,
 * a picture the bot made in its working folder, the working folder (one the person already chose), when
 * it notifies the person and whether its replies are spoken.
 * The tool's approval is the person's review; nothing applies before they allow it.
 */

const PICTURE_MAX_BYTES = 280_000;
export const PROFILE_FIELDS = {
  name: { type: "string", description: "A new name, up to 40 characters." },
  title: { type: "string", description: `One line about the bot shown beside its name, up to ${MAX_BLURB} characters.` },
  picture: { type: "string", description: "A PNG or JPEG file in your working folder to use as the bot's picture." },
  folder: { type: "string", description: "A project folder the person already gave a bot or channel, for the bot's new threads." },
  notifications: { type: "string", enum: ["all", "needs-you", "off"], description: "When the bot notifies the person: every reply, only when it needs them, or never." },
  speak_replies: { type: "boolean", description: "Whether the app speaks the bot's replies aloud as they arrive." },
} as const;

/** The settings other features own (notifications: the shell; spoken replies: voice), checked before anything is saved. */
export function profileSettings(args: Record<string, unknown>): { notify?: NotifyRule; readAloud?: boolean } {
  const result: { notify?: NotifyRule; readAloud?: boolean } = {};
  if (args.notifications !== undefined) {
    if (!notifyRules.includes(args.notifications as NotifyRule)) throw new Error("notifications is all, needs-you or off.");
    result.notify = args.notifications as NotifyRule;
  }
  if (args.speak_replies !== undefined) {
    if (typeof args.speak_replies !== "boolean") throw new Error("speak_replies is true or false.");
    result.readAloud = args.speak_replies;
  }
  return result;
}

/** Applies those settings through the features that own them, as their own controls would. */
export async function applyProfileSettings(bot: CrewBot, settings: { notify?: NotifyRule; readAloud?: boolean }): Promise<void> {
  if (settings.notify !== undefined) {
    const shell = runningShell();
    if (!shell) throw new Error("Notifications cannot be changed right now.");
    await shell.setNotifyRule({ kind: "bot", id: bot.id }, settings.notify);
  }
  if (settings.readAloud !== undefined && !await saveBotVoiceFromApp(bot.id, { readAloud: settings.readAloud })) throw new Error("Spoken replies cannot be changed right now.");
}

export const hasProfileField = (args: Record<string, unknown>) => Object.keys(PROFILE_FIELDS).some((key) => args[key] !== undefined);

/** A picture file of the conversation's folder as a data URL: PNG or JPEG only, never outside the folder. */
async function picture(ctx: CrewFeatureContext, plan: CrewRunPlan, value: unknown): Promise<string> {
  if (typeof value !== "string" || !value.trim()) throw new Error("picture is a file name in your working folder.");
  const root = await realpath(await ctx.workingDirectory(plan.conversationId));
  const path = await realpath(resolve(root, value.trim())).catch(() => { throw new Error(`There is no file "${value}" in your working folder.`); });
  const inside = relative(root, path);
  if (!inside || inside.startsWith("..") || isAbsolute(inside)) throw new Error("The picture must be a file in your working folder.");
  if ((await stat(path)).size > PICTURE_MAX_BYTES) throw new Error("The picture is too large; keep it under 280 KB.");
  const bytes = await readFile(path);
  const type = bytes.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])) ? "png" : bytes[0] === 0xff && bytes[1] === 0xd8 ? "jpeg" : null;
  if (!type) throw new Error("The picture must be a PNG or JPEG file.");
  return `data:image/${type};base64,${bytes.toString("base64")}`;
}

/** The draft a profile proposal saves: the bot as it is with the proposed fields changed. */
export async function proposedProfile(ctx: CrewFeatureContext, plan: CrewRunPlan, bot: CrewBot, args: Record<string, unknown>): Promise<CrewBotDraft> {
  const name = args.name === undefined ? bot.name : String(args.name).replace(/\s+/g, " ").trim().slice(0, 40);
  if (!name) throw new Error("A bot needs a name.");
  const settings: Partial<CrewBot["settings"]> = {
    ...(args.title !== undefined ? { blurb: String(args.title).replace(/\s+/g, " ").trim().slice(0, MAX_BLURB) } : {}),
    ...(args.folder !== undefined ? { folder: projectFolder(ctx.roster(), args.folder) } : {}),
  };
  return {
    name,
    role: args.role === undefined ? bot.role : String(args.role).trim().slice(0, 80),
    personality: args.personality === undefined ? bot.personality : String(args.personality).trim().slice(0, 4000),
    model: bot.model, color: bot.color,
    ...(args.picture !== undefined ? { avatar: { kind: "image" as const, dataUrl: await picture(ctx, plan, args.picture) } } : {}),
    ...(Object.keys(settings).length ? { settings } : {}),
  };
}
