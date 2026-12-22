import { randomUUID } from "node:crypto";
import type { CrewTool } from "../types.js";
import { loginUrl, type LoginInfo, type LoginVault } from "./logins.js";

/** A bot's request to save a login, as the chat's secure card shows it. The values never come back to the bot. */
export interface LoginRequest { id: string; conversationId: string; botName: string; site: string; host: string; username: string | null; reason: string; createdAt: number }

const WAIT_MS = 15 * 60_000;

/**
 * Login cards in chats (`request_login`): the bot names the site and why; the person types the
 * username, password and an optional 2FA key on the card, which saves them into the login vault.
 * The bot learns only that a login for the host was saved, and fills it with browser_fill_login.
 */
export class LoginRequests {
  private pending = new Map<string, { request: LoginRequest; finish(info: LoginInfo | null): void }>();
  constructor(private readonly vault: () => LoginVault, private readonly changed: (conversationId: string) => void) {}

  /** Waiting requests: of one conversation, or of every one (the Inbox). */
  list(conversationId?: unknown): LoginRequest[] {
    return [...this.pending.values()].map((entry) => entry.request).filter((request) => conversationId === undefined || request.conversationId === conversationId);
  }

  /** The person filled the card: saves the login (marked "Saved from a chat") and lets the bot continue. */
  async submit(id: unknown, draft: unknown): Promise<LoginInfo> {
    const entry = typeof id === "string" ? this.pending.get(id) : undefined;
    if (!entry) throw new Error("logins.error.notWaiting");
    const value = (draft ?? {}) as { username?: unknown; password?: unknown; totpKey?: unknown; exactHost?: unknown };
    const info = await this.vault().save({ site: entry.request.site, username: typeof value.username === "string" ? value.username : null,
      password: typeof value.password === "string" ? value.password : "", totpKey: typeof value.totpKey === "string" && value.totpKey.trim() ? value.totpKey : null,
      ...(typeof value.exactHost === "boolean" ? { exactHost: value.exactHost } : {}) }, "chat");
    entry.finish(info);
    return info;
  }
  decline(id: unknown): void { if (typeof id === "string") this.pending.get(id)?.finish(null); }

  tool(): CrewTool {
    return {
      name: "request_login", approval: "never",
      description: "Ask the user to save a website login (username, password and an optional 2FA key) on a secure card in this chat, never in a message. You never see the password or key; once saved, browser_fill_login fills it on that site's sign-in page in your browser. Use it when a site needs a login the user has not saved.",
      parameters: { type: "object", additionalProperties: false, required: ["site", "why"], properties: {
        site: { type: "string", description: "The site's sign-in page address, such as https://app.example.com/login." },
        username: { type: "string", description: "The username or email to suggest, when you know it." },
        why: { type: "string", description: "One sentence on what you need the login for." },
      } },
      run: (args, { plan, signal }) => {
        const url = (() => { try { return loginUrl(args.site); } catch { throw new Error("Give the site's https sign-in page address."); } })();
        const reason = typeof args.why === "string" ? args.why.trim().slice(0, 500) : "";
        if (!reason) throw new Error("Say in one sentence what you need the login for.");
        const request: LoginRequest = { id: randomUUID(), conversationId: plan.conversationId, botName: plan.speaker.name, site: `${url.origin}${url.pathname}`, host: url.host,
          username: typeof args.username === "string" && args.username.trim() ? args.username.trim().slice(0, 320) : null, reason, createdAt: Date.now() };
        return new Promise<string>((resolve, reject) => {
          const done = () => { clearTimeout(timer); signal.removeEventListener("abort", aborted); this.pending.delete(request.id); this.changed(request.conversationId); };
          const aborted = () => { done(); reject(new Error("The login request was cancelled.")); };
          const timer = setTimeout(() => { done(); resolve(`The user did not save a login for ${request.host} within 15 minutes.`); }, WAIT_MS);
          signal.addEventListener("abort", aborted, { once: true });
          this.pending.set(request.id, { request, finish: (info) => {
            done();
            resolve(info ? `Saved. The user saved a login for ${info.host}${info.username ? ` (${info.username})` : ""}${info.hasTotp ? " with a 2FA key" : ""}. Open its sign-in page and call browser_fill_login; you never see the password.`
              : `The user chose not to save a login for ${request.host}. Continue another way or ask them.`);
          } });
          this.changed(request.conversationId);
        });
      },
    };
  }
}
