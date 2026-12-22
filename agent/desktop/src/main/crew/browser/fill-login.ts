import type { Locator, Page } from "playwright-core";
import type { CrewRunPlan, CrewTool } from "../../crew-features/types.js";
import { step, type BrowserToolsDeps } from "./tool-kit.js";

/** The saved logins a fill reads: the shell's login vault, injected so the browser never imports it. */
export interface LoginSource {
  matching(pageHost: string, username?: string, botId?: string): Promise<{ id: string; host: string; username: string | null; hasTotp: boolean }[]>;
  secretsFor(id: string, pageHost: string, botId?: string): Promise<{ username: string | null; password: string; totp: string | null }>;
}
export interface FillLoginDeps extends BrowserToolsDeps {
  logins: LoginSource;
  /** A password or code went into the page: bot screenshots wait a minute, as after the user typed one. */
  secretTyped(): void;
}

const VISIBLE = ":visible";
const USERNAME = ['input[autocomplete~="username"]', 'input[autocomplete~="email"]', 'input[type="email"]', 'input[name*="user" i]', 'input[name*="email" i]', 'input[name*="login" i]', 'input[id*="user" i]', 'input[id*="email" i]']
  .map((selector) => `${selector}:not([type="hidden"]):not([type="password"])${VISIBLE}`).join(",");
const PASSWORD = `input[type="password"]${VISIBLE}`;
const CODE = ['[autocomplete~="one-time-code"]', 'input[name*="otp" i]', 'input[name*="totp" i]', 'input[name*="2fa" i]', 'input[id*="otp" i]', 'input[name="code" i]']
  .map((selector) => `${selector}${VISIBLE}`).join(",");

async function first(page: Page, selector: string): Promise<Locator | null> {
  const locator = page.locator(selector).first();
  return await locator.count().catch(() => 0) ? locator : null;
}

/**
 * `browser_fill_login` (A-6119): fills a login the user saved (Settings > Secrets > Logins, or a
 * request_login card) into the sign-in form of the page open in the bot's browser. The login must
 * match the page's address (its site, or only its exact host when the user said so), so a look-alike
 * site gets nothing. Fills the username, the password and, where the page asks, the current 2FA code;
 * only the page's own frame is filled. The bot is told what was filled, never a value.
 */
export function fillLoginTool(plan: CrewRunPlan, deps: FillLoginDeps): CrewTool {
  return {
    name: "browser_fill_login",
    description: "Fill a login the user saved for this site (username, password, and the 2FA code when the page asks for one) into the sign-in form open in your browser. You never see the values. Only fills on the site the login was saved for. If none is saved, call request_login.",
    parameters: { type: "object", additionalProperties: false, properties: {
      username: { type: "string", description: "Which saved username or email to use, when the user saved more than one for this site." },
      submit: { type: "boolean", description: "Press Enter after filling (default true)." },
    } },
    run: (args, { signal }) => step(plan, deps, "browser_fill_login", "Filled a saved login", signal, async (page) => {
      const url = new URL(page.url());
      const local = url.hostname === "localhost" || url.hostname === "127.0.0.1";
      if (url.protocol !== "https:" && !(url.protocol === "http:" && local)) return "This page is not a secure (https) address, so no saved login is filled here.";
      const wanted = typeof args.username === "string" && args.username.trim() ? args.username.trim() : undefined;
      const logins = await deps.logins.matching(url.host, wanted, plan.speaker.id);
      if (!logins.length) {
        // A login the user limited to other bots: say so, so the bot does not ask for a second one.
        if ((await deps.logins.matching(url.host, wanted)).length) return `A login is saved for ${url.host}, but the user has not allowed you to use it. Ask the user to allow you in Settings, Privacy and data, Logins.`;
        return `No login is saved for ${url.host}${wanted ? ` with ${wanted}` : ""}. Call request_login so the user can save one.`;
      }
      if (logins.length > 1) return `More than one login is saved for ${url.host}: ${logins.map((login) => login.username ?? "(no username)").join(", ")}. Call again with username.`;
      const [username, password, code] = [await first(page, USERNAME), await first(page, PASSWORD), await first(page, CODE)];
      if (!username && !password && !code) return "This page has no sign-in field to fill. Open the sign-in page or click its Sign in button first.";
      const secrets = await deps.logins.secretsFor(logins[0]!.id, url.host, plan.speaker.id);
      // The page's address is checked again just before typing: a redirect since must not receive the login.
      if (new URL(page.url()).host !== url.host) return "The page moved to another address before filling, so nothing was filled. Take a new snapshot.";
      const filled: string[] = [];
      let last: Locator | null = null;
      if (username && secrets.username) { await username.fill(secrets.username, { timeout: 7000 }); filled.push("username"); last = username; }
      if (password) { await password.fill(secrets.password, { timeout: 7000 }); filled.push("password"); last = password; }
      if (code && !password) {
        if (!secrets.totp) return `${filled.length ? `Filled the ${filled.join(" and ")}. ` : ""}The page asks for a code, and no 2FA key is saved for this login: call browser_request_sign_in so the user types it.`;
        await code.fill(secrets.totp, { timeout: 7000 }); filled.push("2FA code"); last = code;
      }
      if (!filled.length) return "The page only asks for a username, and this login has none saved. Call browser_request_sign_in.";
      if (filled.some((what) => what !== "username")) deps.secretTyped();
      if (args.submit !== false && last) await last.press("Enter", { timeout: 7000 });
      return `Filled the ${filled.join(" and ")} saved for ${logins[0]!.host}${args.submit !== false ? " and submitted" : ""}.`;
    }),
  };
}
