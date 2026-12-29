import type { CustomServerSpec } from "../../connector-spec.js";
import type { CrewAppServices } from "../crew-features/services.js";
import type { CrewRunPlan, CrewTool } from "../crew-features/types.js";
import type { AssignmentBook } from "./assignments.js";
import { CREDENTIAL_ID, handleOf, type CredentialVault } from "./credential-vault.js";
import { checkPublicServerUrl, type Lookup } from "./public-address.js";

/** The connector directory's add, when the app has it; an added server is saved switched off. */
export type AddCustomServer = (spec: CustomServerSpec, options: { enabled: boolean; addedBy?: "bot" }) => Promise<unknown>;

const text = (value: unknown, field: string, limit: number): string => {
  if (typeof value !== "string" || !value.trim()) throw new Error(`Give "${field}".`);
  if (value.length > limit) throw new Error(`"${field}" is longer than ${limit} characters.`);
  return value.trim();
};
const optional = (value: unknown, field: string, limit: number) => value === undefined || value === null || value === "" ? undefined : text(value, field, limit);
const stringMap = (value: unknown, field: string): Record<string, string> | undefined => {
  if (value === undefined || value === null) return undefined;
  if (typeof value !== "object" || Array.isArray(value) || Object.values(value).some((entry) => typeof entry !== "string")) throw new Error(`"${field}" is an object of text values.`);
  if (Object.keys(value).length > 32) throw new Error(`"${field}" has more than 32 entries.`);
  return value as Record<string, string>;
};

export interface ToolDeps {
  app: CrewAppServices;
  book: AssignmentBook;
  vault: CredentialVault;
  addCustomServer: AddCustomServer | undefined;
  /** Resolves a server's name for the public-address check; the system's DNS when absent. */
  lookup?: Lookup;
}

/**
 * The bot-callable tools over Crew's own data. The list is the same on every run of every chat
 * (in this order), so a conversation's tool list never changes between turns; what a call may do
 * is decided when it is made.
 */
export function assignmentTools(plan: CrewRunPlan, deps: ToolDeps): CrewTool[] {
  const { app, book, vault } = deps;
  const ownSkills = plan.speaker.conversationId;
  return [
    {
      name: "assignment_status",
      description: "Read the hand-offs (subagent tasks) of this chat: with id, one assignment and its result; without, every open one and the 5 most recent that ended in the last 7 days. Statuses: queued, working, needs_input, waiting, done, failed, cancelled.",
      parameters: { type: "object", properties: { id: { type: "string", description: "An assignment id such as as-1f2e..." } }, additionalProperties: false },
      readOnly: true, approval: "never",
      run: (args) => book.status(plan.conversationId, typeof args.id === "string" && args.id.trim() ? args.id : undefined),
    },
    {
      name: "usage_limits",
      description: "Read the user's Experiential account: credits left and each model's daily allowance (used, limit, percent). Read only.",
      parameters: { type: "object", properties: {}, additionalProperties: false },
      readOnly: true, approval: "never",
      run: async () => {
        const usage = await app.accountUsage();
        const balance = usage.balanceCredits === null ? "Credits left: unknown." : `Credits left: ${usage.balanceCredits.toLocaleString("en-US")}.`;
        if (usage.daily === null) return `${balance}\nDaily allowances: unknown (the plan could not be read).`;
        if (!usage.daily.length) return `${balance}\nDaily allowances: none on this plan.`;
        return [balance, "Daily allowances:", ...usage.daily.map((entry) =>
          `- ${entry.model?.name ?? "all models"}: ${entry.used.toLocaleString("en-US")} of ${entry.limit.toLocaleString("en-US")} ${entry.unit} (${Math.round(entry.percent)}% used)`)].join("\n");
      },
    },
    // Skills (skills_list, skill_manage, skill_propose) belong to the skills feature, which stages every change for review.
    {
      name: "mcp_server",
      description: "List the user's MCP servers, or add one the user asked for in their message. An added server is saved turned off: tell the user to turn it on in Settings, Connectors. For a secret in a header or env value, first get a handle with request_credential and write it as {{credential:<id>}}.",
      parameters: { type: "object", properties: {
        action: { type: "string", enum: ["list", "add"] },
        name: { type: "string" },
        transport: { type: "string", enum: ["http", "sse", "stdio"] },
        url: { type: "string", description: "For http and sse: the server's public https URL, as the user wrote it (this computer and private networks are refused: the user adds those)." },
        headers: { type: "object", additionalProperties: { type: "string" } },
        command: { type: "string", description: "For stdio: the program, as the user wrote it." },
        args: { type: "array", items: { type: "string" } },
        env: { type: "object", additionalProperties: { type: "string" } },
      }, required: ["action"], additionalProperties: false },
      run: async (args) => {
        if (args.action === "list") {
          const servers = await app.connectors();
          if (!servers.length) return "No connectors yet.";
          // What this bot may use is its own access, not what the app has connected: say both, so it asks for access instead of working around it.
          const granted = new Set((app.conversation(plan.speaker.conversationId).connectors ?? []).map((entry) => entry.id));
          const state = (server: (typeof servers)[number]) => !server.configured ? "not connected"
            : granted.has(server.id) ? "connected, and you have its tools" : `connected, but not given to you: call request_connector with "${server.name}" to ask for it`;
          return servers.map((server) => `- ${server.label ?? server.name}${server.custom ? " (custom)" : ""}: ${state(server)}${server.url ? `, ${server.url}` : ""}`).join("\n");
        }
        if (args.action !== "add") throw new Error("Use action list or add.");
        if (!deps.addCustomServer) throw new Error("This version of the app cannot add MCP servers from a chat. Add it in Settings, Connectors.");
        return addServer(plan, args, deps.addCustomServer, vault, deps.lookup);
      },
    },
    {
      name: "request_credential",
      description: "Ask the user for a secret (an API key, a token, a password) on a secure card in this chat. The secret is encrypted on this computer and never shown to you: you get a handle, credential:<credential_id>, to use as {{credential:<credential_id>}} in an MCP server's headers or env. Never ask for secrets in chat text.",
      parameters: { type: "object", properties: {
        credential_id: { type: "string", description: "A stable name such as github_token: lowercase letters, digits, underscores, hyphens." },
        label: { type: "string", description: "What the user is asked for, such as GitHub personal access token." },
        reason: { type: "string", description: "One sentence: why you need it." },
        placeholder: { type: "string", description: "A hint for the field, such as ghp_..." },
        replace: { type: "boolean", description: "Ask again even if this credential is already saved." },
      }, required: ["credential_id", "label", "reason"], additionalProperties: false },
      readOnly: true, approval: "never",
      run: async (args, { signal }) => {
        const credentialId = text(args.credential_id, "credential_id", 48);
        if (!CREDENTIAL_ID.test(credentialId)) throw new Error("credential_id is lowercase letters, digits, underscores or hyphens, starting with a letter.");
        if (args.replace !== true && await vault.has(credentialId)) return `Already saved: use the handle ${handleOf(credentialId)}.`;
        const handle = await vault.ask({ conversationId: plan.conversationId, credentialId, label: text(args.label, "label", 120), reason: text(args.reason, "reason", 300),
          placeholder: optional(args.placeholder, "placeholder", 80) ?? "", botName: plan.speaker.name }, plan.speaker.id, signal);
        return `Saved. Use the handle ${handle}; write it as {{${handle}}} where a connector needs the secret. You cannot read the secret itself.`;
      },
    },
  ];
}

async function addServer(plan: CrewRunPlan, args: Record<string, unknown>, add: AddCustomServer, vault: CredentialVault, lookup?: Lookup): Promise<string> {
  const name = text(args.name, "name", 80);
  const transport = args.transport;
  if (transport !== "http" && transport !== "sse" && transport !== "stdio") throw new Error('Give "transport": http, sse or stdio.');
  const resolve = async (map: Record<string, string> | undefined) => map && Object.fromEntries(await Promise.all(Object.entries(map).map(async ([key, value]) => [key, await vault.resolve(value)] as const)));
  let spec: CustomServerSpec;
  if (transport === "stdio") {
    const command = text(args.command, "command", 500);
    // Only a server the user named can be added, so a web page cannot plant one.
    if (!plan.prompt.includes(command)) throw new Error("Add only a server the user named in their message: its command is not in it. Ask them for it.");
    const list = args.args === undefined ? undefined : Array.isArray(args.args) && args.args.every((entry) => typeof entry === "string") && args.args.length <= 64 ? args.args as string[] : (() => { throw new Error('"args" is a list of text values.'); })();
    spec = { name, transport, command, ...(list ? { args: list } : {}), ...(args.env ? { env: await resolve(stringMap(args.env, "env")) } : {}) };
  } else {
    const url = text(args.url, "url", 2000);
    let parsed: URL;
    try { parsed = new URL(url); } catch { throw new Error(`"${url}" is not a URL.`); }
    if (!plan.prompt.includes(parsed.host)) throw new Error("Add only a server the user named in their message: its address is not in it. Ask them for it.");
    // A bot never points the app at this computer or a private network, even one the user named.
    await checkPublicServerUrl(parsed, lookup);
    spec = { name, transport, url, ...(args.headers ? { headers: await resolve(stringMap(args.headers, "headers")) } : {}) };
  }
  await add(spec, { enabled: false, addedBy: "bot" });
  return `Added the MCP server "${name}". It is saved turned off: ask the user to turn it on in Settings, Connectors.`;
}
