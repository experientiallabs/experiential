/**
 * Remote MCP servers offered in Settings → Connectors. Each entry is a vendor-operated Streamable HTTP
 * endpoint that any MCP client can use: it either needs no sign-in or supports MCP OAuth with dynamic
 * client registration, so the desktop host can connect without a vendor-issued client ID.
 * Servers that only admit approved clients or need a developer-created OAuth app are not listed;
 * people can still add those with "Add custom connector" when they have access.
 */
export const connectorCategories = {
  development: "Development",
  productivity: "Productivity",
  business: "Business",
  research: "Docs and research",
} as const;
export type ConnectorCategory = keyof typeof connectorCategories;

export interface DirectoryConnector {
  id: string;
  name: string;
  url: string;
  description: string;
  category: ConnectorCategory;
}

const entry = (id: string, name: string, url: string, category: ConnectorCategory, description: string): DirectoryConnector =>
  ({ id, name, url, category, description });

export const connectorDirectory: readonly DirectoryConnector[] = [
  entry("airtable", "Airtable", "https://mcp.airtable.com/mcp", "productivity", "Read and edit Airtable bases, tables, and records."),
  entry("atlassian", "Atlassian", "https://mcp.atlassian.com/v2/mcp", "productivity", "Search and update Jira issues and Confluence pages."),
  entry("attio", "Attio", "https://mcp.attio.com/mcp", "business", "Search and update Attio CRM records and lists."),
  entry("aws-knowledge", "AWS Knowledge", "https://knowledge-mcp.global.api.aws", "research", "Search AWS documentation, guidance, and regional availability."),
  entry("canva", "Canva", "https://mcp.canva.com/mcp", "productivity", "Create, search, and export Canva designs."),
  entry("clickup", "ClickUp", "https://mcp.clickup.com/mcp", "productivity", "Manage ClickUp tasks, lists, and docs."),
  entry("cloudflare", "Cloudflare", "https://mcp.cloudflare.com/mcp", "development", "Manage Cloudflare accounts, Workers, DNS, and other resources."),
  entry("cloudflare-bindings", "Cloudflare Workers Bindings", "https://bindings.mcp.cloudflare.com/mcp", "development", "Work with Workers storage, AI, and compute bindings."),
  entry("cloudflare-builds", "Cloudflare Workers Builds", "https://builds.mcp.cloudflare.com/mcp", "development", "Inspect Workers builds and their logs."),
  entry("cloudflare-docs", "Cloudflare Docs", "https://docs.mcp.cloudflare.com/mcp", "research", "Search up-to-date Cloudflare documentation."),
  entry("cloudflare-observability", "Cloudflare Observability", "https://observability.mcp.cloudflare.com/mcp", "development", "Query Workers logs and analytics to debug issues."),
  entry("cloudinary", "Cloudinary", "https://mcp.cloudinary.com/mcp", "development", "Upload, search, and transform Cloudinary media."),
  entry("context7", "Context7", "https://mcp.context7.com/mcp", "research", "Fetch current library documentation and code examples."),
  entry("daloopa", "Daloopa", "https://mcp.daloopa.com/server/mcp", "business", "Pull sourced company financial data from Daloopa."),
  entry("dropbox", "Dropbox", "https://mcp.dropbox.com/mcp", "productivity", "Search, read, and organize Dropbox files."),
  entry("egnyte", "Egnyte", "https://mcp-server.egnyte.com/mcp", "productivity", "Search and read files stored in Egnyte."),
  entry("exa", "Exa", "https://mcp.exa.ai/mcp", "research", "Search the web and fetch page contents with Exa."),
  entry("gitlab", "GitLab", "https://gitlab.com/api/v4/mcp", "development", "Work with GitLab issues, merge requests, and pipelines."),
  entry("granola", "Granola", "https://mcp.granola.ai/mcp", "productivity", "Search meeting notes, transcripts, and action items."),
  entry("grafana", "Grafana", "https://mcp.grafana.com/mcp", "development", "Query Grafana dashboards, metrics, logs, and alerts."),
  entry("health-vietnam", "Health Vietnam", "https://healthvietnam.com/mcp", "research", "Search medical guides, clinical calculators, health quizzes, and Vietnam facilities."),
  entry("hex", "Hex", "https://app.hex.tech/mcp", "business", "Query Hex projects and run data analyses."),
  entry("hugging-face", "Hugging Face", "https://huggingface.co/mcp", "research", "Search Hugging Face models, datasets, Spaces, and papers."),
  entry("intercom", "Intercom", "https://mcp.intercom.com/mcp", "business", "Search Intercom conversations, contacts, and help content."),
  entry("jam", "Jam", "https://mcp.jam.dev/mcp", "development", "Pull Jam bug reports with console logs and network data."),
  entry("linear", "Linear", "https://mcp.linear.app/mcp", "productivity", "Find, create, and update Linear issues, projects, and comments."),
  entry("make", "Make", "https://mcp.make.com", "productivity", "Run your Make scenarios as tools."),
  entry("mercado-pago", "Mercado Pago", "https://mcp.mercadopago.com/mcp", "business", "Look up Mercado Pago payments and integration docs."),
  entry("microsoft-learn", "Microsoft Learn", "https://learn.microsoft.com/api/mcp", "research", "Search official Microsoft and Azure documentation."),
  entry("miro", "Miro", "https://mcp.miro.com/", "productivity", "Read and create content on Miro boards."),
  entry("monday", "monday.com", "https://mcp.monday.com/mcp", "productivity", "Read and update monday.com boards, items, and updates."),
  entry("neon", "Neon", "https://mcp.neon.tech/mcp", "development", "Create Neon Postgres branches, run SQL, and plan migrations."),
  entry("netlify", "Netlify", "https://netlify-mcp.netlify.app/mcp", "development", "Create, deploy, and manage Netlify sites."),
  entry("notion", "Notion", "https://mcp.notion.com/mcp", "productivity", "Search, read, and edit Notion pages and databases."),
  entry("paypal", "PayPal", "https://mcp.paypal.com/mcp", "business", "Create invoices and orders and look up PayPal transactions."),
  entry("postman", "Postman", "https://mcp.postman.com/mcp", "development", "Manage Postman collections, environments, and APIs."),
  entry("prisma", "Prisma", "https://mcp.prisma.io/mcp", "development", "Manage Prisma Postgres databases and run migrations."),
  entry("ramp", "Ramp", "https://mcp.ramp.com/mcp", "business", "Review Ramp spend, transactions, and reimbursements."),
  entry("sentry", "Sentry", "https://mcp.sentry.dev/mcp", "development", "Look up Sentry issues, errors, and traces to debug faster."),
  entry("socket", "Socket", "https://mcp.socket.dev/", "development", "Check npm and PyPI packages for supply chain risk."),
  entry("square", "Square", "https://mcp.squareup.com/mcp", "business", "Manage Square payments, orders, catalog, and customers."),
  entry("stripe", "Stripe", "https://mcp.stripe.com", "business", "Query and manage Stripe customers, payments, invoices, and docs."),
  entry("stytch", "Stytch", "https://mcp.stytch.dev/mcp", "development", "Manage Stytch projects, settings, and API keys."),
  entry("supabase", "Supabase", "https://mcp.supabase.com/mcp", "development", "Manage Supabase projects, run SQL, and inspect schemas."),
  entry("todoist", "Todoist", "https://ai.todoist.net/mcp", "productivity", "Add, complete, and organize Todoist tasks."),
  entry("webflow", "Webflow", "https://mcp.webflow.com/mcp", "business", "Edit Webflow sites, CMS collections, and pages."),
  entry("wix", "Wix", "https://mcp.wix.com/mcp", "business", "Build and manage Wix sites, stores, and bookings."),
  entry("zapier", "Zapier", "https://mcp.zapier.com/api/v1/connect", "productivity", "Run actions across thousands of apps with Zapier."),
];

const byId = new Map(connectorDirectory.map(item => [item.id, item]));
export function directoryConnector(id: string): DirectoryConnector | undefined { return byId.get(id); }

/** Custom connectors get a random id with this prefix, so they never collide with directory or built-in ids. */
export const CUSTOM_CONNECTOR_ID = /^custom-[a-f0-9]{16}$/;

/**
 * A connector URL the host may contact: https, or http on this computer for a local server. Credentials
 * and fragments are rejected so a pasted URL cannot carry secrets or be confused with another server.
 */
export function checkedConnectorUrl(value: unknown): string {
  if (typeof value !== "string" || value.length > 2048) throw new Error("Enter the MCP server URL.");
  let url: URL;
  try { url = new URL(value.trim()); } catch { throw new Error("Enter a valid MCP server URL, such as https://mcp.example.com/mcp."); }
  const local = ["localhost", "127.0.0.1", "[::1]"].includes(url.hostname);
  if (url.protocol !== "https:" && !(url.protocol === "http:" && local)) throw new Error("Use an https:// URL. Plain http is only allowed for a server on this computer.");
  if (url.username || url.password || url.hash) throw new Error("Remove the user name, password, or # fragment from the URL.");
  return url.href;
}

/** A display name for a custom connector: one line, trimmed, and short enough for a tile. */
export function checkedConnectorName(value: unknown): string {
  const name = typeof value === "string" ? value.replace(/[\p{Cc}\p{Cf}]/gu, " ").replace(/\s+/g, " ").trim() : "";
  if (!name || name.length > 60) throw new Error("Enter a name of up to 60 characters.");
  return name;
}

/**
 * "On this computer": MCP servers that run locally as a command, for mail, calendars and passwords.
 * Each was checked on npm to exist and be maintained (December 2026); a preset opens the add form with
 * the command filled in and empty rows for the account details, which stay on this computer.
 * Gmail and Google Calendar offer no hosted MCP server any client may use; Gmail works through the
 * IMAP preset with an app password.
 */
export interface LocalPreset {
  id: string;
  name: string;
  description: string;
  command: string;
  args: string[];
  /** Variables the person fills in; values are never preset. */
  env: string[];
  /** Where the server documents its settings. */
  docs: string;
}
export const localPresets: readonly LocalPreset[] = [
  { id: "imap-mail", name: "Email (IMAP and SMTP)", description: "Search, read, draft and send mail in any IMAP mailbox. Set SMTP_HOST to send.",
    command: "npx", args: ["-y", "imap-mcp"], env: ["IMAP_HOST", "IMAP_USERNAME", "IMAP_PASSWORD", "SMTP_HOST"], docs: "https://www.npmjs.com/package/imap-mcp" },
  { id: "caldav-calendar", name: "Calendar (CalDAV)", description: "Events and tasks of iCloud, Fastmail, Nextcloud and other CalDAV calendars.",
    command: "npx", args: ["-y", "caldav-mcp"], env: ["CALDAV_BASE_URL", "CALDAV_USERNAME", "CALDAV_PASSWORD"], docs: "https://www.npmjs.com/package/caldav-mcp" },
  { id: "bitwarden", name: "Bitwarden", description: "Look up and manage items in your Bitwarden vault through the Bitwarden CLI.",
    command: "npx", args: ["-y", "@bitwarden/mcp-server"], env: ["BW_SESSION"], docs: "https://www.npmjs.com/package/@bitwarden/mcp-server" },
];
