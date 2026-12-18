import { lookup } from "node:dns/promises";
import { isIP } from "node:net";

/** Why an address is not opened: the app's own servers, or this computer and its local network. */
export type BlockReason = "app" | "local" | "reserved";

function ipv4Parts(address: string): number[] | null {
  const parts = address.split(".").map(Number);
  return parts.length === 4 && parts.every((part) => Number.isInteger(part) && part >= 0 && part <= 255) ? parts : null;
}

/** What kind of address an IP literal is. */
export function addressKind(address: string): "loopback" | "private" | "reserved" | "public" {
  const mapped = address.toLowerCase().match(/^::ffff:(\d+\.\d+\.\d+\.\d+)$/);
  const v4 = ipv4Parts(mapped ? mapped[1]! : address);
  if (v4) {
    const [a, b] = v4 as [number, number, number, number];
    if (a === 127) return "loopback";
    if (a === 0 || a >= 224) return "reserved";
    // Link-local holds cloud metadata services (169.254.169.254).
    if (a === 169 && b === 254) return "reserved";
    if (a === 10 || (a === 172 && b >= 16 && b <= 31) || (a === 192 && b === 168) || (a === 100 && b >= 64 && b <= 127)) return "private";
    return "public";
  }
  const v6 = address.toLowerCase().replace(/^\[|\]$/g, "");
  if (v6 === "::1") return "loopback";
  if (v6 === "::" || v6.startsWith("ff")) return "reserved";
  if (/^fe[89ab]/.test(v6)) return "reserved";
  if (/^f[cd]/.test(v6)) return "private";
  return "public";
}

export interface EgressPolicy {
  allowLocal: boolean;
  /** Loopback ports the app itself listens on: never opened, even with local sites allowed. */
  appPorts: ReadonlySet<number>;
}

/** Judges resolved addresses for one URL. Null when the browser may open it. */
export function judge(addresses: readonly string[], port: number, policy: EgressPolicy): BlockReason | null {
  for (const address of addresses) {
    const kind = addressKind(address);
    if (kind === "reserved") return "reserved";
    if (kind === "loopback" && policy.appPorts.has(port)) return "app";
    if ((kind === "loopback" || kind === "private") && !policy.allowLocal) return "local";
  }
  return null;
}

export const blockMessage = (host: string, reason: BlockReason): string => reason === "app"
  ? `${host} is this app's own server; bot browsers never open it.`
  : reason === "local" ? `${host} is on this computer or the local network. Turn on Open local sites in Settings to allow it.`
  : `${host} is a reserved address that bot browsers never open.`;

/** Checks the hosts a bot's browser asks for, with a short DNS cache. */
export class EgressGate {
  private readonly cache = new Map<string, { at: number; addresses: string[] }>();
  /** Hosts blocked since the last `drain`, reported in the next tool result. */
  private blocked: { host: string; reason: BlockReason }[] = [];
  constructor(private readonly policy: () => EgressPolicy, private readonly resolve: (host: string) => Promise<string[]> = async (host) => (await lookup(host, { all: true })).map((entry) => entry.address)) {}

  async check(url: URL): Promise<BlockReason | null> {
    if (url.protocol !== "http:" && url.protocol !== "https:" && url.protocol !== "ws:" && url.protocol !== "wss:") return null;
    const host = url.hostname.replace(/^\[|\]$/g, "").toLowerCase();
    const port = Number(url.port || (url.protocol === "https:" || url.protocol === "wss:" ? 443 : 80));
    let addresses: string[];
    if (isIP(host)) addresses = [host];
    else if (host === "localhost" || host.endsWith(".localhost")) addresses = ["127.0.0.1"];
    else {
      const cached = this.cache.get(host);
      if (cached && Date.now() - cached.at < 60_000) addresses = cached.addresses;
      else {
        // A name that does not resolve fails in the browser the same way; nothing to protect.
        addresses = await this.resolve(host).catch(() => []);
        this.cache.set(host, { at: Date.now(), addresses });
        if (this.cache.size > 500) this.cache.delete(this.cache.keys().next().value!);
      }
    }
    const reason = judge(addresses, port, this.policy());
    if (reason && !this.blocked.some((entry) => entry.host === host) && this.blocked.length < 3) this.blocked.push({ host, reason });
    return reason;
  }
  /** The hosts blocked since the last call, for the bot's next result. */
  drain(): { host: string; reason: BlockReason }[] {
    const list = this.blocked;
    this.blocked = [];
    return list;
  }
}

/** The app's own loopback ports: the gateway when it runs on this computer. */
export function appPorts(env: NodeJS.ProcessEnv): Set<number> {
  const ports = new Set<number>();
  const gateway = env.EXP_CODE_DESKTOP_GATEWAY_URL ? URL.parse(env.EXP_CODE_DESKTOP_GATEWAY_URL) : null;
  if (gateway && ["localhost", "127.0.0.1", "[::1]"].includes(gateway.hostname)) ports.add(Number(gateway.port || (gateway.protocol === "https:" ? 443 : 80)));
  return ports;
}

/** Checks a SOCKS5 proxy address: `socks5://host:port`, no user or password. */
export function parseProxy(value: string): string {
  const url = URL.parse(value.trim());
  if (!url || url.protocol !== "socks5:" || !url.hostname || !url.port || url.username || url.password || (url.pathname && url.pathname !== "/" && url.pathname !== "")) {
    throw new Error("Enter a SOCKS5 proxy like socks5://127.0.0.1:1080, without a user name or password.");
  }
  return `socks5://${url.hostname}:${url.port}`;
}
