/**
 * A server a BOT adds must be reachable on the public internet over https: never this computer, a
 * private network or a link-local address, judged on the addresses its name resolves to. A server the
 * person adds in Settings is not checked here (it may well be on their own network).
 */
import { lookup as dnsLookup } from "node:dns/promises";
import { isIP } from "node:net";

export type Lookup = (hostname: string) => Promise<{ address: string; family: number }[]>;
/**
 * Headless test runs (`EXP_CODE_DESKTOP_HEADLESS=1`) can answer names from `EXP_CODE_CREW_TEST_HOSTS`
 * ("name=address,..."), so a test needs no network; everything else asks the system's DNS.
 */
function testHosts(): Map<string, string> | null {
  if (process.env.EXP_CODE_DESKTOP_HEADLESS !== "1" || !process.env.EXP_CODE_CREW_TEST_HOSTS) return null;
  return new Map(process.env.EXP_CODE_CREW_TEST_HOSTS.split(",").map((pair) => pair.split("=") as [string, string]).filter(([name, address]) => name && address));
}
const systemLookup: Lookup = (hostname) => {
  const fixed = testHosts()?.get(hostname.toLowerCase());
  return fixed ? Promise.resolve([{ address: fixed, family: isIP(fixed) }]) : dnsLookup(hostname, { all: true, verbatim: true });
};

const v4 = (address: string): number[] => address.split(".").map(Number);
/** Whether an IPv4 address is outside the public internet (loopback, private, link-local, shared, reserved). */
function privateV4(address: string): boolean {
  const [a = 0, b = 0] = v4(address);
  return a === 0 || a === 10 || a === 127 || (a === 169 && b === 254) || (a === 172 && b >= 16 && b <= 31) || (a === 192 && b === 168)
    || (a === 100 && b >= 64 && b <= 127) || (a === 192 && b === 0 && v4(address)[2] === 0) || (a === 198 && (b === 18 || b === 19)) || a >= 224;
}
/** Whether an IPv6 address is outside the public internet (loopback, unspecified, unique local, link-local, multicast, a mapped private IPv4). */
function privateV6(address: string): boolean {
  const lower = address.toLowerCase().replace(/^\[|\]$/g, "").split("%")[0]!;
  if (lower === "::" || lower === "::1") return true;
  const mapped = /^::ffff:(\d+\.\d+\.\d+\.\d+)$/.exec(lower);
  if (mapped) return privateV4(mapped[1]!);
  const first = parseInt(lower.split(":")[0] || "0", 16);
  return (first & 0xfe00) === 0xfc00 || (first & 0xffc0) === 0xfe80 || (first & 0xff00) === 0xff00;
}
export function isPrivateAddress(address: string): boolean {
  const kind = isIP(address.replace(/^\[|\]$/g, "").split("%")[0]!);
  return kind === 4 ? privateV4(address) : kind === 6 ? privateV6(address) : true;
}

/**
 * Throws unless `url` is https and every address its host resolves to is public. Names that only
 * mean this computer or a local network (localhost, *.local, *.internal) are refused before asking DNS.
 */
/** The refusal itself, so a connect that hits it can say so on the server's row. */
export class PublicAddressError extends Error {}

export async function checkPublicServerUrl(url: URL, lookup: Lookup = systemLookup): Promise<void> {
  const host = url.hostname.replace(/^\[|\]$/g, "");
  const refuse = () => new PublicAddressError(`A bot can add only a server at a public https address, and ${url.host} is on this computer or a private network. Add it yourself in Settings, Connectors.`);
  if (url.protocol !== "https:") throw new PublicAddressError("A bot can add only a server at an https address. Add any other yourself in Settings, Connectors.");
  if (isIP(host)) { if (isPrivateAddress(host)) throw refuse(); return; }
  if (/^(?:localhost|.*\.(?:localhost|local|internal|lan|home\.arpa))$/i.test(host)) throw refuse();
  let addresses: { address: string }[];
  try { addresses = await lookup(host); } catch { throw new Error(`${url.host} could not be found. Check the address with the user.`); }
  if (!addresses.length || addresses.some((entry) => isPrivateAddress(entry.address))) throw refuse();
}
