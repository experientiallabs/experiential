import { isIP } from "node:net";
import type { SignedInSite } from "./api.js";

// Second-level suffixes where a site is three labels long (example.co.uk). Not the full public suffix list:
// a miss groups two sites of one suffix together, which only makes Sign out broader, never narrower.
const TWO_LEVEL = new Set(["co.uk", "org.uk", "ac.uk", "gov.uk", "me.uk", "ltd.uk", "plc.uk", "com.au", "net.au", "org.au", "edu.au", "gov.au", "co.nz", "org.nz",
  "co.jp", "ne.jp", "or.jp", "ac.jp", "co.kr", "or.kr", "com.br", "com.cn", "com.hk", "com.tw", "com.sg", "com.mx", "com.ar", "com.tr", "co.in", "co.za", "co.il",
  "com.my", "com.ph", "com.vn", "com.pl", "co.id", "github.io", "gitlab.io", "herokuapp.com", "vercel.app", "netlify.app", "pages.dev", "web.app", "firebaseapp.com"]);

/** The site (registrable domain) of a host: `mail.google.com` → `google.com`. */
export function siteOf(host: string): string {
  const clean = host.replace(/^\./, "").replace(/\.$/, "").toLowerCase();
  if (isIP(clean.replace(/^\[|\]$/g, "")) || !clean.includes(".")) return clean;
  const labels = clean.split(".");
  const lastTwo = labels.slice(-2).join(".");
  return TWO_LEVEL.has(lastTwo) && labels.length >= 3 ? labels.slice(-3).join(".") : lastTwo;
}

/** Groups a browser's cookies by site; a site the browser opened as a page is first-party (a sign-in). */
export function groupCookies(cookies: readonly { domain: string }[], visited: ReadonlySet<string>): SignedInSite[] {
  const counts = new Map<string, number>();
  for (const cookie of cookies) {
    const site = siteOf(cookie.domain);
    if (site) counts.set(site, (counts.get(site) ?? 0) + 1);
  }
  return [...counts].map(([site, count]) => ({ site, cookies: count, firstParty: visited.has(site) }))
    .sort((a, b) => Number(b.firstParty) - Number(a.firstParty) || a.site.localeCompare(b.site));
}

/** A cookie-domain pattern for one site and its subdomains (for clearing its cookies). */
export function siteDomainPattern(site: string): RegExp {
  const escaped = site.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  return new RegExp(`^\\.?(?:[^.]+\\.)*${escaped}$`, "i");
}

/** Google's sign-in sites: their sign-ins are never copied into a bot's browser. */
export const isGoogleSite = (site: string): boolean => /^(google|youtube|gmail|googleusercontent|gstatic)\.[a-z.]+$/.test(site) || /^google\.co\.[a-z]+$/.test(site);

/** Turns what the user typed into a site, or null when it is not a web site. */
export function parseSite(value: string): string | null {
  const text = value.trim();
  if (!text || text.length > 255) return null;
  const url = URL.parse(/^[a-z][a-z0-9+.-]*:\/\//i.test(text) ? text : `https://${text}`);
  if (!url || (url.protocol !== "https:" && url.protocol !== "http:") || !url.hostname.includes(".") || isIP(url.hostname.replace(/^\[|\]$/g, ""))) return null;
  return siteOf(url.hostname);
}
