/** The notice a panel shows for a site that refuses to be shown inside another app. */
export const FRAMING_NOTICE = "This site doesn't allow being shown in a panel; open it in the bot's browser instead.";

type Headers = Record<string, string | string[] | undefined>;

function header(headers: Headers, name: string): string[] {
  const values: string[] = [];
  for (const [key, value] of Object.entries(headers)) {
    if (key.toLowerCase() !== name || value === undefined) continue;
    values.push(...(Array.isArray(value) ? value : [value]));
  }
  return values;
}

/** Whether one `frame-ancestors` source list lets `embedder` (an origin such as `exp-code://app`) frame `page`. */
function ancestorsAllow(sources: string[], page: URL, embedder: URL): boolean {
  if (sources.some((source) => source === "'none'")) return false;
  for (const source of sources) {
    if (source === "*") return embedder.protocol === "http:" || embedder.protocol === "https:";
    if (source === "'self'") { if (embedder.origin === page.origin) return true; continue; }
    if (/^[a-z][a-z0-9+.-]*:$/i.test(source)) { if (embedder.protocol === source.toLowerCase()) return true; continue; }
    const match = /^(?:([a-z][a-z0-9+.-]*):\/\/)?(\*\.)?([^:/]+)(?::(\d+|\*))?/i.exec(source);
    if (!match) continue;
    const [, scheme, wildcard, host, port] = match;
    if (scheme && `${scheme.toLowerCase()}:` !== embedder.protocol) continue;
    const name = embedder.hostname.toLowerCase();
    const wanted = host!.toLowerCase();
    if (wildcard ? !name.endsWith(`.${wanted}`) : name !== wanted) continue;
    if (port && port !== "*" && port !== (embedder.port || (embedder.protocol === "https:" ? "443" : "80"))) continue;
    return true;
  }
  return false;
}

/**
 * Whether a page's response lets it be shown inside the app, as a browser would judge an iframe:
 * `X-Frame-Options` (DENY or SAMEORIGIN) and the CSP `frame-ancestors` directive, which wins when both
 * are sent. Null when it may be shown; otherwise which header refused.
 */
export function framingRefusal(headers: Headers, pageUrl: string, embedderOrigin: string): "X-Frame-Options" | "frame-ancestors" | null {
  const page = URL.parse(pageUrl);
  const embedder = URL.parse(embedderOrigin);
  if (!page || !embedder) return null;
  const policies = header(headers, "content-security-policy");
  let ancestors = false;
  for (const policy of policies) {
    for (const directive of policy.split(";")) {
      const [name, ...sources] = directive.trim().split(/\s+/);
      if (name?.toLowerCase() !== "frame-ancestors") continue;
      ancestors = true;
      if (!ancestorsAllow(sources, page, embedder)) return "frame-ancestors";
    }
  }
  if (ancestors) return null;
  for (const value of header(headers, "x-frame-options")) {
    const option = value.split(",")[0]!.trim().toLowerCase();
    if (option === "deny") return "X-Frame-Options";
    if (option === "sameorigin" && page.origin !== embedder.origin) return "X-Frame-Options";
  }
  return null;
}
