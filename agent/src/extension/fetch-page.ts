/**
 * The network half of `web_fetch`: one bounded GET with Node's own `fetch`.
 *
 * `fetchPage` is self-contained (no imports, no outer references) because it runs in two places:
 * in this process for the CLI and the desktop app, and, in the website's sandbox, serialized into
 * a `node -e` program run through the sandbox account's shell (`sandboxFetchCommand`), so the
 * request leaves as the unprivileged account with its network and never from the root runner.
 * Parsing the body happens in this process either way; it is pure computation over bytes.
 */

export interface FetchLimits {
  /** Whole-request deadline, redirects and body included. */
  timeoutMs: number;
  maxRedirects: number;
  /** Most body bytes read; the rest is dropped and `truncated` is set. */
  maxBytes: number;
  userAgent: string;
}

export type FetchFailureKind = "timeout" | "dns" | "refused" | "tls" | "redirects" | "aborted" | "network";

export type FetchResult =
  | {
      ok: true;
      status: number;
      statusText: string;
      /** The URL that answered, after redirects. */
      url: string;
      contentType: string;
      /** The body, base64, at most `maxBytes` bytes. */
      body: string;
      truncated: boolean;
    }
  | { ok: false; kind: FetchFailureKind; message: string };

/** GET one URL within the limits. Never throws. Must stay free of outer references (see above). */
export async function fetchPage(url: string, limits: FetchLimits, outer?: AbortSignal): Promise<FetchResult> {
  const controller = new AbortController();
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, limits.timeoutMs);
  const onAbort = () => controller.abort();
  if (outer) {
    if (outer.aborted) controller.abort();
    else outer.addEventListener("abort", onAbort, { once: true });
  }
  try {
    let current = url;
    for (let hop = 0; ; hop += 1) {
      const response = await fetch(current, {
        redirect: "manual",
        signal: controller.signal,
        headers: {
          "user-agent": limits.userAgent,
          accept: "text/html,application/xhtml+xml,text/markdown;q=0.95,text/plain;q=0.9,application/json;q=0.9,*/*;q=0.5",
          "accept-language": "en;q=1.0, *;q=0.5"
        }
      });
      const location = response.headers.get("location");
      if (response.status >= 300 && response.status < 400 && location) {
        await response.body?.cancel().catch(() => undefined);
        if (hop >= limits.maxRedirects) return { ok: false, kind: "redirects", message: `more than ${limits.maxRedirects} redirects (last to ${location})` };
        const next = new URL(location, current);
        if (next.protocol !== "http:" && next.protocol !== "https:") return { ok: false, kind: "redirects", message: `redirected to a non-http URL (${next.href})` };
        current = next.href;
        continue;
      }
      const parts: Uint8Array[] = [];
      let size = 0;
      let truncated = false;
      if (response.body) {
        const reader = response.body.getReader();
        for (;;) {
          const { done, value } = await reader.read();
          if (done) break;
          const room = limits.maxBytes - size;
          if (value.byteLength >= room) {
            parts.push(value.subarray(0, room));
            size += room;
            truncated = value.byteLength > room;
            if (!truncated) {
              const after = await reader.read();
              truncated = !after.done;
            }
            await reader.cancel().catch(() => undefined);
            break;
          }
          parts.push(value);
          size += value.byteLength;
        }
      }
      return {
        ok: true,
        status: response.status,
        statusText: response.statusText,
        url: current,
        contentType: response.headers.get("content-type") ?? "",
        body: Buffer.concat(parts).toString("base64"),
        truncated
      };
    }
  } catch (error) {
    const cause = (error as { cause?: { code?: unknown; message?: unknown } }).cause;
    const code = typeof cause?.code === "string" ? cause.code : "";
    const detail = typeof cause?.message === "string" && cause.message !== "" ? cause.message : error instanceof Error ? error.message : String(error);
    if (timedOut) return { ok: false, kind: "timeout", message: `no complete answer within ${Math.round(limits.timeoutMs / 1000)} seconds` };
    if (controller.signal.aborted) return { ok: false, kind: "aborted", message: "the request was cancelled" };
    if (code === "ENOTFOUND" || code === "EAI_AGAIN" || code === "EAI_NONAME") return { ok: false, kind: "dns", message: `the host name did not resolve (${code})` };
    if (code === "ECONNREFUSED") return { ok: false, kind: "refused", message: "the server refused the connection" };
    if (/CERT|SSL|TLS/i.test(code)) return { ok: false, kind: "tls", message: `TLS failed (${code}: ${detail})` };
    return { ok: false, kind: "network", message: code ? `${code}: ${detail}` : detail };
  } finally {
    clearTimeout(timer);
    outer?.removeEventListener("abort", onAbort);
  }
}

/** The `node -e` program a sandbox account runs: `fetchPage` on argv, one JSON line on stdout. */
export function sandboxFetchProgram(): string {
  return `const fetchPage = ${fetchPage.toString()};\nfetchPage(process.argv[1], JSON.parse(process.argv[2])).then((r) => process.stdout.write(JSON.stringify(r)), (e) => process.stdout.write(JSON.stringify({ ok: false, kind: "network", message: String(e) })));`;
}

/** Quote a value for a POSIX shell. */
export function shellQuote(value: string): string {
  return `'${value.replace(/'/g, `'\\''`)}'`;
}

/** The shell command that runs `fetchPage` with `node` (the runner's own binary) as the shell's account. */
export function sandboxFetchCommand(url: string, limits: FetchLimits, node = process.execPath): string {
  return `${shellQuote(node)} -e ${shellQuote(sandboxFetchProgram())} ${shellQuote(url)} ${shellQuote(JSON.stringify(limits))}`;
}

/** Read the sandbox program's output; anything else is a failure naming what came back. */
export function parseFetchOutput(output: string, exitCode: number | null): FetchResult {
  const line = output.trim().split("\n").at(-1) ?? "";
  try {
    const parsed = JSON.parse(line) as FetchResult;
    if (typeof parsed === "object" && parsed !== null && typeof parsed.ok === "boolean") return parsed;
  } catch {
    // Not the program's answer: report the output below.
  }
  const tail = output.trim().slice(-500);
  return { ok: false, kind: "network", message: `the fetch process ended (exit ${exitCode ?? "signal"}) without an answer${tail ? `: ${tail}` : ""}` };
}
