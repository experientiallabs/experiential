import { afterEach, describe, expect, it, vi } from "vitest";
import { entraDiscovery, RemoteOAuthStore, signInRemote } from "./remote-connectors.js";

const MCP = "https://mcp.example.test/mcp";
const COMMON = "https://login.microsoftonline.com/common/v2.0";

/**
 * A local fake of a Microsoft Entra issuer and of an MCP server that names it: every request is answered
 * in process, so nothing leaves the machine. `issuer` is what the issuer's discovery document says.
 */
function fakeIssuer(options: { authority?: string; issuer?: string; host?: string } = {}) {
  const host = options.host ?? "login.microsoftonline.com";
  const authority = options.authority ?? COMMON;
  const requests: string[] = [];
  const json = (value: unknown, status = 200) => new Response(JSON.stringify(value), { status, headers: { "content-type": "application/json" } });
  const fetcher = (async (input: string | URL | Request) => {
    const url = new URL(input instanceof Request ? input.url : String(input));
    requests.push(url.href);
    if (url.origin === "https://mcp.example.test" && url.pathname.startsWith("/.well-known/oauth-protected-resource")) return json({ resource: MCP, authorization_servers: [authority] });
    if (url.hostname === new URL(authority).hostname && url.pathname.endsWith("/.well-known/openid-configuration")) return json({
      issuer: options.issuer ?? `https://${host}/{tenantid}/v2.0`,
      authorization_endpoint: `https://${host}/common/oauth2/v2.0/authorize`, token_endpoint: `https://${host}/common/oauth2/v2.0/token`,
      response_types_supported: ["code"], code_challenge_methods_supported: ["S256"],
    });
    return new Response("", { status: 404 });
  }) as typeof fetch;
  return { fetcher, requests };
}

afterEach(() => { vi.unstubAllGlobals(); });

describe("Microsoft Entra sign-in (D-047)", () => {
  it("accepts the tenant-independent issuer template of the Microsoft host", async () => {
    const { fetcher } = fakeIssuer();
    const found = await entraDiscovery(MCP, undefined, fetcher);
    expect(found).toMatchObject({ authorizationServerUrl: COMMON, authorizationServerMetadata: { issuer: "https://login.microsoftonline.com/{tenantid}/v2.0" }, resourceMetadata: { resource: MCP } });
  });
  it("leaves every other issuer to the strict check", async () => {
    // A foreign issuer on another host, the template on another host, and a server that is not Microsoft.
    for (const fake of [fakeIssuer({ issuer: "https://evil.example/{tenantid}/v2.0" }), fakeIssuer({ host: "login.evil.example" }),
      fakeIssuer({ authority: "https://login.evil.example/common/v2.0", host: "login.evil.example" }), fakeIssuer({ authority: "https://login.microsoftonline.com/contoso.onmicrosoft.com/v2.0" })]) {
      expect(await entraDiscovery(MCP, undefined, fake.fetcher)).toBeUndefined();
    }
  });
  it("signs in through the library with the accepted discovery, and a foreign issuer is still refused", async () => {
    const run = async (fake: ReturnType<typeof fakeIssuer>) => {
      vi.stubGlobal("fetch", fake.fetcher);
      const controller = new AbortController();
      const opened: string[] = [];
      const store = RemoteOAuthStore.memory();
      const signIn = signInRemote({ id: "entra", name: "Work files", url: MCP, oauthClient: { clientId: "entra-app" } }, store, undefined,
        async (url) => { opened.push(url); controller.abort(); }, controller.signal);
      await expect(signIn).rejects.toThrow();
      return { opened, store };
    };
    const accepted = await run(fakeIssuer());
    expect(accepted.opened).toHaveLength(1);
    const authorize = new URL(accepted.opened[0]!);
    expect(`${authorize.origin}${authorize.pathname}`).toBe("https://login.microsoftonline.com/common/oauth2/v2.0/authorize");
    expect(authorize.searchParams.get("client_id")).toBe("entra-app");
    expect((await accepted.store.load())?.discovery?.authorizationServerUrl).toBe(COMMON);

    const refused = await run(fakeIssuer({ issuer: "https://evil.example/{tenantid}/v2.0" }));
    expect(refused.opened).toEqual([]);
  });
});
