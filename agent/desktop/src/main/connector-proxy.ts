import http from "node:http";

const LOOPBACK = ["localhost", "127.0.0.1", "::1", "[::1]"];

/**
 * Sends the app's own requests (connectors, sign-ins, the gateway) through the proxy the environment
 * names: HTTPS_PROXY for https (CONNECT), HTTP_PROXY for http. Loopback addresses always go direct,
 * so local MCP servers and sign-in callbacks are never sent to a proxy. Returns whether a proxy is set.
 */
export function useEnvironmentProxy(env: NodeJS.ProcessEnv = process.env): boolean {
  const proxy = env.HTTPS_PROXY ?? env.https_proxy ?? env.HTTP_PROXY ?? env.http_proxy;
  if (!proxy) return false;
  const existing = (env.NO_PROXY ?? env.no_proxy ?? "").split(",").map(entry => entry.trim()).filter(Boolean);
  const noProxy = [...new Set([...existing, ...LOOPBACK])].join(",");
  // Node 24's built-in proxy support covers fetch and http(s); the typings of Node 22 do not list it yet.
  const setGlobalProxyFromEnv = (http as unknown as { setGlobalProxyFromEnv?: (env: Record<string, string | undefined>) => unknown }).setGlobalProxyFromEnv;
  if (typeof setGlobalProxyFromEnv !== "function") return false;
  setGlobalProxyFromEnv({ ...env, NO_PROXY: noProxy, no_proxy: noProxy });
  return true;
}
