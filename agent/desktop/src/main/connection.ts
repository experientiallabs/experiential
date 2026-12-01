import { readCredentials } from "../../../src/auth/credentials.js";
import { PLATFORM_DEFAULT_URL } from "../../../src/auth/loopback.js";
import { HOSTED_GATEWAY_BASE_URL, resolveGateway, trimBaseUrl } from "../../../src/gateway/config.js";

/** Desktop sign-in and inference share one remote endpoint, independent of CLI overrides. */
export function desktopEnvironment(env: NodeJS.ProcessEnv): NodeJS.ProcessEnv {
  const result = { ...env };
  delete result.EXP_API_KEY;
  delete result.EXP_GATEWAY_KEY;
  result.EXP_CODE_GATEWAY = "hosted";
  result.EXP_CODE_BASE_URL = env.EXP_CODE_DESKTOP_GATEWAY_URL?.trim() || HOSTED_GATEWAY_BASE_URL;
  result.EXP_PLATFORM_URL = env.EXP_CODE_DESKTOP_PLATFORM_URL?.trim() || PLATFORM_DEFAULT_URL;
  return result;
}

/** Reuse a saved login only with the gateway that verified it. */
export async function desktopGateway(env: NodeJS.ProcessEnv) {
  const remote = desktopEnvironment(env);
  const saved = await readCredentials(remote);
  const matches = saved && trimBaseUrl(saved.baseUrl ?? HOSTED_GATEWAY_BASE_URL) === trimBaseUrl(remote.EXP_CODE_BASE_URL!);
  const resolved = resolveGateway(remote, matches ? saved : null);
  if (!resolved.config) throw new Error(resolved.missingKey ? "Sign in with Experiential to connect to the remote gateway." : resolved.problem);
  return resolved.config;
}
