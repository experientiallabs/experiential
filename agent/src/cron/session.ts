/**
 * One cron run's agent session, built in this process with the agent SDK: the same tools and
 * gateway models as the terminal agent, a session file under the cron's folder so the transcript
 * can be opened later, and the unattended guard (guard.ts).
 *
 * Unattended runs load exp-code's own extension (tools, gateway, media), skills and context files
 * (AGENTS.md), but not user extensions, MCP servers or project-folder settings: nothing that could
 * wait for a person or run code the cron's creator did not pick. The terminal UI and
 * `exp-code cron tick` build the session the same way; the UI then shows it in its crons tab.
 */

import { join } from "node:path";
import {
  type AgentSession,
  type AgentSessionServices,
  createAgentSessionFromServices,
  createAgentSessionServices,
  type ExtensionFactory,
  SessionManager,
  SettingsManager
} from "@earendil-works/pi-coding-agent";
import { configuredModelId, defaultModelId, savedDefaultModel } from "../cli/model-choice.js";
import { createExpCodeExtension, createIdentityExtension } from "../extension/index.js";
import { GATEWAY_PROVIDER_ID, type GatewayConfig } from "../gateway/config.js";
import { fetchGatewayModels, type GatewayWireApi } from "../gateway/models.js";
import { CRON_PROMPT, createCronGuardExtension } from "./guard.js";
import type { CronJob } from "./store.js";

/** A cron run's session, and the services it was built from (the terminal UI shows both). */
export interface CronSessionHandle {
  session: AgentSession;
  services: AgentSessionServices;
}

/** What building a cron session needs from its host. */
export interface CronSessionHost {
  /** exp-code's home (EXP_CODE_HOME). */
  home: string;
  env: NodeJS.ProcessEnv;
  gateway: GatewayConfig;
  wire?: GatewayWireApi;
  fetch?: typeof globalThis.fetch;
  /** Extensions added after exp-code's own (tests). */
  extraExtensions?: ExtensionFactory[];
}

/** Build the session one run of a cron works in, writing its transcript under `sessionDir`. */
export async function createCronSession(job: CronJob, sessionDir: string, host: CronSessionHost): Promise<CronSessionHandle> {
  const agentDir = join(host.home, "agent");
  const cacheDir = join(host.home, "cache");
  const listed = await fetchGatewayModels(host.gateway, { cacheDir, fetch: host.fetch });
  const ids = listed.map((model) => model.id);
  const wanted = job.model ?? configuredModelId(host.env.EXP_CODE_MODEL) ?? savedDefaultModel(agentDir)?.id;
  const modelId = wanted !== undefined && ids.includes(wanted) ? wanted : job.model !== undefined ? undefined : defaultModelId(ids, undefined);
  if (modelId === undefined) {
    throw new Error(job.model !== undefined ? `The gateway does not list ${job.model}, the model of this cron. Change it with: exp-code cron remove ${job.id}, then add it again with --model <alias>.` : "The gateway lists no models this key can call.");
  }
  const settingsManager = SettingsManager.create(job.cwd, agentDir, { projectTrusted: false });
  const services = await createAgentSessionServices({
    cwd: job.cwd,
    agentDir,
    settingsManager,
    resourceLoaderOptions: {
      noExtensions: true,
      noThemes: true,
      appendSystemPrompt: [CRON_PROMPT],
      extensionFactories: [
        {
          name: "exp-code",
          factory: createExpCodeExtension({
            gateway: host.gateway,
            searchModel: modelId,
            platformTools: false,
            provider: { cacheDir, fetch: host.fetch, wire: host.wire, models: listed }
          })
        },
        { name: "exp-code-cron-guard", factory: createCronGuardExtension(job.allowTools) },
        ...(host.extraExtensions ?? []).map((factory, index) => ({ name: `exp-code-cron-extra-${index}`, factory })),
        { name: "exp-code-identity", factory: createIdentityExtension() }
      ]
    }
  });
  const model = services.modelRuntime.getModel(GATEWAY_PROVIDER_ID, modelId);
  if (model === undefined) throw new Error(`The gateway model ${modelId} could not be registered.`);
  const sessionManager = SessionManager.create(job.cwd, sessionDir);
  sessionManager.appendSessionInfo(`cron ${job.id}: ${job.prompt.slice(0, 60)}`);
  const { session } = await createAgentSessionFromServices({ services, sessionManager, model });
  await session.bindExtensions({ mode: "print" });
  return { session, services };
}
