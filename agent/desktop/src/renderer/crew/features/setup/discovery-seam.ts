import type { ApplyResult, ItemGroup } from "../../../../main/setup/types.js";
import { crewFeature } from "../../view.js";

/**
 * What a first run or an import created, passed to the `discovery` feature (progressive disclosure)
 * so the pages and menus for those things show from now on. Until that feature is installed the
 * call is refused and nothing else happens: the import itself is already done.
 */
export type DiscoveryKind = "bots" | "channels" | "automations" | "memory" | "skills" | "connectors";
interface DiscoveryApi { unlock(kinds: DiscoveryKind[]): Promise<void> }
const discovery = crewFeature<DiscoveryApi>("discovery");

export async function unlockDiscovered(kinds: readonly DiscoveryKind[]): Promise<void> {
  if (!kinds.length) return;
  await discovery.unlock([...new Set(kinds)]).catch(() => {});
}

const UNLOCKED: Partial<Record<ItemGroup, DiscoveryKind>> = { bots: "bots", channels: "channels", automations: "automations", memory: "memory", skills: "skills", connectors: "connectors" };

/** The kinds an import added something of. */
export function kindsOf(result: ApplyResult): DiscoveryKind[] {
  return [...result.added, ...result.replaced].flatMap((entry) => UNLOCKED[entry.group] ? [UNLOCKED[entry.group]!] : []);
}
