import type { ApplyResult, ItemGroup } from "../../../../main/setup/types.js";
import type { UnlockKind } from "../../../../main/crew-features/discovery.js";
import { discoveryApi } from "../../discovery/store.js";

/**
 * What a first run or an import created, passed to the `discovery` feature (progressive exposure,
 * main/crew-features/discovery.ts) so the pages and menus for those things show from now on. A refusal
 * is not swallowed: a missing feature or an unknown kind fails where it is called.
 */
export type DiscoveryKind = Extract<UnlockKind, "bots" | "channels" | "automations" | "memory" | "skills" | "connectors">;

export async function unlockDiscovered(kinds: readonly DiscoveryKind[]): Promise<void> {
  if (!kinds.length) return;
  await discoveryApi.unlock([...new Set(kinds)]);
}

const UNLOCKED: Partial<Record<ItemGroup, DiscoveryKind>> = { bots: "bots", channels: "channels", automations: "automations", memory: "memory", skills: "skills", connectors: "connectors" };

/** The kinds an import added something of. */
export function kindsOf(result: ApplyResult): DiscoveryKind[] {
  return [...result.added, ...result.replaced].flatMap((entry) => UNLOCKED[entry.group] ? [UNLOCKED[entry.group]!] : []);
}
