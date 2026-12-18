/** An in-memory keychain for tests, so no test reads or writes the real macOS login keychain. */

import type { CrewKeyStore } from "../cli/crew-keychain.js";

export interface MemoryKeyStore extends CrewKeyStore {
  readonly items: Map<string, string>;
}

export function memoryKeyStore(): MemoryKeyStore {
  const items = new Map<string, string>();
  return {
    kind: "keychain",
    items,
    async save(account, secret) {
      items.set(account, secret);
    },
    async read(account) {
      return items.get(account);
    },
    async remove(account) {
      items.delete(account);
    }
  };
}
