import type { ImportFailure } from "./api.js";

/** A cookie in the shape Playwright's `addCookies` takes. */
export interface ImportedCookie {
  name: string; value: string; domain: string; path: string; expires: number;
  httpOnly: boolean; secure: boolean; sameSite: "Strict" | "Lax" | "None";
}

export class ImportProblem extends Error {
  constructor(readonly reason: ImportFailure, message: string) { super(message); }
}
