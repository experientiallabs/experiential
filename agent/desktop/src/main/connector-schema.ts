/**
 * Checks tool arguments against the tool's normalized input schema before a call leaves the app, so
 * a model's mistake comes back at once naming the first problem instead of reaching the server.
 * Covers the keywords tool schemas use in practice; unknown keywords are not enforced.
 */
import { createContext, Script } from "node:vm";

type Schema = Record<string, unknown>;

function typeOf(value: unknown): string {
  if (value === null) return "null";
  if (Array.isArray(value)) return "array";
  if (typeof value === "number") return Number.isInteger(value) ? "integer" : "number";
  return typeof value;
}
function matchesType(value: unknown, type: unknown): boolean {
  const actual = typeOf(value);
  const one = (expected: unknown) => expected === actual || (expected === "number" && actual === "integer");
  return Array.isArray(type) ? type.some(one) : typeof type !== "string" || one(type);
}
const at = (path: string) => path || "the arguments";

const compiled = new Map<string, RegExp | null>();
/** The pattern as a regular expression, or null when this engine cannot compile it. */
function compilePattern(pattern: string): RegExp | null {
  if (!compiled.has(pattern)) {
    let regex: RegExp | null = null;
    try { regex = new RegExp(pattern, "u"); } catch { try { regex = new RegExp(pattern); } catch { regex = null; } }
    if (compiled.size > 500) compiled.clear();
    compiled.set(pattern, regex);
  }
  return compiled.get(pattern) ?? null;
}
/** How long one server pattern may run against one key: a pattern can backtrack for hours on a short key. */
const PATTERN_TEST_MS = 50;
const patternScript = new Script("pattern.test(name)");
let patternContext: Record<string, unknown> | undefined;
/** Whether `name` matches, or null when the pattern ran out of time (it is not tried again). */
function patternMatches(source: string, regex: RegExp, name: string): boolean | null {
  patternContext ??= createContext(Object.create(null) as Record<string, unknown>);
  patternContext.pattern = regex;
  patternContext.name = name;
  try { return patternScript.runInContext(patternContext, { timeout: PATTERN_TEST_MS }) === true; }
  catch { compiled.set(source, null); return null; }
  finally { patternContext.pattern = undefined; patternContext.name = undefined; }
}
function patternEntries(patternProperties: unknown): { pattern: string; schema: unknown }[] {
  if (!patternProperties || typeof patternProperties !== "object" || Array.isArray(patternProperties)) return [];
  return Object.entries(patternProperties as Record<string, unknown>).map(([pattern, schema]) => ({ pattern, schema }));
}

/** The first way `value` does not fit `schema`, or null. `depth` bounds self-referencing schemas. */
export function schemaProblem(value: unknown, schema: unknown, path = "", depth = 0): string | null {
  if (!schema || typeof schema !== "object" || depth > 32) return null;
  const s = schema as Schema;
  for (const key of ["anyOf", "oneOf"] as const) {
    const options = s[key];
    if (Array.isArray(options) && options.length && options.every(option => schemaProblem(value, option, path, depth + 1) !== null)) {
      return `${at(path)} does not match any allowed form`;
    }
  }
  if (Array.isArray(s.allOf)) for (const part of s.allOf) { const problem = schemaProblem(value, part, path, depth + 1); if (problem) return problem; }
  if (s.type !== undefined && !matchesType(value, s.type)) return `${at(path)} should be ${Array.isArray(s.type) ? s.type.join(" or ") : String(s.type)}, not ${typeOf(value)}`;
  if (Array.isArray(s.enum) && !s.enum.some(option => JSON.stringify(option) === JSON.stringify(value))) return `${at(path)} should be one of ${s.enum.map(option => JSON.stringify(option)).join(", ").slice(0, 200)}`;
  if ("const" in s && JSON.stringify(s.const) !== JSON.stringify(value)) return `${at(path)} should be ${JSON.stringify(s.const)}`;
  if (typeof value === "string") {
    if (typeof s.minLength === "number" && value.length < s.minLength) return `${at(path)} should have at least ${s.minLength} characters`;
    if (typeof s.maxLength === "number" && value.length > s.maxLength) return `${at(path)} should have at most ${s.maxLength} characters`;
  }
  if (typeof value === "number") {
    if (typeof s.minimum === "number" && value < s.minimum) return `${at(path)} should be at least ${s.minimum}`;
    if (typeof s.maximum === "number" && value > s.maximum) return `${at(path)} should be at most ${s.maximum}`;
  }
  if (Array.isArray(value)) {
    if (typeof s.minItems === "number" && value.length < s.minItems) return `${at(path)} should have at least ${s.minItems} items`;
    if (typeof s.maxItems === "number" && value.length > s.maxItems) return `${at(path)} should have at most ${s.maxItems} items`;
    if (s.items && typeof s.items === "object" && !Array.isArray(s.items)) {
      for (let i = 0; i < value.length; i++) { const problem = schemaProblem(value[i], s.items, `${path || "arguments"}[${i}]`, depth + 1); if (problem) return problem; }
    }
  }
  if (value && typeof value === "object" && !Array.isArray(value)) {
    const object = value as Record<string, unknown>;
    const properties = (s.properties && typeof s.properties === "object" ? s.properties : {}) as Record<string, unknown>;
    if (Array.isArray(s.required)) for (const name of s.required) {
      if (typeof name === "string" && object[name] === undefined) return `${path ? path + "." : ""}${name} is required`;
    }
    const patterns = patternEntries(s.patternProperties);
    for (const [name, item] of Object.entries(object)) {
      const child = `${path ? path + "." : ""}${name}`;
      let matched = Object.hasOwn(properties, name);
      if (matched) { const problem = schemaProblem(item, properties[name], child, depth + 1); if (problem) return problem; }
      for (const { pattern, schema: patternSchema } of patterns) {
        // A pattern the app cannot compile or run in time is unknown, so it counts as matching rather than rejecting the key.
        const regex = compilePattern(pattern);
        const matches = regex ? patternMatches(pattern, regex, name) : null;
        if (matches === false) continue;
        matched = true;
        if (matches) { const problem = schemaProblem(item, patternSchema, child, depth + 1); if (problem) return problem; }
      }
      if (matched) continue;
      if (s.additionalProperties === false) return `${child} is not a parameter of this tool`;
      else if (s.additionalProperties && typeof s.additionalProperties === "object") { const problem = schemaProblem(item, s.additionalProperties, child, depth + 1); if (problem) return problem; }
    }
  }
  return null;
}
