import { scrubSecrets } from "../../../src/runner/secret-scrub.js";
import type { CustomServerSpec } from "../connector-spec.js";

/**
 * Secrets in a command server's arguments. A key typed into the Arguments box (or imported from another
 * tool's config) would be shown back in plain text whenever Edit details opens and copied into every
 * export. Instead it moves into the server's environment, which is stored encrypted, never sent to the
 * window and shown masked, and the argument keeps a reference, `${NAME}`, filled in when the server starts.
 */

/** Flags whose next argument (or `=value`) is a secret: `--token abc`, `--api-key=abc`. */
const SECRET_FLAG = /^--?(?:[\w-]*(?:key|token|secret|password|passwd|auth|credential)[\w-]*|pass|pat|bearer)$/i;
/** A reference the app itself owns: a name of the server's own environment, never the shell's. */
export const ARG_REF = /\$\{([A-Za-z_][A-Za-z0-9_]*)\}/g;
/** Names whose values are keys more often than not. */
const SECRET_NAME = /key|token|secret|pass|auth|credential|cookie|session|private|bearer|pat$|dsn/i;

/** Whether an environment or argument value is a secret: by its name, its shape, or credentials in a URL. */
export function secretValue(name: string, value: string): boolean {
  if (!value) return false;
  if (SECRET_NAME.test(name) || scrubSecrets(value).count > 0) return true;
  try { const url = new URL(value); return !!(url.password || url.username); } catch { return false; }
}

const envName = (flag: string | undefined, taken: Set<string>): string => {
  const base = (flag?.replace(/^--?/, "").replace(/[^A-Za-z0-9]+/g, "_").toUpperCase() || "ARG_SECRET").replace(/^(\d)/, "_$1");
  let name = base;
  for (let n = 2; taken.has(name); n += 1) name = `${base}_${n}`;
  taken.add(name);
  return name;
};

/**
 * Moves secret-shaped arguments of a command server into its environment, leaving `${NAME}` in their
 * place. `blank` keeps the variable but not its value (an import: the person fills it in, masked).
 * Returns the spec unchanged for a URL server or one with no secret argument.
 */
export function liftSecretArgs(spec: CustomServerSpec, options: { blank?: boolean } = {}): { spec: CustomServerSpec; lifted: string[] } {
  if (spec.transport !== "stdio" || !spec.args?.length) return { spec, lifted: [] };
  const env = { ...spec.env };
  const taken = new Set(Object.keys(env));
  const lifted: string[] = [];
  const keep = (name: string, value: string) => { env[name] = options.blank ? "" : value; lifted.push(name); return `\${${name}}`; };
  const args = spec.args.map((arg, index) => {
    if (!arg || /^\$\{[A-Za-z_][A-Za-z0-9_]*\}$/.test(arg)) return arg;
    const inline = /^(--?[A-Za-z][A-Za-z0-9_-]*)=(.+)$/.exec(arg);
    if (inline && (SECRET_FLAG.test(inline[1]!) || scrubSecrets(inline[2]!).count > 0)) return `${inline[1]}=${keep(envName(inline[1], taken), inline[2]!)}`;
    const previous = spec.args![index - 1];
    if (previous && SECRET_FLAG.test(previous) && !arg.startsWith("-")) return keep(envName(previous, taken), arg);
    if (scrubSecrets(arg).count > 0) return keep(envName(previous?.startsWith("-") ? previous : undefined, taken), arg);
    return arg;
  });
  if (!lifted.length) return { spec, lifted };
  return { spec: { ...spec, args, env }, lifted };
}

/** The arguments a server starts with: each `${NAME}` of its own environment filled in. */
export function startArgs(spec: CustomServerSpec): string[] {
  return (spec.args ?? []).map((arg) => arg.replace(ARG_REF, (match, name: string) => spec.env && Object.hasOwn(spec.env, name) ? spec.env[name]! : match));
}
