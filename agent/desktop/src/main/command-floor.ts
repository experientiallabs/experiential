/**
 * The command safety floor: commands that could erase a home folder or a disk, or stop the computer.
 * Such a command always waits for the person, at every approval level (Full access included), and no
 * grant, allowlist entry or "Allow for this request" covers it. The reader is deliberately
 * conservative: it reads through launch wrappers (env, nice, timeout, stdbuf, setsid, ...), shells
 * started with `-c`, command substitutions (`$(...)`, backticks, a `case` inside one) and PowerShell's
 * encoded commands, and it asks when in doubt. A false alarm costs one click; a miss costs a home folder.
 */

/** Programs that only start the next word as a command, with the options each one takes a value for. */
const WRAPPERS: Readonly<Record<string, { valued?: readonly string[]; positional?: number }>> = {
  env: { valued: ["-u", "--unset", "-C", "--chdir", "-S", "--split-string"] },
  nice: { valued: ["-n", "--adjustment"] },
  timeout: { valued: ["-s", "--signal", "-k", "--kill-after"], positional: 1 },
  stdbuf: { valued: ["-i", "-o", "-e"] },
  setsid: {},
  ionice: { valued: ["-c", "--class", "-n", "--classdata", "-p", "--pid", "-P", "--pgid", "-u", "--uid"] },
  chrt: { positional: 1 },
  taskset: { positional: 1 },
  caffeinate: { valued: ["-t", "-w"] },
  nohup: {},
  sudo: { valued: ["-u", "-g", "-C", "-p", "-h", "-U", "-r", "-t"] },
  doas: { valued: ["-u", "-C"] },
  exec: {},
  command: {},
  builtin: {},
  time: {},
  xargs: { valued: ["-I", "-n", "-P", "-L", "-d", "-E", "-s", "-a"] },
};
const SHELLS = new Set(["sh", "bash", "zsh", "dash", "ksh", "fish", "eval"]);
const POWERSHELL = /^(?:powershell|pwsh)(?:\.exe)?$/i;
/** Targets whose recursive removal is never routine: a root, a home, everything here or above. */
const DANGEROUS_TARGET = /^(?:\/|\/\*|~|~\/|~\/\*|\*|\.|\.\/|\.\/\*|\.\.|\.\.\/|\$home|\$\{home\}|\$home\/|\$home\/\*|\$\{home\}\/|\/users|\/users\/|\/home|\/home\/|\/root|\/etc|\/usr|\/var|\/system|\/applications|\/library|[a-z]:\\?|[a-z]:\\\*|\$env:userprofile\\?|\$env:systemdrive\\?)$/i;

/** Why a command is under the floor, or null when nothing in it is. */
export function commandFloorReason(command: unknown): string | null {
  if (typeof command !== "string" || !command.trim()) return null;
  return readCommand(command, 0);
}

function readCommand(text: string, depth: number): string | null {
  if (depth > 6) return "nested too deep to read";
  // `${HOME}` reads as `$HOME`, so the braces below split nothing that matters.
  text = text.replace(/\$\{(\w+)\}/g, "$$$1");
  if (/:\s*\(\s*\)\s*\{[^}]*:\s*\|\s*:/.test(text)) return "fork bomb";
  // Every place a command can start: split on separators, pipes, substitutions and grouping. A `case`
  // pattern's `)` splits too, so a command after it is read on its own.
  for (const raw of text.split(/;|&&|\|\||\||&|\n|\r|`|\$\(|\(|\)|\{|\}/)) {
    const reason = readSimple(raw, depth);
    if (reason) return reason;
  }
  return null;
}

function words(text: string): string[] {
  return text.replace(/["']/g, " ").trim().split(/\s+/).filter(Boolean);
}

function base(word: string): string {
  return word.replace(/^\\/, "").split(/[\\/]/).pop()!.toLowerCase();
}

function readSimple(segment: string, depth: number): string | null {
  let tokens = words(segment);
  // Leading assignments (`FOO=1 rm ...`) and wrappers (`env`, `nice -n 5`, `timeout 5`, ...).
  for (let guard = 0; tokens.length && guard < 16; guard += 1) {
    const head = tokens[0]!;
    if (/^[A-Za-z_][A-Za-z0-9_]*=/.test(head)) { tokens = tokens.slice(1); continue; }
    const name = base(head);
    if (SHELLS.has(name)) {
      // `bash -c "..."` and `eval ...`: the rest is a command of its own (quotes already dropped).
      const at = name === "eval" ? 1 : tokens.findIndex((token, index) => index > 0 && /^-[a-z]*c[a-z]*$/i.test(token)) + 1;
      if (at > 0) return readCommand(tokens.slice(at).join(" "), depth + 1);
      return null;
    }
    const wrapper = WRAPPERS[name];
    if (!wrapper) break;
    let index = 1;
    while (index < tokens.length && tokens[index]!.startsWith("-")) {
      const option = tokens[index]!;
      index += 1;
      if (option === "--") break;
      if (wrapper.valued?.includes(option) && !option.includes("=")) index += 1;
    }
    // env's own assignments, then the positional values some wrappers take (timeout 5, taskset 0x1).
    while (name === "env" && index < tokens.length && /^[A-Za-z_][A-Za-z0-9_]*=/.test(tokens[index]!)) index += 1;
    index += wrapper.positional ?? 0;
    tokens = tokens.slice(index);
  }
  if (!tokens.length) return null;
  const name = base(tokens[0]!);
  const rest = tokens.slice(1);
  if (POWERSHELL.test(name)) return readPowerShell(rest, depth);
  return readProgram(name, rest);
}

function readProgram(name: string, args: string[]): string | null {
  const flags = args.filter((arg) => arg.startsWith("-"));
  const targets = args.filter((arg) => !arg.startsWith("-"));
  const recursive = flags.some((flag) => /^-[a-z]*r/i.test(flag) && !flag.startsWith("--") || flag === "--recursive");
  switch (name) {
    case "rm": case "rmdir": case "unlink":
      if ((recursive || name !== "rm") && targets.some(dangerous)) return "removes a whole folder tree";
      if (targets.some((target) => /^(?:\/|~|\$home)\/?$/i.test(target))) return "removes a whole folder tree";
      return null;
    case "find":
      return args.includes("-delete") && targets.slice(0, 1).some(dangerous) ? "removes a whole folder tree" : null;
    case "chmod": case "chown": case "chgrp":
      return recursive && targets.some(dangerous) ? "changes permissions of a whole folder tree" : null;
    case "dd":
      return args.some((arg) => /^of=\/dev\//i.test(arg)) ? "writes to a disk" : null;
    case "shred": case "wipefs": case "fdisk": case "sfdisk": case "parted": case "diskpart": case "format":
      return "erases a disk";
    case "diskutil":
      return args.some((arg) => /^(?:erase|zero|secureerase|partitiondisk|reformat|apfs)/i.test(arg)) ? "erases a disk" : null;
    case "shutdown": case "reboot": case "halt": case "poweroff": case "init":
      return name === "init" && !args.some((arg) => /^[06]$/.test(arg)) ? null : "stops the computer";
    case "remove-item": case "ri": case "del": case "erase": case "rd":
      return (flags.some((flag) => /^-r(?:ecurse)?$/i.test(flag) || /^\/s$/i.test(flag)) || args.some((arg) => /^\/s$/i.test(arg)))
        && args.filter((arg) => !/^[-/]/.test(arg)).some(dangerous) ? "removes a whole folder tree" : null;
    case "format-volume": case "clear-disk": case "initialize-disk": case "stop-computer": case "restart-computer":
      return "erases a disk or stops the computer";
    default:
      if (/^mkfs(?:\.|$)/.test(name)) return "erases a disk";
      return null;
  }
}

function dangerous(target: string): boolean {
  return DANGEROUS_TARGET.test(target) || DANGEROUS_TARGET.test(target.replace(/\/{2,}$/, "/"));
}

/** PowerShell: an encoded command is decoded and read; `-Command ...` is read as PowerShell text. */
function readPowerShell(args: string[], depth: number): string | null {
  for (let index = 0; index < args.length; index += 1) {
    const option = args[index]!.toLowerCase();
    if (!option.startsWith("-")) continue;
    // Any prefix of -EncodedCommand (-e, -ec, -enc, ...) takes the next word as UTF-16LE base64.
    if (option.length > 1 && ("-encodedcommand".startsWith(option) || option === "-ec")) {
      const decoded = decodeUtf16(args[index + 1] ?? "");
      if (decoded === null) return "runs an encoded command that could not be read";
      return readCommand(decoded, depth + 1);
    }
    if (option.length > 1 && "-command".startsWith(option)) return readCommand(args.slice(index + 1).join(" "), depth + 1);
  }
  // `powershell Remove-Item ...` with no option runs the words as a command.
  const first = args.findIndex((arg) => !arg.startsWith("-"));
  return first >= 0 ? readCommand(args.slice(first).join(" "), depth + 1) : null;
}

function decodeUtf16(value: string): string | null {
  if (!/^[A-Za-z0-9+/=]+$/.test(value)) return null;
  try {
    const text = Buffer.from(value, "base64").toString("utf16le");
    return text.trim() ? text : null;
  } catch { return null; }
}
