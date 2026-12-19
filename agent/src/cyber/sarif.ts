/** A narrow SARIF 2.1.0 profile for trusted, completed reports. Never resolve a URI or copy messages. */
function record(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function required(ok: unknown): asserts ok {
  if (!ok) throw new Error("Incomplete SARIF comparison");
}

function one(value: unknown): Record<string, unknown> {
  required(Array.isArray(value) && value.length === 1 && record(value[0]));
  return value[0];
}

function identifier(value: unknown): value is string {
  return typeof value === "string" && value.trim().length > 0 && !/\p{Cc}/u.test(value);
}

function checkInvocation(invocation: Record<string, unknown>) {
  required(invocation.executionSuccessful === true && (invocation.exitCode === undefined || invocation.exitCode === 0)
    && invocation.exitSignalName === undefined && invocation.exitSignalNumber === undefined
    && invocation.processStartFailureMessage === undefined);
  for (const notices of [invocation.toolExecutionNotifications, invocation.toolConfigurationNotifications]) {
    if (notices === undefined) continue;
    required(Array.isArray(notices) && notices.every(notice => record(notice) && notice.exception === undefined
      && (notice.level === undefined || notice.level === "warning" || notice.level === "note" || notice.level === "none")));
  }
}

function pathOf(uri: unknown): string {
  required(typeof uri === "string" && uri.length <= 4096 && !/[?#]|%(?:2f|5c)/i.test(uri));
  // reviewPr validates decoded paths, including traversal, control characters and absolute paths.
  return decodeURIComponent(uri);
}

function extract(document: unknown, revision: string) {
  required(record(document) && document.version === "2.1.0" && document.inlineExternalProperties === undefined);
  const run = one(document.runs);
  required(run.externalPropertyFileReferences === undefined && run.conversion === undefined);
  checkInvocation(one(run.invocations));
  const { repositoryUri, revisionId } = one(run.versionControlProvenance);
  required(revisionId === revision && identifier(repositoryUri) && URL.canParse(repositoryUri));

  required(record(run.tool) && run.tool.extensions === undefined && record(run.tool.driver));
  const { name, version, semanticVersion, rules } = run.tool.driver;
  required(identifier(name) && (version !== undefined || semanticVersion !== undefined)
    && (version === undefined || identifier(version)) && (semanticVersion === undefined || identifier(semanticVersion)));
  required(Array.isArray(rules) && rules.length <= 50_000);
  const descriptors = new Map<string, { index: number; precision: unknown }>();
  for (const [index, rule] of rules.entries()) {
    required(record(rule) && identifier(rule.id) && !descriptors.has(rule.id));
    descriptors.set(rule.id, { index, precision: record(rule.properties) ? rule.properties.precision : undefined });
  }

  required(Array.isArray(run.results) && run.results.length <= 50_000);
  const findings = run.results.map((result: unknown) => {
    required(record(result) && typeof result.ruleId === "string" && result.rule === undefined);
    const rule = descriptors.get(result.ruleId);
    required(rule && (result.ruleIndex === undefined || result.ruleIndex === rule.index));
    required(result.suppressions === undefined && (result.kind === undefined || result.kind === "fail")
      && (result.baselineState === undefined || result.baselineState === "new"
        || result.baselineState === "unchanged" || result.baselineState === "updated"));
    required(record(result.message) && (typeof result.message.text === "string" || typeof result.message.id === "string"));
    required(record(result.partialFingerprints));
    const { physicalLocation } = one(result.locations);
    required(record(physicalLocation) && record(physicalLocation.artifactLocation) && record(physicalLocation.region));
    const { uri, uriBaseId, index } = physicalLocation.artifactLocation;
    required(uriBaseId === undefined && index === undefined);
    // Precision and primaryLocationLineHash follow GitHub's SARIF conventions. Severity is not confidence.
    const { precision } = rule;
    required(precision === "very-high" || precision === "high" || precision === "medium" || precision === "low");
    return {
      rule: result.ruleId, path: pathOf(uri), line: physicalLocation.region.startLine,
      fingerprint: result.partialFingerprints.primaryLocationLineHash, confidence: precision === "very-high" ? "high" : precision,
    };
  });
  return { repositoryUri, name, version, semanticVersion, report: { complete: true, findings } };
}

/** Only a trusted supervisor can bind provenance to an independently configured repository. */
export function expectedOrigin(uri: string): string {
  required(identifier(uri) && !/[?#\\\s]|%(?![\da-f]{2})/i.test(uri));
  const url = new URL(uri);
  required(url.protocol === "https:" && !url.username && !url.password && url.pathname !== "/" && url.href === uri);
  return uri;
}

/** Unmarked input is the native comparison. A failed conversion invalidates the whole comparison. */
export function normalizeReports(input: unknown, expected?: { repositoryUri: string }): unknown {
  if (!record(input) || !Object.hasOwn(input, "format")) return input;
  try {
    const { format, checks, baseSha, headSha, ...rest } = input;
    required(format === "sarif-2.1.0" && Array.isArray(checks) && checks.length <= 64
      && typeof baseSha === "string" && typeof headSha === "string" && baseSha !== headSha);
    required(Object.keys(rest).every(key => key === "complete" || key === "changes" || key === "renames"));
    let repository = expected === undefined ? undefined : expectedOrigin(expected.repositoryUri);
    const normalized = checks.map((check: unknown) => {
      required(record(check) && Object.keys(check).length === 3 && typeof check.name === "string");
      const base = extract(check.base, baseSha);
      const head = extract(check.head, headSha);
      repository ??= base.repositoryUri;
      required(base.repositoryUri === repository && head.repositoryUri === repository
        && base.name === head.name && base.version === head.version && base.semanticVersion === head.semanticVersion);
      return { name: check.name, base: base.report, head: head.report };
    });
    return { ...rest, baseSha, headSha, checks: normalized };
  } catch {
    return null;
  }
}
