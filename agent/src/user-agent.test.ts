import { describe, expect, it } from "vitest";
import { EXP_CODE_PRODUCT, expCodeUserAgent, USER_AGENT_EXPRESSION } from "./user-agent.js";
import { EXP_CODE_VERSION } from "./version.js";

describe("exp-code User-Agent", () => {
  it("names exp-code and its version first, then the runtime", () => {
    expect(EXP_CODE_PRODUCT).toBe(`exp-code/${EXP_CODE_VERSION}`);
    expect(expCodeUserAgent()).toBe(`exp-code/${EXP_CODE_VERSION} (${process.platform}; node/${process.version}; ${process.arch})`);
    // The gateway's classifier reads the leading product token (exp.runtime.gateway.client_apps).
    expect(expCodeUserAgent()).toMatch(/^exp-code\//);
    expect(expCodeUserAgent()).not.toMatch(/^pi\b/);
  });

  it("patches into Pi as an expression that evaluates to the same value where it runs", () => {
    expect(new Function(`return ${USER_AGENT_EXPRESSION};`)()).toBe(expCodeUserAgent());
  });
});
