/**
 * The `User-Agent` exp-code sends on every gateway and platform call:
 * `exp-code/<version> (<platform>; node/<version>; <arch>)`.
 *
 * exp-code runs on Pi, which otherwise identifies every model call as `pi/<pi version> (...)`,
 * so the gateway reported exp-code traffic as Pi. The Experiential gateway classifies this
 * header as the `exp_code` calling application. It is reporting metadata only: nothing on the
 * platform decides money or access from it (harness credit follows the key `exp-code login`
 * minted, never this header).
 *
 * Model calls get it through Pi's client identity (the `client-identity.js` patch in
 * cli/pi-patches.ts, whose expression is `USER_AGENT_EXPRESSION`); exp-code's own requests (login
 * check, model listing, web search, platform tools) send `expCodeUserAgent()`.
 */

import { EXP_CODE_VERSION } from "./version.js";

/** The product token, without the runtime comment. */
export const EXP_CODE_PRODUCT = `exp-code/${EXP_CODE_VERSION}`;

/** The full `User-Agent` for this process. */
export function expCodeUserAgent(): string {
  return `${EXP_CODE_PRODUCT} (${process.platform}; node/${process.version}; ${process.arch})`;
}

/**
 * The same value as a JavaScript expression, for code patched into Pi: the version is fixed
 * when the patch is written, the runtime facts are read where it runs (the runner bundle is
 * built on one machine and run in a sandbox).
 */
export const USER_AGENT_EXPRESSION =
  `${JSON.stringify(`${EXP_CODE_PRODUCT} (`)} + process.platform + "; node/" + process.version + "; " + process.arch + ")"`;
