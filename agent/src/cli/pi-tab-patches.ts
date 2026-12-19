/**
 * The terminal UI's edits for tabs (tabs/controller.ts), applied with pi-ux-patches.ts's edits to
 * modes/interactive/interactive-mode.js.
 *
 * The UI's main loop waited for each prompt's whole run before it took the next input, so with a
 * run going on in a tab that was switched away from, the tab in front could not send anything
 * until the background run ended. The loop now waits for the run or a tab switch, whichever comes
 * first; the run goes on in its tab, and an error it ends with is shown in that tab. The startup
 * prompt (`exp-code "..."`) runs the same way.
 */

import type { Edit } from "./pi-patches.js";

/** The process-wide key of the running tab controller (tabs/install.ts). */
export const TABS_KEY = 'Symbol.for("exp-code.tabs")';

const RUN_PROMPT = `    /** exp-code: run a prompt in the current tab; resolve when it ends or another tab comes to the front. */
    async expRunPrompt(text, options) {
        const session = this.session;
        const running = session.prompt(text, options).catch((error) => {
            const errorMessage = error instanceof Error ? error.message : "Unknown error occurred";
            if (this.session === session)
                this.showError(errorMessage);
            else
                process[${TABS_KEY}]?.backgroundError(session, errorMessage);
        });
        await Promise.race([running, new Promise((resolve) => {
                this.expTabSwitched = resolve;
            })]);
        this.expTabSwitched = undefined;
    }
    async getUserInput() {`;

/** Edits to pi-coding-agent's modes/interactive/interactive-mode.js. */
export const TAB_INTERACTIVE_EDITS: Edit[] = [
  { find: "    async getUserInput() {", replace: RUN_PROMPT },
  {
    find: "        while (true) {\n            const userInput = await this.getUserInput();\n            try {\n                await this.session.prompt(userInput);\n            }\n            catch (error) {\n                const errorMessage = error instanceof Error ? error.message : \"Unknown error occurred\";\n                this.showError(errorMessage);\n            }\n        }",
    replace: "        while (true) {\n            const userInput = await this.getUserInput();\n            await this.expRunPrompt(userInput);\n        }"
  },
  {
    find: "        if (initialMessage) {\n            try {\n                await this.session.prompt(initialMessage, { images: initialImages });\n            }\n            catch (error) {\n                const errorMessage = error instanceof Error ? error.message : \"Unknown error occurred\";\n                this.showError(errorMessage);\n            }\n        }",
    replace: "        if (initialMessage) {\n            await this.expRunPrompt(initialMessage, { images: initialImages });\n        }"
  }
];
