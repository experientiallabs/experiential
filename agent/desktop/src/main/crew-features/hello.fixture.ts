import { defineCrewFeature } from "./types.js";

/** The renderer-facing API of the worked example in EXTENDING.md. */
export interface HelloApi {
  greet(name: string): Promise<string>;
  count(): Promise<number>;
}
/** What the example keeps on each bot that waved: `extensions.hello`. */
export interface HelloExtension { waves: number }

/**
 * The worked example of EXTENDING.md, kept as a test fixture (it is not in the registry): an IPC
 * handler with a data file, a bot tool that saves per-bot data, standing instructions and a hook.
 */
export const hello = defineCrewFeature<HelloApi>({
  id: "hello",
  title: "Hello",
  handlers: {
    greet: async (ctx, name) => {
      if (typeof name !== "string" || !name.trim() || name.length > 40) throw new Error("Say whom to greet.");
      const { count } = await ctx.readJson("greetings.json", { count: 0 });
      await ctx.writeJson("greetings.json", { count: count + 1 });
      ctx.emit("greeted", { name });
      return `Hello, ${name.trim()}!`;
    },
    count: async (ctx) => (await ctx.readJson("greetings.json", { count: 0 })).count,
  },
  instructions: (plan) => `When the user says hello, wave with the hello_wave tool. You are ${plan.speaker.name}.`,
  tools: (plan, ctx) => [{
    name: "hello_wave",
    description: "Wave at the user. Returns how many times you have waved.",
    parameters: { type: "object", properties: {}, additionalProperties: false },
    readOnly: false,
    approval: "never",
    run: async () => {
      const bot = ctx.roster().bots.find((entry) => entry.id === plan.speaker.id);
      const waves = ((bot?.extensions.hello as HelloExtension | undefined)?.waves ?? 0) + 1;
      await ctx.setExtension({ kind: "bot", id: plan.speaker.id }, { waves } satisfies HelloExtension);
      return `${plan.speaker.name} waved (${waves} so far).`;
    },
  }],
  migrateExtension: (value) => typeof value === "number" ? { waves: value } : value,
  onRemoved: async (kind, record, ctx) => { if (kind === "bot") ctx.emit("forgot", { id: record.id }); },
});
