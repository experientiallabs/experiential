import { describe, expect, it } from "vitest";
import { crewColors, crewReplyStyles } from "../../../shared.js";
import { starterBots } from "../starters.js";
import { botTemplates, filterTemplates, nextFreeName, templateCategories } from "./templates.js";

describe("ready-made bot templates", () => {
  it("has 16 to 18 templates with unique names", () => {
    expect(botTemplates.length).toBeGreaterThanOrEqual(16);
    expect(botTemplates.length).toBeLessThanOrEqual(18);
    const names = botTemplates.map((template) => template.name.toLowerCase());
    expect(new Set(names).size).toBe(names.length);
  });

  it("does not reuse a starter bot's name", () => {
    const starters = new Set(starterBots.map((bot) => bot.name.toLowerCase()));
    expect(botTemplates.filter((template) => starters.has(template.name.toLowerCase()))).toEqual([]);
  });

  it("uses known colors, categories and reply styles", () => {
    for (const template of botTemplates) {
      expect(crewColors).toContain(template.color);
      expect(templateCategories).toContain(template.category);
      expect(crewReplyStyles).toContain(template.replyStyle);
    }
  });

  it("fills every category and writes real instructions", () => {
    for (const category of templateCategories) expect(botTemplates.some((template) => template.category === category)).toBe(true);
    for (const template of botTemplates) {
      expect(template.role.length).toBeGreaterThan(0);
      expect(template.description.length).toBeLessThanOrEqual(110);
      const sentences = template.personality.split(/(?<=\.)\s+/).length;
      expect(sentences).toBeGreaterThanOrEqual(3);
      expect(sentences).toBeLessThanOrEqual(6);
      expect(template.personality.length).toBeLessThanOrEqual(4000);
      expect(template.name.length).toBeLessThanOrEqual(40);
      expect(`${template.name} ${template.role} ${template.description} ${template.personality}`).not.toMatch(/[\u2013\u2014\u2212]/);
    }
  });

  it("picks the next free name", () => {
    expect(nextFreeName("Juniper", [{ name: "Forge" }])).toBe("Juniper");
    expect(nextFreeName("Juniper", [{ name: "juniper" }])).toBe("Juniper 2");
    expect(nextFreeName("Juniper", [{ name: "Juniper" }, { name: "Juniper 2" }])).toBe("Juniper 3");
  });

  it("filters by category and words", () => {
    expect(filterTemplates("", "Sales").every((template) => template.category === "Sales")).toBe(true);
    expect(filterTemplates("", "All")).toHaveLength(botTemplates.length);
    expect(filterTemplates("trip budget", "All").map((template) => template.name)).toEqual(["Harbor"]);
    expect(filterTemplates("trip", "Work")).toEqual([]);
  });
});
