import { describe, expect, it } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { mentionPattern, withMentions } from "./mentions.js";

describe("mentions", () => {
  const pattern = mentionPattern(["Nova", "nova", "Orin"])!;
  it("marks a bot's name in any case, never inside a longer word or an address", () => {
    const html = renderToStaticMarkup(<p>{withMentions("@Nova and @orin, not @Novak or mail@Nova, @all", pattern)}</p>);
    expect(html).toBe('<p><mark class="crew-mention">@Nova</mark> and <mark class="crew-mention">@orin</mark>, not @Novak or mail@Nova, <mark class="crew-mention">@all</mark></p>');
  });
  it("leaves text alone without anyone to mention", () => {
    expect(mentionPattern([])).toBeNull();
    expect(withMentions("@Nova hi", null)).toBe("@Nova hi");
  });
});
