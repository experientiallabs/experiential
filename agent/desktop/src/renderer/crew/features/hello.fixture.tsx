import { useEffect, useState } from "react";
import { Hand } from "lucide-react";
import type { HelloApi, HelloExtension } from "../../../main/crew-features/hello.fixture.js";
import { Section } from "../CrewSidebar.js";
import { chatMenuItems } from "../slots/chat-menu.js";
import { composerAccessories } from "../slots/composer.js";
import type { CrewView } from "../slots/types.js";
import { useComposerMenu } from "../composer/accessory-menu.js";
import { messageRenderers, toolRenderer } from "../slots/messages.js";
import { profileTabs } from "../slots/profile-tabs.js";
import { sidebarSections } from "../slots/sidebar.js";
import { crewFeature, extensionOf, useCrewFeatureEvent } from "../view.js";
import { Card } from "../../ui/index.js";

const api = crewFeature<HelloApi>("hello");

function Greetings() {
  const [count, setCount] = useState<number | null>(null);
  useEffect(() => { void api.count().then(setCount, () => setCount(null)); }, []);
  useCrewFeatureEvent("hello", "greeted", () => void api.count().then(setCount));
  return <Section title="Hello"><p className="px-2 py-1 text-xs text-muted">{count === null ? "No greetings yet." : `${count} greetings`}</p></Section>;
}

/**
 * The worked example of EXTENDING.md, kept as a test fixture: a real feature registers its entries
 * at the top level of its file and is imported from `features/index.ts`. This one registers on
 * request, so tests can add and remove it.
 */
export function registerHello(): () => void {
  sidebarSections.register({ id: "hello", order: 50, render: () => <Greetings key="hello" /> });
  profileTabs.register({ id: "hello", label: "Hello", appliesTo: ["bot"], place: "panel", render: ({ bot }) =>
    <p className="text-xs text-muted">{bot?.name} waved {extensionOf<HelloExtension>(bot, "hello")?.waves ?? 0} times.</p> });
  messageRenderers.register(toolRenderer({ id: "hello-wave", tool: "hello_wave", render: ({ tool }) =>
    <Card className="crew-handoff" aria-label="Wave"><Hand size={14} /> {tool.done ? tool.output : "Waving..."}</Card> }));
  composerAccessories.register({ id: "hello", render: ({ view }) => <HelloAccessory view={view} /> });
  chatMenuItems.register({ id: "hello", label: "Say hello", run: async (record, view) => { view.report(await api.greet("name" in record ? record.name : "")); } });
  return () => {
    for (const slot of [sidebarSections, profileTabs, composerAccessories, chatMenuItems]) slot.unregister("hello");
    messageRenderers.unregister("hello-wave");
  };
}

/** The example accessory: one "+" menu row that inserts a greeting (its own button outside a message box). */
function HelloAccessory({ view }: { view: CrewView }) {
  const inMenu = useComposerMenu("hello", [{ id: "hello", label: "Insert a greeting", icon: <Hand size={15} />, run: () => view.insert("Hello!") }], 60);
  return inMenu ? null : <button type="button" className="icon-button" aria-label="Insert a greeting" onClick={() => view.insert("Hello!")}><Hand size={14} /></button>;
}
