// The ways to reach places: "Add a place…" in the one "+" menu and Cmd+K, and the message box's "+" row.
import { t } from "../../locales/use-locale.js";
import { composerAccessories } from "../../slots/composer.js";
import { paletteCommands } from "../../slots/palette.js";
import { newItems } from "../../slots/workspace.js";
import { PlaceRow } from "../../places/PlaceRow.js";
import { addPlace } from "../../places/PlacesRail.js";

newItems.register({ id: "add-place", order: 85, label: () => t("shellui.places.addItem"), run: () => addPlace() });
paletteCommands.register({ id: "add-place", order: 89, label: () => t("shellui.places.add"), run: () => addPlace() });
composerAccessories.register({ id: "places-work-in", order: 42, render: ({ chat }) => chat.kind === "bot" ? <PlaceRow chat={chat} /> : null });
