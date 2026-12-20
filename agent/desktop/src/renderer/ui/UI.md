# The ui layer

One component for each recurring element of the desktop app. Import from `renderer/ui/index.js`.
Styles live in `ui/controls.css`, `ui/overlays.css` and `ui/content.css`, are imported once by
`style.css`, and use only the tokens below. Every component has a happy-dom unit test next to it.

## Tokens (style.css)

| Token | Use |
|---|---|
| `--shadow-popover` | menus, popovers, hover cards (`shadow-popover` utility) |
| `--shadow-overlay` | dialogs and sheets (`shadow-overlay`) |
| `--color-scrim` | every modal backdrop; the dark arm stays visible on the dark background |
| `--color-warning`, `--color-warning-soft` | "waiting for you" (approvals). Never accent, never danger |
| `--color-danger-soft` | danger hover tint |
| `--color-selected`, `--color-hover` | the chosen row (sidebar, lists, settings nav) and the lighter hover under it |
| `--color-hover-strong` | hover inside a grey `Card`, a step darker than the card's fill |
| `--radius-control` 6px, `--radius-surface` 10px | controls, rows and menu items; popovers, dialogs and cards |
| `--text-kbd` 11, `--text-meta` 12/16, `--text-body` 13/20, `--text-ui` 14/18, `--text-heading` 16/22, `--text-title` 20/26 | the type scale; 11 is keycaps only |
| `--focus-ring-width`, `--focus-ring-offset` | the one 2px accent focus ring |
| `accent-color` on `:root` | native checkboxes, ranges and progress bars take the brand color |

`@theme` is `static`, so every token is in the compiled CSS even before a utility uses it.

Buttons (base `.button` in style.css): one height scale, md 32px and `.sm` 28px, 13/500 text, for
primary, secondary, `.ghost` and `.danger` alike, with one disabled style for every variant.

## Components

| Component | API |
|---|---|
| `Button` | `variant: primary\|secondary\|ghost\|danger`, `size: sm\|md`, `icon`; `buttonClass()` for a label or link that must look like one |
| `Card`, `CardActions` | `as: section\|figure\|div\|details`, `padding: normal\|compact\|flush`. The transcript card: grey fill, surface radius, no border, no shadow. Actions are ghost `Button size="sm"` in `CardActions` |
| `IconButton` | `label` (required), `icon`, `size: 24\|28\|32`, `tone: danger`, `pressed`. Square, 6px |
| `Menu` | `entries: MenuEntry[]` (item: `icon`, `hint`, `shortcut`, `checked`, `danger`, `disabled`, `submenu`; `heading`; `separator`), `anchor`, `label`, `close`, `side`, `align`, `width`. Arrows, Home/End, type-ahead, Enter, Escape |
| `ContextMenu`, `useMenu` | right-click wrapper; `open(target)`, `toggle(button)`, `close()` |
| `Popover` | `anchor`, `close`, `side`, `align`, `width`, `dismissible`. Portal and fixed coordinates; flips and clamps |
| `place`, `useFloatingPosition`, `rectOf` | the positioning helper behind Menu and Popover: flips to the roomier side, clamps 8px inside the window, returns `maxHeight` to scroll instead of overflow |
| `Select` | `value`, `options: {value,label,hint?,icon?,disabled?}[]`, `onChange`, `label`, `variant: field\|chip`. The shared Menu in place of a native `<select>` |
| `Segmented` | `value`, `options`, `onChange`, `label`, `size`. A radio group with arrow keys |
| `Switch` | 32x18 `role=switch` checkbox; `label` or `aria-labelledby` |
| `ModelName` | `id`, `showAlias`. The resolved display name through `ModelNames`/`useModelName`; the alias as a small muted note only with `showAlias`, otherwise in the tooltip |
| `Credits`, `formatCredits`, `creditsLabel`, `creditsFromUsd` | `credits` or `usd` (converted, never printed). Grouped, tabular, `<0.01` for dust |
| `ApprovalCard` | `title`, `summary`, `notes`, `onceOnly` (Allow once is the only allow), `target`, `targetIsCode`, `position`, `details`, `alwaysLabel`, `deciding`, `problem`, `mark`, `onDecide(deny\|allow-once\|allow-chat\|allow-always)`. Escape declines |
| `SettingsSection`, `SettingsRow` | the settings sheet's own classes; `controlId` labels the control by the row title, `stack` for wide controls |
| `Kbd`, `shortcutKeys` | a keycap; `keys` draws a whole shortcut in one cap ("⌘,") |
| `uiWords` | every word the layer shows, in one place |
