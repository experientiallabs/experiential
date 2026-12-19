# The ui layer

One component for each recurring element of the desktop app, Crew and classic alike. Import from
`renderer/ui/index.js`. Styles live in `ui/controls.css`, `ui/overlays.css` and `ui/content.css`, are
imported once by `style.css`, and use only the tokens below. Every component has a happy-dom unit test
next to it. `tests/ui-gallery.spec.ts` renders all of them (opt in with `EXP_UI_GALLERY=1`, headless,
`--use-mock-keychain`).

Review ids: `X*` are cross-package items in `review/p1-3.md` section 2 (`p7 X*` in `review/p7-9.md`
section 4), `M*`, `S*` and `P*` are in `review/p4-6.md`.

## Tokens (style.css)

| Token | Use | Resolves |
|---|---|---|
| `--shadow-popover` | menus, popovers, toasts, hover cards (`shadow-popover` utility) | X4, p7 X3 |
| `--shadow-overlay` | dialogs and sheets (`shadow-overlay`) | X4, X10, p7 X2 |
| `--color-scrim` | every modal backdrop; dark arm `/.62`, visible on the dark background | P2, X10 |
| `--color-scrim-media`, `--color-on-scrim(-muted,-hover)` | the media viewer, dark in both themes | M14, S25 |
| `--color-warning`, `--color-warning-soft` | "waiting for you" (approvals, held hand-offs). Never accent, never danger | X6, M10, p7 X14 |
| `--color-danger-soft` | danger hover tint | |
| `--color-selected`, `--color-hover` | the chosen row (sidebar, lists, settings nav) and the lighter hover under it; light `#e4e4e4` over `#f1f1f1`, dark `.12` over `.05`, so a hovered row never reads as the open one (round 4 M19). A selected sidebar name is 600 | X8, p7 X10, M19 |
| `--color-hover-strong` | hover inside a grey `Card` (ghost buttons, links, options), a step darker than the card's fill where `--color-hover` would vanish; light `#ebebeb`, dark `.08` | round 5 N14 |
| `--radius-control` 6px, `--radius-surface` 10px | controls/rows/menu items; popovers/dialogs/cards (`rounded-control`, `rounded-surface`) | radii findings |
| `--text-kbd` 11, `--text-meta` 12/16, `--text-body` 13/20, `--text-ui` 14/18, `--text-heading` 16/22, `--text-title` 20/26 | type scale (`text-meta` etc. utilities). 11 is keycaps only; dialog titles are `--text-title` | X10, X16, p7 X2 |
| `--focus-ring-width`, `--focus-ring-offset` | the one 2px accent focus ring | X5 p7 |
| `--avatar-<color>`, `--avatar-ink` | the bot palette, read by `.crew-avatar` and `ui/Avatar` | X9 |
| `accent-color` on `:root` | native checkboxes, radios, ranges, progress take the brand color | X12, review top 3 |

`@theme` is `static`, so every token is in the compiled CSS even before a utility uses it.

Buttons (base `.button` in style.css): one height scale, md 32px and `.sm` 28px, 13/500 text, for
primary, secondary, `.ghost` and `.danger` alike; the old `.button.primary { padding: 11px 16px }` is
gone. One disabled style for every variant: `--color-surface-subtle` fill, `--color-muted-2` text, never
a pale accent (X2, S6, p7 X4).

## Components

| Component | API | Resolves |
|---|---|---|
| `Button` | `variant: primary\|secondary\|ghost\|danger`, `size: sm\|md`, `icon`; `buttonClass()` for a label or link that must look like one | X2, X3, S6, p7 X4 |
| `Card`, `CardActions` | `as: section\|figure\|div\|details`, `padding: normal\|compact\|flush`, `className`, any section attributes. THE transcript card for everything a bot made, asked or did in the conversation (files changed, board card, question, credential, sign-in, connector, widget, skill, automation, hand-off, computer steps, data, meetings, media): grey `--color-surface-subtle` fill, `--radius-surface`, no border, no shadow, 8px block margin, never a card in a card. `compact` for one-line strips (Worked for, an automation, steps), `flush` for a frame that fills it (a widget, a local app). Base rules are in `:where()` so a feature's own class may lay it out (a row, its gap) without restating the fill. Actions go in `CardActions` as ghost `Button size="sm"` (first label lines up with the text); a form's submit may be the one primary; never a bordered secondary inside a card. Classic chat may use it for its tool cards | round 5 N14, S10 |
| `IconButton` | `label` (required), `icon`, `size: 24\|28\|32`, `tone: danger`, `pressed`. Square, 6px | M6, M7, S34 round controls |
| `Dialog` | `title`, `children` (body), `footer`, `onClose`, `onSubmit` (makes it a form), `dirty`, `width: form\|wide`, `role`, `initialFocus`. Fixed header and footer, scrolling body; hairlines only while content scrolls under them; focuses the first field (never the close X); Escape closes; backdrop click closes unless `dirty` | X10, review top 4, p7 X2, P24 |
| `ConfirmDialog` | `request: {title, body?, action, danger?, cancel?}`, `answer(confirmed)` called once | X10 |
| `Menu` | `entries: MenuEntry[]` (item: `icon`, `hint` (wraps to two lines), `shortcut`, `checked`, `danger`, `disabled`, `submenu`; `heading`; `separator`), `anchor`, `label`, `close`, `side`, `align`, `width` (at least this wide, a Select field's menu matches its field, never wider than the window). 32px rows, 14/18, icon gutter all-or-none, check in the gutter, submenus fly out right, arrows/Home/End/type-ahead/Enter/Escape, ArrowRight/Left for submenus | X5, p7 X3, menu ellipsis cut-off |
| `ContextMenu`, `useMenu` | right-click wrapper; `open(target)`, `toggle(button)`, `close()` | X5 |
| `Popover` | `anchor`, `close`, `side`, `align`, `width`, `dismissible`. Portal + fixed coordinates, flips and clamps | hover card clipped, M12, P14 |
| `place`, `useFloatingPosition`, `rectOf` | the positioning helper behind Menu and Popover: flips to the roomier side, clamps 8px inside the window, returns `maxHeight` to scroll instead of overflow. A menu at a point (right click) that fits the window shifts up to stay whole instead of flipping or scrolling (round 4 M9) | p7 X3, M9 |
| `Tabs`, `TabPanel` | `tabs: {id,label,count?,icon?}[]`, `selected`, `onSelect`, `label`, `idBase`. 32px underline tabs (inset 2px ink), tabs that do not fit go behind More, the selected tab never hides; `splitTabs` is the pure rule | X11, review top 9, p7 X1 |
| `ToastProvider`, `useToast` | `push(text, {undo?, action?})` returns an id; `dismiss(id)`. The text wraps to three lines (never cut to one); `action` is the remedy's one button ("Open Voice settings"). Bottom-start (`--ui-toast-bottom`, default 104px, above the composer; the palette is at the top), 340px max, 6s, pauses on hover, three at most. `anchor` (+ `watchAnchor`) lets an app center the stack on its own column above its message box, 420px max: Crew's `crew/toast-anchor.ts` keeps toasts off the sidebar footer and panels (round 4 M12) | X14, p7 X6, P4-6 toasts, M12 |
| `Select` | `value`, `options: {value,label,hint?,icon?,disabled?}[]`, `onChange`, `label`, `variant: field\|chip`. Replaces native `<select>` with the shared Menu; a field's menu is the field's width (220 at least) | X12, review top 3, M21 |
| `DateTimeField` | `mode: date\|time\|datetime`, `value`/`onChange` as the native inputs' strings (`YYYY-MM-DD`, `HH:MM`, `YYYY-MM-DDTHH:MM`, `""` empty), `label`, `id`, `clearable`, `min` (first day), `step` (minutes, 30), `disabled`. Replaces `<input type=date\|time\|datetime-local>`: a `Select`-height field opening a `Popover` with a six-week month grid (30px days, 6px radius, today ringed in accent, chosen day accent-filled; arrows, Page Up/Down a month, Shift a year, Home/End the week, Enter, Escape) and a typed hh:mm (`9`, `930`, `9:30 pm`, `21h30`; a wrong one is flagged) over a list of times. Week start, month, weekday and time text follow the document's `lang` through Intl; arrows mirror in RTL. Pure arithmetic in `calendar.ts` | native date pickers |
| `Segmented` | `value`, `options`, `onChange`, `label`, `size`. 6px track, 2px padding, 24px segments, radio group with arrows | X12, P20 |
| `Checkbox` | native input drawn with tokens; `label`, `description`, `indeterminate` | X12 |
| `RadioGroup` | `value`, `options: {value,label,description?,disabled?}[]`, `onChange`, `label` | X12 |
| `Switch` | 32x18 `role=switch` checkbox; `label` or `aria-labelledby` | X12, p7 X7 |
| `Chip` | 24px quiet chip, no border or fill at rest; span when it labels, button when it acts; `selected` | X13 chips, pill spam |
| `Avatar` | `name`, `color`, `size: 20\|24\|32\|36\|64`, `src`, `status: working\|waiting\|queued`. Circle only; initial until the picture loads or if it fails | X9, M3, P10 |
| `ModelName` | `id`, `showAlias`. Resolved display name through `ModelNames`/`useModelName`; alias as a small muted note only with `showAlias`, otherwise only in the tooltip | X1, M2, S14 |
| `Credits`, `formatCredits`, `creditsLabel`, `creditsFromUsd` | `credits` or `usd` (converted, never printed). Grouped, tabular, `<0.01` for dust | M1, S18 |
| `ApprovalCard` | `title` (human), `summary` (one line), `notes` (muted lines: why it always asks, a server's own claim), `onceOnly` (sensitive: Allow once is the only allow), `target`, `targetIsCode`, `position`, `details`, `alwaysLabel`, `deciding`, `problem`, `mark`, `onDecide(deny\|allow-once\|allow-chat\|allow-always)`. Our mark, tint card, no monogram, no mono tool id, no inner hairline; Escape declines | M11, p4-6 approval row |
| `MediaViewer` | `items: {kind,src,title,meta?,thumb?,alt?}[]`, `index`, `onIndex`, `onClose`, `filmstrip`, `onDownload`. Dark scrim, fit to window, 36px square steps, "2 of 5", arrows and Escape | M14, S25 |
| `EmptyState` | `children` (one line), `action`, `layout: list\|page`, `icon` (page only) | S11, P17, S24, p7 X9 |
| `SettingsSection`, `SettingsRow` | the settings sheet's own classes; `controlId` labels the control by the row title, `stack` for wide controls. `components/SettingsSections.tsx` now re-exports these | settings consistency |
| `StatusDot` | `status: on\|working\|waiting\|off\|error` + words; waiting is `--color-warning` | X6, M10, M16 |
| `Badge` | `count`, `tone: quiet\|attention`. A tabular count, hidden at 0, `99+`; not a pill | count badges in headers |
| `Kbd`, `shortcutKeys` | a keycap, 20px, 11px sans so glyphs match letters. `children` is one key; `keys` is a whole shortcut in ONE cap with its keys 4px apart ("⌘,"), how shortcuts are shown (round 4 P5) | X15, p7 X8, P5 |
| `UiText`, `useUiText`, `englishUiWords` | every word the layer shows. Crew provides its translated pack once at its root so adoption adds no hard-coded English (the locales test scans `crew/`) | locales |

## Checklist for fixers

Adopt per surface; delete the old rule or component in the same change (no parallel styles).

1. Crew root: wrap in `<UiText.Provider value={...}>` built from Crew locale keys (add keys such as
   `common.cancel`, `common.close`, `ui.undo`, `ui.more`, `ui.details`, ... to `en.ts` and every pack),
   and in `<ToastProvider>`.
2. Buttons: `.crew-primary` -> `Button variant="primary"`. Delete every per-surface `.button` padding
   override (`.crew-card-actions .button`, `.screen-actions .button`, `.bb-* .button`, `.sandbox-* .button`,
   `.crew-bp-* .button`, `.meetings-* .button`, `.board-new.button.primary`, `.data-tab-bar .button`,
   `.inbox-callout-actions .button`, ...): use `size="sm"` (28px) in cards, headers and the composer,
   md (32px) in dialogs and settings. Never a local disabled style.
3. Send button (all composers, map composer included): `IconButton size={32}` with the accent fill via
   `className`, 6px radius; delete `rounded-full` and `.crew-map-send { border-radius: 999px }` (X3).
4. Any `border-radius: 999px` / `rounded-full` on a control (play, hang-up, viewer steps, attachment x,
   date circles, step badges) -> `IconButton` or 6px. Circles are avatars only.
5. Shadows: replace every literal `box-shadow` on a menu/popover/toast/card (`0 12px 40px`, `0 8px 24px`,
   `0 12px 38px`, ...) with `var(--shadow-popover)`; dialogs `var(--shadow-overlay)`; in-page cards none
   (`.crew-map-card`).
6. Backdrops: `.crew-dialog::backdrop`, `.screen-dialog::backdrop`, `.bb-dialog::backdrop`,
   `.skill-dialog::backdrop`, `.preview-modal::backdrop`, `.settings-sheet::backdrop`, viewer -> `var(--color-scrim)`.
7. Dialogs: `.crew-dialog` forms (25 files) -> `Dialog`; `crew/ConfirmDialog.tsx` -> `ui/ConfirmDialog`
   (same `ConfirmRequest`). Remove `useEffect(() => showModal())` copies; the first field takes focus.
8. Menus: `crew/chat/Menu.tsx` (`.crew-chat-menu`), `.crew-menu` (10 files), browser `Menu.tsx`, the
   snooze and "Time per turn" menus -> `ui/Menu` (submenus and `checked` rows, not "(current)" text).
9. Positioning: hover cards (`.md-hovercard`), approval panel, finder/board/file menus -> `Popover` or
   `Menu`; never `position: absolute` inside a scroller.
10. Tabs: `.crew-bp-tabs`, `.crew-tabs`, question tabs, About/Room tabs, profile tabs -> `Tabs` (delete
    `overflow-x: auto`, wrap and negative-margin underline rules). Filter rows stay `Segmented`.
11. Toasts: `crew/Toasts.tsx` + `useToasts` and `.crew-toast(s)` (ink, top-center), the workflow undo pill,
    p9 banners used as confirmations -> `useToast().push`.
12. Native `<input type="date" | "time" | "datetime-local">` -> `DateTimeField` (keep the form's string state).
    Native `<select>` (40 files), raw checkboxes (49) and radios (23) in product chrome -> `Select`,
    `Checkbox`, `RadioGroup`; `.browser-access-switch` and other switches -> `Switch`.
13. Warning color: every `#a35d00` / `#ffd28a` / amber literal (11 files) and `.crew-avatar-status[data-state="approval"]`
    -> `var(--color-warning)`; "needs you" never danger or accent.
14. Selected rows: `.thread-row.current`, sidebar bot/channel rows, files/finder/meeting lists ->
    `background: var(--color-selected)` + weight 500; accent only for focus, links, primary.
15. Avatars: `BotAvatar` renders through `Avatar` (or keeps `.crew-avatar` with weight 600); delete
    `data-crop` rounded/square, the crop chooser in `AvatarCrop.tsx`/`AvatarPicker.tsx`; sizes 20/24/32/36/64.
16. Model labels: every rendered model id -> `<ModelName id=... />`; `showAlias` only in the model picker and
    a bot's model setting. Remove model labels from message heads (X1).
17. Money: any `$`/`toFixed(2)` cost and local `formatCredits`/`creditsLabel` (`crew/features/shell/api.ts`,
    `components/TurnView.tsx`) -> `ui/Credits`.
18. Approvals: `crew/chat/cards/ApprovalCard.tsx`, `components/Connectors.tsx` tool review, computer (`CU`
    monogram), voice and browser asks -> `ui/ApprovalCard`; the caller maps its request to `title`,
    `summary`, `target` and keeps the decide logic.
19. Viewers: p5 `MediaViewer`, p6 `FrameStrip` dialog, browser step modal -> `ui/MediaViewer` (title is the
    prompt or step label, never a file name or URL).
20. Empty states: multi-line, titled or icon-stacked empties -> `EmptyState` with one line and one action.
21. Keycaps: `.settings-kbd`, `.crew-chat-kbd`, palette and shortcut sheet caps -> `Kbd`.
22. Status words and counts: header pills, "6" count pills -> `StatusDot` / `Badge`.
23. Settings: hand-written `.settings-row` markup in `crew/settings-panel` -> `SettingsRow` with `controlId`.
24. Transcript cards: every card a bot shows in the conversation is `Card` (grey, no border); its actions are ghost (`CardActions`). Do not add a per-feature fill, border, radius or padding for a transcript card.
