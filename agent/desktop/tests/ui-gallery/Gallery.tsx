// Every ui component in one page, for the headless gallery screenshots (tests/ui-gallery.spec.ts).
// `?show=<overlay>` opens one overlay at a time: dialog, confirm, menu, submenu, select, tabs-more, media, toast, popover, date, time, datetime.
import { useEffect, useRef, useState, type ReactNode } from "react";
import { createRoot } from "react-dom/client";
import { Archive, Bell, Copy, FileText, Image, Pencil, Trash2 } from "lucide-react";
import { ModelNames } from "../../src/renderer/components/ModelPicker.js";
import {
  ApprovalCard, Avatar, Badge, Button, Checkbox, Chip, ConfirmDialog, Credits, DateTimeField, Dialog, EmptyState, IconButton, Kbd, MediaViewer, Menu,
  ModelName, Popover, RadioGroup, rectOf, Segmented, Select, SettingsRow, SettingsSection, StatusDot, Switch, Tabs, ToastProvider, useToast,
  type Anchor, type MenuEntry,
} from "../../src/renderer/ui/index.js";

const show = new URLSearchParams(location.search).get("show");
const names: Record<string, string> = { "experiential-large": "GPT Astra", "experiential-small": "Gemini Flash Lite" };
const dot = (fill: string) => `data:image/svg+xml,${encodeURIComponent(`<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="640"><rect width="1024" height="640" fill="${fill}"/><circle cx="512" cy="320" r="180" fill="#fff" opacity=".5"/></svg>`)}`;
const menuEntries: MenuEntry[] = [
  { id: "rename", label: "Rename", icon: <Pencil size={16} />, shortcut: "⌘R", run: () => {} },
  { id: "copy", label: "Copy link", icon: <Copy size={16} />, hint: "Anyone with the link can read this chat", run: () => {} },
  { id: "snooze", label: "Snooze", icon: <Bell size={16} />, submenu: [
    { id: "hour", label: "One hour", checked: true, run: () => {} }, { id: "evening", label: "This evening", checked: false, run: () => {} },
    { id: "tomorrow", label: "Tomorrow", checked: false, run: () => {} },
  ] },
  { id: "archive", label: "Archive", icon: <Archive size={16} />, run: () => {} },
  { id: "sep", kind: "separator" },
  { id: "delete", label: "Delete", icon: <Trash2 size={16} />, danger: true, run: () => {} },
];
const tabs = ["About", "Threads", "Memory", "Skills", "Files", "Data", "Voice", "Schedule"].map((label, index) => ({ id: label.toLowerCase(), label, ...(index === 1 ? { count: 3 } : {}) }));

function Section({ title, children }: { title: string; children: ReactNode }) {
  return <section style={{ display: "grid", gap: 12, paddingBlock: 20, borderTop: "1px solid var(--color-line)" }}>
    <h2 style={{ font: "600 12px/16px var(--font-sans)", color: "var(--color-muted)" }}>{title}</h2>
    {children}
  </section>;
}
const row = { display: "flex", flexWrap: "wrap", alignItems: "center", gap: 8 } as const;

function Overlays() {
  const anchorRef = useRef<HTMLButtonElement>(null);
  const [anchor, setAnchor] = useState<Anchor | null>(null);
  const [media, setMedia] = useState(1);
  const [selected, setSelected] = useState("about");
  const toast = useToast();
  useEffect(() => {
    if (anchorRef.current) setAnchor(rectOf(anchorRef.current));
    if (show === "toast") { toast.push("Archived Nova", { undo: () => {} }); toast.push("Copied the link"); }
    // After the menu has placed itself and focused its first row.
    if (show === "submenu") setTimeout(() => {
      const row = document.querySelector<HTMLElement>("[data-id=snooze]");
      row?.focus();
      row?.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }));
    }, 100);
    if (show === "tabs-more") setTimeout(() => document.querySelector<HTMLElement>(".ui-tabs .ui-tab-more:not([tabindex])")?.click(), 100);
    if (show === "select") (document.querySelector(".ui-select") as HTMLElement | null)?.click();
    if (show === "date" || show === "time" || show === "datetime") (document.querySelector(`[data-gallery-open] .ui-datetime`) as HTMLElement | null)?.click();
  }, []);
  return <>
    <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
      <button ref={anchorRef} className="button">Anchor</button>
      {show === "tabs-more" && <div style={{ width: 300 }}><Tabs label="Bot" tabs={tabs} selected={selected} onSelect={setSelected} /></div>}
    </div>
    {anchor && (show === "menu" || show === "submenu") && <Menu label="Thread" anchor={anchor} close={() => {}} entries={menuEntries} />}
    {anchor && show === "popover" && <Popover anchor={anchor} close={() => {}} label="Link" width={300}>
      <strong style={{ fontWeight: 600 }}>github.com/acme/launch</strong><span style={{ color: "var(--color-muted)" }}>Launch plan for the spring release</span>
    </Popover>}
    {show === "dialog" && <Dialog title="New bot" onClose={() => {}} dirty footer={<><Button>Cancel</Button><Button variant="primary">Create bot</Button></>}>
      <div style={{ display: "grid", gap: 16 }}>
        <label style={{ display: "grid", gap: 6, fontWeight: 500 }}>Name<input style={{ height: 32, padding: "0 10px", border: "1px solid var(--color-line-strong)", borderRadius: 6, background: "var(--color-background)" }} defaultValue="Nova" /></label>
        <div style={{ display: "grid", gap: 6, fontWeight: 500 }}>Model<Select label="Model" value="experiential-large" onChange={() => {}} options={[{ value: "experiential-large", label: "GPT Astra" }, { value: "experiential-small", label: "Gemini Flash Lite" }]} /></div>
        {Array.from({ length: 14 }, (_, index) => <Checkbox key={index} label={`Tool ${index + 1}`} description="Reads files in the project folder" defaultChecked={index % 3 === 0} />)}
      </div>
    </Dialog>}
    {show === "confirm" && <ConfirmDialog request={{ title: "Delete Nova?", body: "Her chats and memory are removed from this computer.", action: "Delete", danger: true }} answer={() => {}} />}
    {show === "media" && <MediaViewer filmstrip index={media} onIndex={setMedia} onClose={() => {}} items={[
      { kind: "image", src: dot("#2563c9"), title: "A lighthouse at dusk", meta: "GPT Image 2 · 1024×640" },
      { kind: "image", src: dot("#168a49"), title: "The same lighthouse in spring", meta: "GPT Image 2 · 1024×640" },
      { kind: "image", src: dot("#be3455"), title: "Opened the order page", meta: "Step 3" },
    ]} />}
    {(show === "date" || show === "time" || show === "datetime") && <div data-gallery-open style={{ width: 240 }}><DateTimeField mode={show} label="Due" value={show === "time" ? "09:30" : show === "date" ? "2026-12-19" : "2026-12-19T14:00"} min={show === "datetime" ? "2026-12-10" : undefined} clearable onChange={() => {}} /></div>}
    {show === "select" && <Select label="Turn time" value="5" onChange={() => {}} options={[{ value: "1", label: "1 minute" }, { value: "5", label: "5 minutes" }, { value: "15", label: "15 minutes" }]} />}
  </>;
}

function DateTimes() {
  const [day, setDay] = useState("2026-12-19");
  const [time, setTime] = useState("09:30");
  const [when, setWhen] = useState("");
  return <>
    <DateTimeField mode="date" label="Due" value={day} clearable onChange={setDay} />
    <DateTimeField mode="time" label="Time" value={time} onChange={setTime} />
    <DateTimeField mode="datetime" label="Send at" value={when} clearable onChange={setWhen} />
    <DateTimeField mode="date" label="Disabled" value="2026-12-19" disabled onChange={() => {}} />
  </>;
}

function Gallery() {
  const [tab, setTab] = useState("about");
  const [seg, setSeg] = useState("bot");
  const [radio, setRadio] = useState("ask");
  return <main style={{ padding: "24px 32px 64px", maxWidth: 1040, margin: "0 auto", color: "var(--color-ink)", font: "13px/20px var(--font-sans)" }}>
    <h1 style={{ font: "600 20px/26px var(--font-sans)", letterSpacing: "-.02em" }}>Design system</h1>
    <Overlays />
    <Section title="Buttons">
      <div style={row}><Button variant="primary">Create bot</Button><Button>Cancel</Button><Button variant="ghost">Skip</Button><Button variant="danger">Delete</Button><Button variant="primary" disabled>Save</Button><Button disabled>Export</Button></div>
      <div style={row}><Button size="sm" variant="primary">Allow</Button><Button size="sm">Decline</Button><Button size="sm" variant="ghost" icon={<FileText size={14} />}>Open</Button>
        <IconButton label="Rename" icon={<Pencil size={16} />} /><IconButton label="Delete" tone="danger" icon={<Trash2 size={16} />} /><IconButton label="Image" size={32} icon={<Image size={16} />} /></div>
    </Section>
    <Section title="Controls">
      <div style={row}><Select label="Model" value="experiential-large" onChange={() => {}} options={[{ value: "experiential-large", label: "GPT Astra" }]} />
        <Select variant="chip" label="Responder" value="nova" onChange={() => {}} options={[{ value: "nova", label: "Lead: Nova" }]} />
        <Segmented label="Isolation" value={seg} onChange={setSeg} options={[{ value: "bot", label: "Per bot" }, { value: "shared", label: "Shared" }]} />
        <Switch label="Voice" defaultChecked /><Switch label="Off" /><Switch label="Disabled" disabled /></div>
      <div style={row}><DateTimes /></div>
      <div style={{ ...row, alignItems: "flex-start", gap: 32 }}>
        <div style={{ display: "grid", gap: 4 }}><Checkbox label="Nova" defaultChecked /><Checkbox label="Orin" /><Checkbox label="Everyone" indeterminate /><Checkbox label="Archived" disabled /></div>
        <RadioGroup label="Approvals" value={radio} onChange={setRadio} options={[{ value: "ask", label: "Ask every time", description: "The bot waits for you before it acts" }, { value: "chat", label: "Allow for this chat" }, { value: "full", label: "Full access", disabled: true }]} />
      </div>
    </Section>
    <Section title="Tabs, chips, avatars, status">
      <Tabs label="Bot" tabs={tabs.slice(0, 5)} selected={tab} onSelect={setTab} />
      <div style={row}><Chip>Design</Chip><Chip onClick={() => {}} icon={<FileText size={14} />}>plan.md</Chip><Chip onClick={() => {}} selected>Selected</Chip></div>
      <div style={row}>{([20, 24, 32, 36, 64] as const).map((size, index) => <Avatar key={size} name={["Nova", "Orin", "Wren", "Ada", "Kai"][index]!} size={size} color={(["green", "blue", "violet", "amber", "teal"] as const)[index]} status={index === 2 ? "waiting" : index === 3 ? "working" : undefined} />)}</div>
      <div style={row}><StatusDot status="on">Connected</StatusDot><StatusDot status="working">Working</StatusDot><StatusDot status="waiting">Needs you</StatusDot><StatusDot status="off">Off</StatusDot><StatusDot status="error">Failed</StatusDot>
        <span>Threads <Badge count={3} /></span><span>Inbox <Badge count={12} tone="attention" /></span><span><Kbd>⌘</Kbd><Kbd>⇧</Kbd><Kbd>K</Kbd></span></div>
      <div style={row}><ModelName id="experiential-large" /><ModelName id="experiential-large" showAlias /><Credits credits={2000} /><Credits usd={0.2} /><Credits credits={1.234} /></div>
    </Section>
    <Section title="Approval">
      <ApprovalCard title="Click Send in Mail" summary="Nova wants to click a button in Mail." target="Send button, Mail" position={{ index: 1, count: 2 }} alwaysLabel="Always allow for Nova" details={<pre>{`{"x": 812, "y": 44}`}</pre>} onDecide={() => {}} />
      <ApprovalCard title="Run a command" summary="Orin wants to run a command on this computer." target="npm test -- --watch=false" targetIsCode onDecide={() => {}} />
    </Section>
    <Section title="Empty states">
      <EmptyState action={<Button size="sm">New workflow</Button>}>No workflows yet.</EmptyState>
    </Section>
    <Section title="Settings">
      <SettingsSection title="Voice">
        <SettingsRow title="Read replies aloud" description="Nova speaks each reply when the chat is open." controlId="read"><Switch id="read" defaultChecked /></SettingsRow>
        <SettingsRow title="Voice"><Select label="Voice" value="aura" onChange={() => {}} options={[{ value: "aura", label: "Aura, warm" }]} /></SettingsRow>
        <SettingsRow title="Spending this month"><Credits credits={1234.5} /></SettingsRow>
      </SettingsSection>
    </Section>
  </main>;
}

createRoot(document.getElementById("root")!).render(<ModelNames.Provider value={(id) => names[id] ?? id}><ToastProvider><Gallery /></ToastProvider></ModelNames.Provider>);
