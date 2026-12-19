import { createHash } from "node:crypto";

/** The base every private desktop starts from, pulled by the user's own runtime. */
export const DESKTOP_BASE_IMAGE = "debian:stable-slim";
/** The desktop's screen, in pixels. The computer tools scale pictures of it. */
export const DESKTOP_SCREEN = { width: 1280, height: 800 } as const;
/** The X display and the VNC port, both inside the container only. */
export const DESKTOP_DISPLAY = ":1";
export const DESKTOP_VNC_PORT = 5900;
/** The person-shaped user the desktop runs as; its home is the durable volume (browser sign-ins live there). */
export const DESKTOP_USER = "desk";
export const DESKTOP_HOME = `/home/${DESKTOP_USER}`;

/**
 * Starts the desktop as root, then runs the session as the desktop user: a virtual screen, a small
 * window manager and a VNC server that listens on the container's own loopback only. Nothing is
 * published to the host; the app reaches it through `exec` (see `desktop-host.ts`).
 */
const START = `#!/bin/sh
set -eu
mkdir -p ${DESKTOP_HOME} /run/exp-desktop
chown ${DESKTOP_USER}:${DESKTOP_USER} ${DESKTOP_HOME}
x11vnc -storepasswd "\${EXP_VNC_PASSWORD:?}" /run/exp-desktop/passwd >/dev/null 2>&1
chown ${DESKTOP_USER} /run/exp-desktop/passwd
chmod 600 /run/exp-desktop/passwd
exec runuser -u ${DESKTOP_USER} -- /usr/local/bin/exp-desktop-session
`;
const SESSION = `#!/bin/sh
set -u
export DISPLAY=${DESKTOP_DISPLAY} HOME=${DESKTOP_HOME}
rm -f /tmp/.X1-lock /tmp/.X11-unix/X1
Xvfb ${DESKTOP_DISPLAY} -screen 0 ${DESKTOP_SCREEN.width}x${DESKTOP_SCREEN.height}x24 -nolisten tcp &
for _ in $(seq 1 50); do [ -S /tmp/.X11-unix/X1 ] && break; sleep 0.1; done
openbox &
sleep 0.5
xsetroot -solid '#3d4a44'
x11vnc -display ${DESKTOP_DISPLAY} -localhost -rfbport ${DESKTOP_VNC_PORT} -rfbauth /run/exp-desktop/passwd -forever -shared -noxdamage -quiet &
wait
`;
// A desktop stopped without closing the browser must not greet the next session with "Restore pages?".
const BROWSER = `#!/bin/sh
sed -i 's/"exit_type":"Crashed"/"exit_type":"Normal"/; s/"exited_cleanly":false/"exited_cleanly":true/' "$HOME/.config/chromium/Default/Preferences" 2>/dev/null
exec chromium --no-sandbox --test-type --disable-dev-shm-usage --no-first-run --no-default-browser-check --disable-session-crashed-bubble --hide-crash-restore-bubble --password-store=basic --user-data-dir="$HOME/.config/chromium" "$@"
`;
/** The right-click menu: the two apps the desktop has. */
const MENU = `<?xml version="1.0" encoding="UTF-8"?>
<openbox_menu xmlns="http://openbox.org/3.4/menu">
<menu id="root-menu" label="Desktop">
<item label="Web browser"><action name="Execute"><command>browser</command></action></item>
<item label="Terminal"><action name="Execute"><command>xterm</command></action></item>
</menu>
</openbox_menu>
`;
const encoded = (text: string) => Buffer.from(text).toString("base64");

/**
 * The image's recipe, kept in our code so its hash names the image: a changed recipe is a new tag,
 * and desktops made from an older one report "Out of date image".
 */
export const DESKTOP_DOCKERFILE = [
  `FROM ${DESKTOP_BASE_IMAGE}`,
  "ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8",
  "RUN apt-get update && apt-get install -y --no-install-recommends xvfb x11vnc openbox x11-xserver-utils xdotool imagemagick chromium xterm socat procps fonts-dejavu-core ca-certificates && rm -rf /var/lib/apt/lists/*",
  `RUN useradd --create-home --shell /bin/bash ${DESKTOP_USER} && mkdir -p /work`,
  `RUN printf '%s' '${encoded(START)}' | base64 -d > /usr/local/bin/exp-desktop && printf '%s' '${encoded(SESSION)}' | base64 -d > /usr/local/bin/exp-desktop-session && printf '%s' '${encoded(BROWSER)}' | base64 -d > /usr/local/bin/browser && chmod 755 /usr/local/bin/exp-desktop /usr/local/bin/exp-desktop-session /usr/local/bin/browser && printf '%s' '${encoded(MENU)}' | base64 -d > /etc/xdg/openbox/menu.xml`,
  "LABEL exp-code.crew.image=desktop",
  "WORKDIR /work",
  `CMD ["/usr/local/bin/exp-desktop"]`,
  "",
].join("\n");

/** `exp-crew-desktop:<first 12 hex of the recipe's SHA-256>`. */
export const desktopImageTag = (dockerfile = DESKTOP_DOCKERFILE): string => `exp-crew-desktop:${createHash("sha256").update(dockerfile).digest("hex").slice(0, 12)}`;

/** Shell to check that the screen and the VNC server are up; exit code 0 when they are. */
export const DESKTOP_READY_CHECK = `test -S /tmp/.X11-unix/X1 && pgrep -x x11vnc >/dev/null`;

/** Reads a build's output for progress: Docker's plain `#5 [2/4] RUN ...` and Podman's `STEP 2/4: RUN ...`. */
export function buildStep(line: string): { step: number; of: number; label: string } | null {
  const docker = /^#\d+ \[(?:[^\]\s]+ )?(\d+)\/(\d+)\] (.+)$/.exec(line.trim());
  const podman = /^STEP (\d+)\/(\d+): (.+)$/.exec(line.trim());
  const match = docker ?? podman;
  if (!match) return null;
  const command = match[3]!.replace(/^RUN /, "");
  const label = /^FROM /.test(command) ? "Downloading the base image" : /apt-get install/.test(command) ? "Installing the desktop, browser and terminal"
    : /useradd/.test(command) ? "Adding the desktop user" : /base64 -d/.test(command) ? "Adding the start scripts" : command.split("&&")[0]!.trim().slice(0, 60);
  return { step: Number(match[1]), of: Number(match[2]), label };
}
