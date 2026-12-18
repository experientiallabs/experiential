import { expect, it } from "vitest";
import { buildStep, DESKTOP_DOCKERFILE, desktopImageTag } from "./desktop-image.js";

it("names the image by its recipe's hash, so a changed recipe is a new tag", () => {
  expect(desktopImageTag()).toMatch(/^exp-crew-desktop:[a-f0-9]{12}$/);
  expect(desktopImageTag()).toBe(desktopImageTag(DESKTOP_DOCKERFILE));
  expect(desktopImageTag(`${DESKTOP_DOCKERFILE}# changed`)).not.toBe(desktopImageTag());
});

it("installs a screen, a VNC server, xdotool, screenshots, a browser and a terminal on the base image", () => {
  expect(DESKTOP_DOCKERFILE.startsWith("FROM debian:stable-slim\n")).toBe(true);
  for (const name of ["xvfb", "x11vnc", "openbox", "xdotool", "imagemagick", "chromium", "xterm", "socat"]) expect(DESKTOP_DOCKERFILE).toContain(` ${name} `);
  // The start scripts are embedded; the VNC server listens on the container's loopback only, with a password.
  const scripts = [...DESKTOP_DOCKERFILE.matchAll(/'([A-Za-z0-9+/=]{40,})'/g)].map((match) => Buffer.from(match[1]!, "base64").toString());
  expect(scripts.join("\n")).toContain("x11vnc -display :1 -localhost -rfbport 5900 -rfbauth");
});

it("reads build progress from Docker and Podman output", () => {
  expect(buildStep("#6 [2/4] RUN apt-get update && apt-get install -y xvfb")).toEqual({ step: 2, of: 4, label: "Installing the desktop, browser and terminal" });
  expect(buildStep("#5 [internal] load metadata")).toBeNull();
  expect(buildStep("STEP 3/7: RUN useradd desk")).toEqual({ step: 3, of: 7, label: "Adding the desktop user" });
  expect(buildStep("#7 [5/6] WORKDIR /work")?.label).toBe("WORKDIR /work");
  expect(buildStep("random output")).toBeNull();
});
