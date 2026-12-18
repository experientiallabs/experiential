import { expect, it } from "vitest";
import { appleExecArguments, appleLifecycleArguments, appleRunArguments, parseAppleInspect, parseAppleList } from "./apple-container.js";

it("maps a desktop to Apple's container verbs", () => {
  expect(appleRunArguments({ name: "exp-crew-a", image: "exp-crew-desktop:1", labels: { "exp-code.crew": "1" }, env: { A: "1" }, mounts: [{ source: "/f", destination: "/work" }, { source: "/r", destination: "/r", readOnly: true }], memory: "4g", cpus: "2" }))
    .toEqual(["run", "--detach", "--name", "exp-crew-a", "--memory", "4g", "--cpus", "2", "--label", "exp-code.crew=1", "--env", "A=1", "--volume", "/f:/work", "--volume", "/r:/r:ro", "--workdir", "/work", "exp-crew-desktop:1"]);
  expect(appleLifecycleArguments("n", "rm")).toEqual(["delete", "--force", "n"]);
  expect(appleExecArguments("n", ["xdotool", "click", "1"], { user: "u", env: { DISPLAY: ":1" } })).toEqual(["exec", "--user", "u", "--env", "DISPLAY=:1", "n", "xdotool", "click", "1"]);
  expect(appleExecArguments("n", ["x", "it's"], { detach: true })).toEqual(["exec", "n", "sh", "-c", "'x' 'it'\\''s' > /dev/null 2>&1 &"]);
});

it("reads Apple's inspect and list output", () => {
  const facts = parseAppleInspect(JSON.stringify([{ status: "running", configuration: { id: "exp-crew-a", image: { reference: "exp-crew-desktop:1" }, labels: { "exp-code.crew": "1" },
    mounts: [{ source: "/f", destination: "/work", options: [] }, { source: "home-a", destination: "/home/desk", options: ["ro"] }], resources: { memoryInBytes: 4294967296, cpus: 2 },
    initProcess: { environment: ["VNC_PASSWORD=x"] } } }]));
  expect(facts).toMatchObject({ name: "exp-crew-a", running: true, status: "running", image: "exp-crew-desktop:1", memory: 4294967296, published: [], env: { VNC_PASSWORD: "x" },
    mounts: [{ source: "/f", name: "", destination: "/work", rw: true }, { source: "home-a", name: "home-a", destination: "/home/desk", rw: false }] });
  expect(parseAppleInspect("[]")).toBeNull();
  expect(parseAppleList(JSON.stringify([{ configuration: { id: "exp-crew-a" } }, { configuration: { id: "other" } }]))).toEqual(["exp-crew-a", "other"]);
});
