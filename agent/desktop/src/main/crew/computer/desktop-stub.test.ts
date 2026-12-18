import { createServer } from "node:net";
import { expect, it } from "vitest";
import { StubDesktopHost } from "./desktop-stub.js";

it("simulates a runtime: builds, runs, records input, takes pictures and tunnels to the test's VNC server", async () => {
  const server = createServer((socket) => socket.end("RFB 003.008\n"));
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const port = (server.address() as { port: number }).port;
  const host = new StubDesktopHost(`127.0.0.1:${port}`, 0);
  expect(await host.imageExists("img")).toBe(false);
  const steps: number[] = [];
  await host.buildImage("img", "", (step) => steps.push(step.step));
  expect(steps).toEqual([1, 2, 3, 4]);
  await host.run({ name: "exp-crew-a", image: "img", labels: { "exp-code.crew": "1" }, env: {}, mounts: [{ source: "/tmp", destination: "/work" }], memory: "4g", cpus: "2" });
  expect((await host.inspect("exp-crew-a"))?.running).toBe(true);
  expect((await host.exec("exp-crew-a", ["xdotool", "key", "Return"], { timeoutMs: 1000 })).code).toBe(0);
  expect(host.input).toEqual([["xdotool", "key", "Return"]]);
  const picture = await host.exec("exp-crew-a", ["sh", "-c", "import -window root -resize 160x100! png:- | base64 -w0"], { timeoutMs: 1000 });
  expect(Buffer.from(picture.stdout, "base64").subarray(1, 4).toString()).toBe("PNG");
  const tunnel = await host.tunnel("exp-crew-a");
  expect(String(await new Promise((resolve) => tunnel.once("data", resolve)))).toContain("RFB");
  await host.lifecycle("exp-crew-a", "stop");
  await expect(host.tunnel("exp-crew-a")).rejects.toThrow(/not running/);
  server.close();
});
