import { describe, expect, it } from "vitest";
import { checkPublicServerUrl, isPrivateAddress } from "./public-address.js";

const at = (address: string) => async () => [{ address, family: address.includes(":") ? 6 : 4 }];

describe("public addresses for servers a bot adds", () => {
  it("tells private, loopback, link-local and reserved addresses from public ones", () => {
    for (const address of ["127.0.0.1", "10.0.0.5", "172.16.3.4", "172.31.255.1", "192.168.1.10", "169.254.169.254", "100.64.0.1", "0.0.0.0", "224.0.0.1", "::1", "::", "fd00::1", "fe80::1", "::ffff:192.168.1.1"])
      expect(isPrivateAddress(address), address).toBe(true);
    for (const address of ["93.184.216.34", "8.8.8.8", "172.32.0.1", "2606:4700::1111", "::ffff:8.8.8.8"]) expect(isPrivateAddress(address), address).toBe(false);
  });
  it("refuses http, local names and names that resolve to a private network; accepts a public https host", async () => {
    await expect(checkPublicServerUrl(new URL("http://mcp.example.com/mcp"), at("93.184.216.34"))).rejects.toThrow("https");
    await expect(checkPublicServerUrl(new URL("https://localhost:8443/mcp"), at("93.184.216.34"))).rejects.toThrow("private network");
    await expect(checkPublicServerUrl(new URL("https://printer.local/mcp"), at("93.184.216.34"))).rejects.toThrow("private network");
    await expect(checkPublicServerUrl(new URL("https://[::1]/mcp"), at("93.184.216.34"))).rejects.toThrow("private network");
    await expect(checkPublicServerUrl(new URL("https://10.0.0.5/mcp"), at("93.184.216.34"))).rejects.toThrow("private network");
    // A public-looking name that resolves inside the network (DNS rebinding's first step) is refused.
    await expect(checkPublicServerUrl(new URL("https://mcp.example.com/mcp"), at("192.168.0.7"))).rejects.toThrow("private network");
    await expect(checkPublicServerUrl(new URL("https://mcp.example.com/mcp"), async () => { throw new Error("ENOTFOUND"); })).rejects.toThrow("could not be found");
    await expect(checkPublicServerUrl(new URL("https://mcp.example.com/mcp"), at("93.184.216.34"))).resolves.toBeUndefined();
  });
});
