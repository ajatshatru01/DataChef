import { afterEach, expect, it, vi } from "vitest";

afterEach(() => {
  window.dispatchEvent(new Event("pagehide"));
  vi.unstubAllGlobals();
  sessionStorage.clear();
  localStorage.clear();
});

it("resumes an available tab ID on reload and replaces a copied ID already in use", async () => {
  const saved = crypto.randomUUID();
  sessionStorage.setItem("datachef.tab", saved);
  const held = new Set<string>();
  vi.stubGlobal("navigator", {
    locks: {
      async request(name: string, options: LockOptions, callback: (lock: object | null) => Promise<void> | void) {
        if (options.ifAvailable && held.has(name)) return callback(null);
        held.add(name);
        await callback({});
        held.delete(name);
      },
    },
  });
  const requests: Headers[] = [];
  vi.stubGlobal("fetch", async (_url: string, init: RequestInit) => {
    requests.push(new Headers(init.headers));
    return new Response(null, { status: 404 });
  });

  // First document resumes a saved session. The second inherits its storage
  // while the first is still open, as happens when duplicating a tab.
  await (await import("../lib/api")).fetchProfile();
  vi.resetModules();
  await (await import("../lib/api")).fetchProfile();
  expect(requests[0].get("X-DataChef-Tab")).toBe(saved);
  expect(requests[1].get("X-DataChef-Tab")).not.toBe(saved);
  expect(requests[1].get("X-DataChef-Tab")).toBe(sessionStorage.getItem("datachef.tab"));
  expect(requests[0].get("X-DataChef-Browser")).toBe(requests[1].get("X-DataChef-Browser"));
});
