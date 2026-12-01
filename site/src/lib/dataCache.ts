/**
 * Shared deduplicated JSON fetch cache.
 * Prevents duplicate network requests (such as packing-tradeoff & known-future
 * both reading e003-heatwave-story-v1.json) and normalizes paths against BASE_URL.
 */

const cache = new Map<string, Promise<unknown>>();

export function dataUrl(relativePath: string): string {
  const clean = relativePath.replace(/^\.?\//, "").replace(/^data\//, "");
  const base =
    typeof import.meta !== "undefined" && import.meta.env && import.meta.env.BASE_URL
      ? import.meta.env.BASE_URL
      : "/";
  const normalizedBase = base.endsWith("/") ? base : `${base}/`;
  return `${normalizedBase}data/${clean}`;
}

export function fetchJson<T = unknown>(pathOrUrl: string): Promise<T> {
  const url =
    /^https?:\/\//.test(pathOrUrl) || pathOrUrl.startsWith("/")
      ? pathOrUrl
      : dataUrl(pathOrUrl);

  const existing = cache.get(url);
  if (existing) return existing as Promise<T>;

  const promise = fetch(url).then((res) => {
    if (!res.ok) {
      cache.delete(url);
      throw new Error(`Failed to fetch ${url} (${res.status})`);
    }
    return res.json() as Promise<T>;
  });

  promise.catch(() => {
    cache.delete(url);
  });

  cache.set(url, promise);
  return promise;
}

export function clearDataCache(): void {
  cache.clear();
}

export function installWindowFetchCache(): void {
  if (typeof window !== "undefined") {
    (window as unknown as Record<string, unknown>).__gpuStackFetchJson = fetchJson;
    (window as unknown as Record<string, unknown>).__gpuStackDataUrl = dataUrl;
  }
}
