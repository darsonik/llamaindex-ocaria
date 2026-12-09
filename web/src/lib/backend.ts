const DEFAULT_BACKEND_URL = "http://127.0.0.1:8000";

export function getBackendBaseUrl(): string {
  const raw = process.env.BACKEND_API_URL?.trim() || DEFAULT_BACKEND_URL;
  return raw.replace(/\/+$/, "");
}

export function backendHeaders(extra?: HeadersInit): Headers {
  const headers = new Headers(extra);
  const token = process.env.BACKEND_API_TOKEN?.trim();
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  return headers;
}

export async function proxyJson(path: string, init?: RequestInit): Promise<Response> {
  const url = `${getBackendBaseUrl()}${path}`;
  try {
    const upstream = await fetch(url, {
      ...init,
      headers: backendHeaders(init?.headers),
      cache: "no-store",
    });

    const contentType = upstream.headers.get("content-type") || "application/json";
    const body = await upstream.text();
    return new Response(body, {
      status: upstream.status,
      headers: {
        "Content-Type": contentType,
        "Cache-Control": "no-store",
      },
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : "Backend request failed";
    return Response.json(
      { detail: `Unable to reach backend API: ${message}` },
      { status: 502 },
    );
  }
}
