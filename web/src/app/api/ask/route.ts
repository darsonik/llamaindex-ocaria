import { backendHeaders, getBackendBaseUrl } from "@/lib/backend";
import { checkRateLimit, getClientIp } from "@/lib/rate-limit";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function POST(request: Request): Promise<Response> {
  const ip = getClientIp(request);
  const limit = checkRateLimit(`ask:${ip}`);
  if (!limit.allowed) {
    return Response.json(
      { detail: "Rate limit exceeded. Please wait before sending another query." },
      {
        status: 429,
        headers: { "Retry-After": String(limit.retryAfterSeconds) },
      },
    );
  }

  let bodyText = "";
  try {
    bodyText = await request.text();
  } catch {
    return Response.json({ detail: "Invalid request payload." }, { status: 400 });
  }

  try {
    const upstream = await fetch(`${getBackendBaseUrl()}/v1/ask`, {
      method: "POST",
      headers: backendHeaders({ "Content-Type": "application/json" }),
      body: bodyText,
      cache: "no-store",
    });

    if (!upstream.ok || !upstream.body) {
      const errorText = await upstream.text();
      return new Response(errorText || JSON.stringify({ detail: "Upstream error" }), {
        status: upstream.status || 502,
        headers: {
          "Content-Type": upstream.headers.get("content-type") || "application/json",
        },
      });
    }

    return new Response(upstream.body, {
      status: upstream.status,
      headers: {
        "Content-Type": "text/event-stream; charset=utf-8",
        "Cache-Control": "no-cache, no-transform",
        Connection: "keep-alive",
      },
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : "Backend stream failed";
    return Response.json(
      { detail: `Unable to reach backend /v1/ask: ${message}` },
      { status: 502 },
    );
  }
}
