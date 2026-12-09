import { backendHeaders, getBackendBaseUrl } from "@/lib/backend";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function POST(request: Request): Promise<Response> {
  let formData: FormData;
  try {
    formData = await request.formData();
  } catch {
    return Response.json({ detail: "Invalid multipart form data." }, { status: 400 });
  }

  try {
    const upstream = await fetch(`${getBackendBaseUrl()}/v1/documents/upload`, {
      method: "POST",
      headers: backendHeaders(),
      body: formData,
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
    const message = error instanceof Error ? error.message : "Upload failed";
    return Response.json(
      { detail: `Unable to reach backend /v1/documents/upload: ${message}` },
      { status: 502 },
    );
  }
}
