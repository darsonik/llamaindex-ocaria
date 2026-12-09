import { proxyJson } from "@/lib/backend";

export async function GET(
  _request: Request,
  context: { params: Promise<{ id: string }> },
): Promise<Response> {
  const { id } = await context.params;
  return proxyJson(`/v1/queries/${encodeURIComponent(id)}`);
}

export async function DELETE(
  _request: Request,
  context: { params: Promise<{ id: string }> },
): Promise<Response> {
  const { id } = await context.params;
  return proxyJson(`/v1/queries/${encodeURIComponent(id)}`, { method: "DELETE" });
}
