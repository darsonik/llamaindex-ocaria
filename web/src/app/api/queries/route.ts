import { proxyJson } from "@/lib/backend";

export async function GET(request: Request): Promise<Response> {
  const { search } = new URL(request.url);
  return proxyJson(`/v1/queries${search}`);
}

export async function DELETE(): Promise<Response> {
  return proxyJson("/v1/queries", { method: "DELETE" });
}
