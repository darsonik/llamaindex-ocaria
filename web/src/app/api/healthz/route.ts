import { proxyJson } from "@/lib/backend";

export async function GET(): Promise<Response> {
  return proxyJson("/healthz");
}
