import { NextRequest } from "next/server";

import { proxyJson } from "@/lib/backend";

export async function GET(request: NextRequest): Promise<Response> {
  const qs = request.nextUrl.searchParams.toString();
  const suffix = qs ? `?${qs}` : "";
  return proxyJson(`/v1/eval/runs${suffix}`);
}
