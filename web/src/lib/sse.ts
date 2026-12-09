import type {
  AskDonePayload,
  AskRequestBody,
  CalculationResult,
  CitedChunk,
  QueryPlanPayload,
} from "@/lib/types";

export interface StreamAskCallbacks {
  onPlan?: (plan: QueryPlanPayload) => void;
  onCitations?: (payload: { citations: CitedChunk[]; calculations: CalculationResult[] }) => void;
  onToken?: (text: string) => void;
  onDone?: (done: AskDonePayload) => void;
  onError?: (detail: string) => void;
}

function dispatchBlock(block: string, callbacks: StreamAskCallbacks): void {
  const trimmed = block.trim();
  if (!trimmed) return;

  let eventName = "";
  const dataLines: string[] = [];

  for (const line of trimmed.split(/\r?\n/)) {
    if (line.startsWith("event:")) {
      eventName = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      dataLines.push(line.slice(5).trim());
    }
  }

  if (!eventName || dataLines.length === 0) return;
  const parsed = JSON.parse(dataLines.join("\n"));

  switch (eventName) {
    case "plan":
      callbacks.onPlan?.(parsed as QueryPlanPayload);
      break;
    case "citations":
      callbacks.onCitations?.(
        parsed as { citations: CitedChunk[]; calculations: CalculationResult[] },
      );
      break;
    case "token":
      callbacks.onToken?.(String((parsed as { text?: string }).text ?? ""));
      break;
    case "done":
      callbacks.onDone?.(parsed as AskDonePayload);
      break;
    case "error":
      callbacks.onError?.(String((parsed as { detail?: string }).detail ?? "Streaming error"));
      break;
    default:
      break;
  }
}

export async function streamAsk(
  body: AskRequestBody,
  callbacks: StreamAskCallbacks,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch("/api/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });

  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const errJson = (await response.json()) as { detail?: string };
      if (errJson.detail) detail = errJson.detail;
    } catch {
      // Ignore parse errors on non-JSON error payloads.
    }
    throw new Error(detail);
  }

  if (!response.body) {
    throw new Error("Response body was empty.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split(/\r?\n\r?\n/);
    buffer = parts.pop() ?? "";
    for (const part of parts) {
      dispatchBlock(part, callbacks);
    }
  }

  buffer += decoder.decode();
  if (buffer.trim()) {
    dispatchBlock(buffer, callbacks);
  }
}
