"use client";

import {
  ArrowUpRight,
  History,
  Loader2,
  RefreshCw,
  Search,
  ShieldAlert,
  ShieldCheck,
  Trash2,
} from "lucide-react";
import Link from "next/link";
import { useCallback, useEffect, useMemo, useState } from "react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import type { QueryHistoryItem } from "@/lib/types";
import { formatLatency, formatTimestamp, formatUsd } from "@/lib/utils";

export function QueryHistoryPage() {
  const [items, setItems] = useState<QueryHistoryItem[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [refreshing, setRefreshing] = useState<boolean>(false);
  const [search, setSearch] = useState<string>("");
  const [error, setError] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [confirmClear, setConfirmClear] = useState<boolean>(false);
  const [clearing, setClearing] = useState<boolean>(false);

  const fetchHistory = useCallback(async () => {
    const res = await fetch("/api/queries?limit=100");
    if (!res.ok) {
      const payload = (await res.json().catch(() => ({}))) as { detail?: string };
      throw new Error(payload.detail ?? `Failed to load history (${res.status})`);
    }
    return (await res.json()) as QueryHistoryItem[];
  }, []);

  useEffect(() => {
    let active = true;
    fetchHistory()
      .then((data) => {
        if (!active) return;
        setItems(data);
        setError(null);
        setLoading(false);
      })
      .catch((err: unknown) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : "Failed to load history");
        setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [fetchHistory]);

  const handleRefresh = async () => {
    setRefreshing(true);
    setError(null);
    try {
      const data = await fetchHistory();
      setItems(data);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to refresh history");
    } finally {
      setRefreshing(false);
    }
  };

  const handleDeleteOne = async (id: string) => {
    setDeletingId(id);
    setError(null);
    try {
      const res = await fetch(`/api/queries/${encodeURIComponent(id)}`, {
        method: "DELETE",
      });
      if (!res.ok) {
        const payload = (await res.json().catch(() => ({}))) as { detail?: string };
        throw new Error(payload.detail ?? "Failed to delete query");
      }
      setItems((prev) => prev.filter((item) => item.id !== id));
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to delete query");
    } finally {
      setDeletingId(null);
    }
  };

  const handleClearAll = async () => {
    setClearing(true);
    setError(null);
    try {
      const res = await fetch("/api/queries", { method: "DELETE" });
      if (!res.ok) {
        const payload = (await res.json().catch(() => ({}))) as { detail?: string };
        throw new Error(payload.detail ?? "Failed to clear history");
      }
      setItems([]);
      setConfirmClear(false);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to clear history");
    } finally {
      setClearing(false);
    }
  };

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return items;
    return items.filter(
      (item) =>
        item.question.toLowerCase().includes(q) ||
        (item.answer ?? "").toLowerCase().includes(q) ||
        item.doc_names.some((docName) => docName.toLowerCase().includes(q)),
    );
  }, [items, search]);

  return (
    <div className="mx-auto max-w-[1440px] space-y-6 px-4 py-6 sm:px-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="flex items-center gap-2 text-xl font-semibold text-slate-900">
            <History className="h-5 w-5 text-slate-700" />
            <span>Query History</span>
          </h1>
          <p className="text-sm text-slate-500">
            Browse persisted Q&amp;A sessions, re-open cited answers with PDF highlights, or clean up
            old queries.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Button
            type="button"
            variant="outline"
            size="sm"
            onClick={() => void handleRefresh()}
            disabled={refreshing}
          >
            {refreshing ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <RefreshCw className="h-3.5 w-3.5" />
            )}
            <span>Refresh</span>
          </Button>

          {items.length > 0 ? (
            confirmClear ? (
              <div className="flex items-center gap-1.5 rounded-md border border-rose-200 bg-rose-50 px-2 py-1">
                <span className="text-xs font-medium text-rose-700">Delete all {items.length}?</span>
                <Button
                  type="button"
                  size="sm"
                  onClick={() => void handleClearAll()}
                  disabled={clearing}
                  className="bg-rose-600 text-white hover:bg-rose-700"
                >
                  {clearing ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : "Confirm"}
                </Button>
                <Button
                  type="button"
                  size="sm"
                  variant="ghost"
                  onClick={() => setConfirmClear(false)}
                  disabled={clearing}
                >
                  Cancel
                </Button>
              </div>
            ) : (
              <Button
                type="button"
                variant="outline"
                size="sm"
                onClick={() => setConfirmClear(true)}
              >
                <Trash2 className="h-3.5 w-3.5 text-rose-600" />
                <span>Clear History</span>
              </Button>
            )
          ) : null}

          <Link
            href="/ask"
            className="inline-flex h-8 items-center gap-1.5 rounded-md bg-slate-900 px-3 text-xs font-medium text-white hover:bg-slate-800"
          >
            <span>New Question</span>
          </Link>
        </div>
      </div>

      {error ? (
        <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">
          {error}
        </div>
      ) : null}

      <Card>
        <CardHeader className="flex-row flex-wrap items-center justify-between gap-3">
          <CardTitle>
            Saved Queries ({filtered.length}
            {search.trim() ? ` of ${items.length}` : ""})
          </CardTitle>
          <div className="relative w-full sm:w-80">
            <Search className="pointer-events-none absolute left-2.5 top-2 h-4 w-4 text-slate-400" />
            <input
              type="search"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search questions, answers, or filings…"
              className="h-8 w-full rounded-md border border-slate-200 bg-white pl-8 pr-3 text-xs text-slate-800 placeholder:text-slate-400 focus:border-slate-400 focus:outline-none"
            />
          </div>
        </CardHeader>

        <CardContent>
          {loading ? (
            <div className="flex items-center gap-2 py-8 text-sm text-slate-500">
              <Loader2 className="h-4 w-4 animate-spin" />
              <span>Loading saved history…</span>
            </div>
          ) : filtered.length === 0 ? (
            <div className="py-10 text-center">
              <p className="text-sm font-medium text-slate-700">
                {items.length === 0
                  ? "No queries have been saved yet."
                  : "No saved queries match your search."}
              </p>
              <p className="mt-1 text-xs text-slate-500">
                {items.length === 0 ? (
                  <>
                    Ask a question in{" "}
                    <Link href="/ask" className="font-medium text-slate-900 underline">
                      Ask Documents
                    </Link>{" "}
                    to record your first Q&amp;A session.
                  </>
                ) : (
                  "Try clearing or broadening your search filter."
                )}
              </p>
            </div>
          ) : (
            <div className="divide-y divide-slate-100">
              {filtered.map((item) => (
                <div
                  key={item.id}
                  className="flex flex-col gap-3 py-4 first:pt-1 last:pb-1 sm:flex-row sm:items-start sm:justify-between"
                >
                  <div className="min-w-0 flex-1 space-y-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <Link
                        href={`/ask?queryId=${encodeURIComponent(item.id)}`}
                        className="text-sm font-semibold text-slate-900 hover:underline"
                      >
                        {item.question}
                      </Link>
                    </div>

                    {item.answer ? (
                      <p className="line-clamp-3 text-xs leading-relaxed text-slate-600">
                        {item.answer}
                      </p>
                    ) : null}

                    <div className="flex flex-wrap items-center gap-1.5 text-xs">
                      <Badge variant="neutral">{formatTimestamp(item.created_at)}</Badge>
                      <Badge variant="info">{item.citation_count} citations</Badge>
                      {item.grounding ? (
                        item.grounding.valid && !item.insufficient_evidence ? (
                          <Badge variant="success">
                            <ShieldCheck className="h-3 w-3" />
                            <span>
                              {item.grounding.grounded}/{item.grounding.numbers} numbers grounded
                            </span>
                          </Badge>
                        ) : (
                          <Badge variant="warning">
                            <ShieldAlert className="h-3 w-3" />
                            <span>
                              {item.insufficient_evidence ? "Insufficient evidence" : "Unverified"}
                            </span>
                          </Badge>
                        )
                      ) : null}
                      {item.latency_ms !== null ? (
                        <Badge variant="neutral">{formatLatency(item.latency_ms)}</Badge>
                      ) : null}
                      {item.cost_usd !== null ? (
                        <Badge variant="neutral">{formatUsd(item.cost_usd)}</Badge>
                      ) : null}
                      {item.doc_names.map((docName) => (
                        <Badge key={docName} variant="neutral" className="font-mono text-[11px]">
                          {docName}
                        </Badge>
                      ))}
                    </div>
                  </div>

                  <div className="flex shrink-0 items-center gap-2">
                    <Link
                      href={`/ask?queryId=${encodeURIComponent(item.id)}`}
                      className="inline-flex h-8 items-center gap-1 rounded-md border border-slate-200 bg-white px-2.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                    >
                      <span>Open</span>
                      <ArrowUpRight className="h-3.5 w-3.5" />
                    </Link>
                    <Button
                      type="button"
                      size="sm"
                      variant="ghost"
                      onClick={() => void handleDeleteOne(item.id)}
                      disabled={deletingId === item.id}
                      aria-label={`Delete query ${item.question}`}
                    >
                      {deletingId === item.id ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin text-rose-600" />
                      ) : (
                        <Trash2 className="h-3.5 w-3.5 text-rose-600" />
                      )}
                    </Button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
