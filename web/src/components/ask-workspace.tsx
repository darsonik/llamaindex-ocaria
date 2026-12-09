"use client";

import {
  Calculator,
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  FileSearch,
  Filter,
  History,
  Loader2,
  Plus,
  Search,
  Send,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Trash2,
  UploadCloud,
} from "lucide-react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from "react";

import { PdfViewer } from "@/components/pdf-viewer";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { UploadDocumentPanel } from "@/components/upload-document-panel";
import { streamAsk } from "@/lib/sse";
import type {
  AskFilters,
  CalculationResult,
  CitedChunk,
  DocumentItem,
  GroundingPayload,
  QueryHistoryItem,
  QueryPlanPayload,
  QueryResponse,
} from "@/lib/types";
import { cn, formatLatency, formatPeriod, formatTimestamp, formatUsd } from "@/lib/utils";

function buildDynamicPrompts(
  documents: DocumentItem[],
  selectedDoc: DocumentItem | null,
  companyFilter: string,
): string[] {
  const focusDoc =
    selectedDoc ??
    (companyFilter ? documents.find((d) => d.company_slug === companyFilter) : null) ??
    documents.find((d) => d.source === "upload") ??
    documents[0];

  if (!focusDoc) return [];

  const period = formatPeriod(focusDoc.fiscal_year, focusDoc.fiscal_quarter);
  const periodLabel = period !== "—" ? `${period} ` : "";
  const docLabel = `${focusDoc.company_name}'s ${periodLabel}${focusDoc.doc_type} (${focusDoc.doc_name})`;

  return [
    `Summarize the key financial highlights and headline metrics in ${docLabel}.`,
    `What revenue, operating income, or cash flow figures are reported in ${docLabel}?`,
    `What major cost drivers, operational changes, or risks are discussed in ${docLabel}?`,
  ];
}

function renderAnswerWithCitations(
  text: string,
  citationsById: Map<string, CitedChunk>,
  selectedCitationId: string | null,
  onSelect: (cit: CitedChunk) => void,
) {
  const parts = text.split(/(\[c\d+\])/gi);
  return parts.map((part, idx) => {
    const match = part.match(/^\[(c\d+)\]$/i);
    if (!match) {
      return <Fragment key={idx}>{part}</Fragment>;
    }
    const cid = match[1].toLowerCase();
    const cited = citationsById.get(cid);
    if (!cited) {
      return (
        <span key={idx} className="font-mono text-xs text-slate-500">
          {part}
        </span>
      );
    }
    const active = selectedCitationId === cid;
    return (
      <button
        key={idx}
        type="button"
        onClick={() => onSelect(cited)}
        title={`${cited.doc_name} (p.${cited.page_number})`}
        className={cn(
          "mx-0.5 inline-flex items-center rounded px-1.5 py-0.5 font-mono text-xs font-semibold transition-colors cursor-pointer",
          active
            ? "bg-amber-500 text-white shadow-2xs"
            : "bg-amber-100 text-amber-900 hover:bg-amber-200",
        )}
      >
        [{cid}]
      </button>
    );
  });
}

export function AskWorkspace() {
  const searchParams = useSearchParams();
  const initialQueryId = searchParams.get("queryId");
  const initialDocId = searchParams.get("doc");

  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [docsLoaded, setDocsLoaded] = useState<boolean>(false);
  const [showUpload, setShowUpload] = useState<boolean>(false);
  const [question, setQuestion] = useState<string>("");
  const [companyFilter, setCompanyFilter] = useState<string>("");
  const [docTypeFilter, setDocTypeFilter] = useState<string>("");
  const [docIdFilter, setDocIdFilter] = useState<string>(initialDocId ?? "");

  const [isStreaming, setIsStreaming] = useState<boolean>(false);
  const [statusLabel, setStatusLabel] = useState<string>("");
  const [error, setError] = useState<string | null>(null);

  const [plan, setPlan] = useState<QueryPlanPayload | null>(null);
  const [showPlan, setShowPlan] = useState<boolean>(false);
  const [answer, setAnswer] = useState<string>("");
  const [citations, setCitations] = useState<CitedChunk[]>([]);
  const [calculations, setCalculations] = useState<CalculationResult[]>([]);
  const [grounding, setGrounding] = useState<GroundingPayload | null>(null);
  const [insufficientEvidence, setInsufficientEvidence] = useState<boolean>(false);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);
  const [costUsd, setCostUsd] = useState<number | null>(null);
  const [savedQueryId, setSavedQueryId] = useState<string | null>(null);
  const [copiedShare, setCopiedShare] = useState<boolean>(false);

  const [selectedCitation, setSelectedCitation] = useState<CitedChunk | null>(null);
  const [historyItems, setHistoryItems] = useState<QueryHistoryItem[]>([]);
  const [historyLoaded, setHistoryLoaded] = useState<boolean>(false);
  const [showHistory, setShowHistory] = useState<boolean>(true);
  const [historySearch, setHistorySearch] = useState<string>("");
  const [deletingHistoryId, setDeletingHistoryId] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const loadDocuments = useCallback(() => {
    fetch("/api/documents")
      .then(async (res) => {
        if (!res.ok) return [];
        return (await res.json()) as DocumentItem[];
      })
      .then((docs) => {
        setDocuments(docs);
        setDocsLoaded(true);
      })
      .catch(() => {
        setDocsLoaded(true);
      });
  }, []);

  const loadHistory = useCallback(() => {
    fetch("/api/queries?limit=20")
      .then(async (res) => {
        if (!res.ok) return [];
        return (await res.json()) as QueryHistoryItem[];
      })
      .then((items) => {
        setHistoryItems(items);
        setHistoryLoaded(true);
      })
      .catch(() => {
        setHistoryLoaded(true);
      });
  }, []);

  const applySavedQuery = useCallback((saved: QueryResponse, updateUrl = false) => {
    setQuestion(saved.question);
    setPlan(saved.plan);
    setAnswer(saved.answer ?? "");
    setCitations(saved.citations ?? []);
    setCalculations(saved.calculations ?? []);
    setGrounding(saved.grounding);
    setInsufficientEvidence(Boolean(saved.insufficient_evidence));
    setLatencyMs(saved.latency_ms);
    setCostUsd(saved.cost_usd);
    setSavedQueryId(saved.id);
    setSelectedCitation(saved.citations?.[0] ?? null);
    setError(null);
    if (updateUrl && typeof window !== "undefined") {
      window.history.replaceState(null, "", `/ask?queryId=${encodeURIComponent(saved.id)}`);
    }
  }, []);

  const loadSavedQuery = useCallback(
    async (queryId: string, updateUrl = false) => {
      try {
        const res = await fetch(`/api/queries/${encodeURIComponent(queryId)}`);
        if (!res.ok) throw new Error("Saved query not found");
        const saved = (await res.json()) as QueryResponse;
        applySavedQuery(saved, updateUrl);
      } catch (err: unknown) {
        setError(err instanceof Error ? err.message : "Failed to load saved query");
      }
    },
    [applySavedQuery],
  );

  const handleNewQuestion = useCallback(() => {
    setQuestion("");
    setError(null);
    setPlan(null);
    setAnswer("");
    setCitations([]);
    setCalculations([]);
    setGrounding(null);
    setInsufficientEvidence(false);
    setLatencyMs(null);
    setCostUsd(null);
    setSavedQueryId(null);
    setSelectedCitation(null);
    if (typeof window !== "undefined") {
      window.history.replaceState(null, "", "/ask");
    }
  }, []);

  const handleDeleteHistoryItem = useCallback(
    async (id: string) => {
      setDeletingHistoryId(id);
      try {
        const res = await fetch(`/api/queries/${encodeURIComponent(id)}`, {
          method: "DELETE",
        });
        if (!res.ok) throw new Error("Failed to delete history entry");
        setHistoryItems((prev) => prev.filter((item) => item.id !== id));
        if (savedQueryId === id) {
          setSavedQueryId(null);
          if (typeof window !== "undefined") {
            window.history.replaceState(null, "", "/ask");
          }
        }
      } catch (err: unknown) {
        setError(err instanceof Error ? err.message : "Failed to delete history entry");
      } finally {
        setDeletingHistoryId(null);
      }
    },
    [savedQueryId],
  );

  useEffect(() => {
    loadDocuments();
    loadHistory();
    window.addEventListener("documents-changed", loadDocuments);
    return () => {
      window.removeEventListener("documents-changed", loadDocuments);
    };
  }, [loadDocuments, loadHistory]);

  useEffect(() => {
    if (!initialQueryId) return;
    let active = true;
    fetch(`/api/queries/${encodeURIComponent(initialQueryId)}`)
      .then(async (res) => {
        if (!res.ok) throw new Error("Saved query not found");
        return (await res.json()) as QueryResponse;
      })
      .then((saved) => {
        if (!active) return;
        applySavedQuery(saved, false);
      })
      .catch((err: unknown) => {
        if (active) {
          setError(err instanceof Error ? err.message : "Failed to load saved query");
        }
      });
    return () => {
      active = false;
    };
  }, [applySavedQuery, initialQueryId]);

  const companies = useMemo(() => {
    const map = new Map<string, string>();
    for (const doc of documents) {
      map.set(doc.company_slug, doc.company_name);
    }
    return Array.from(map.entries()).sort((a, b) => a[1].localeCompare(b[1]));
  }, [documents]);

  const docTypes = useMemo(() => {
    return Array.from(new Set(documents.map((d) => d.doc_type))).sort();
  }, [documents]);

  const citationsById = useMemo(() => {
    const map = new Map<string, CitedChunk>();
    for (const c of citations) {
      map.set(c.id.toLowerCase(), c);
    }
    return map;
  }, [citations]);

  const submitQuestion = useCallback(
    async (promptText: string) => {
      const trimmed = promptText.trim();
      if (trimmed.length < 3 || isStreaming) return;

      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;

      setIsStreaming(true);
      setStatusLabel("Planning query & resolving filings…");
      setError(null);
      setPlan(null);
      setAnswer("");
      setCitations([]);
      setCalculations([]);
      setGrounding(null);
      setInsufficientEvidence(false);
      setLatencyMs(null);
      setCostUsd(null);
      setSavedQueryId(null);
      setSelectedCitation(null);

      const filters: AskFilters = {};
      if (companyFilter) filters.company_slug = companyFilter;
      if (docTypeFilter) filters.doc_type = docTypeFilter;
      if (docIdFilter) filters.document_ids = [docIdFilter];

      const hasFilters = Object.keys(filters).length > 0;

      try {
        await streamAsk(
          {
            question: trimmed,
            filters: hasFilters ? filters : undefined,
          },
          {
            onPlan: (p) => {
              setPlan(p);
              setStatusLabel("Retrieving passages & generating cited answer…");
            },
            onCitations: (payload) => {
              setCitations(payload.citations);
              setCalculations(payload.calculations);
              if (payload.citations.length > 0) {
                setSelectedCitation(payload.citations[0]);
              }
              setStatusLabel("Streaming validated answer…");
            },
            onToken: (chunk) => {
              setAnswer((prev) => prev + chunk);
            },
            onDone: (done) => {
              setAnswer(done.answer);
              setCitations(done.citations);
              setCalculations(done.calculations);
              setGrounding(done.grounding);
              setInsufficientEvidence(done.insufficient_evidence);
              setLatencyMs(done.latency_ms);
              setCostUsd(done.cost_usd);
              setSavedQueryId(done.query_id || null);
              if (done.citations.length > 0) {
                setSelectedCitation((prev) => prev ?? done.citations[0]);
              }
              if (done.query_id) {
                if (typeof window !== "undefined") {
                  window.history.replaceState(
                    null,
                    "",
                    `/ask?queryId=${encodeURIComponent(done.query_id)}`,
                  );
                }
                loadHistory();
              }
              setStatusLabel("");
            },
            onError: (detail) => {
              setError(detail);
              setStatusLabel("");
            },
          },
          controller.signal,
        );
      } catch (err) {
        if (!(err instanceof DOMException && err.name === "AbortError")) {
          setError(err instanceof Error ? err.message : "Query failed");
        }
      } finally {
        setIsStreaming(false);
        setStatusLabel("");
      }
    },
    [companyFilter, docIdFilter, docTypeFilter, isStreaming, loadHistory],
  );

  const handleCopyShare = async () => {
    if (!savedQueryId) return;
    const shareUrl = `${window.location.origin}/ask?queryId=${savedQueryId}`;
    await navigator.clipboard.writeText(shareUrl);
    setCopiedShare(true);
    setTimeout(() => setCopiedShare(false), 2000);
  };

  const selectedDocFallback = useMemo(() => {
    if (!docIdFilter) return null;
    return documents.find((d) => d.id === docIdFilter) ?? null;
  }, [docIdFilter, documents]);

  const dynamicPrompts = useMemo(
    () => buildDynamicPrompts(documents, selectedDocFallback, companyFilter),
    [companyFilter, documents, selectedDocFallback],
  );

  const filteredHistory = useMemo(() => {
    const q = historySearch.trim().toLowerCase();
    if (!q) return historyItems;
    return historyItems.filter(
      (item) =>
        item.question.toLowerCase().includes(q) ||
        (item.answer ?? "").toLowerCase().includes(q) ||
        item.doc_names.some((name) => name.toLowerCase().includes(q)),
    );
  }, [historyItems, historySearch]);

  const hasResultState = Boolean(answer || plan || savedQueryId || insufficientEvidence);
  const uploadOpen = showUpload || (docsLoaded && documents.length === 0);

  return (
    <div className="mx-auto max-w-[1440px] px-4 py-6 sm:px-6">
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left column: Query input, filters, streamed answer, calculations */}
        <div className="flex flex-col gap-4 lg:col-span-6">
          <Card>
            <CardHeader className="pb-2">
              <div className="flex items-center justify-between gap-2">
                <CardTitle className="flex items-center gap-2">
                  <Sparkles className="h-4 w-4 text-amber-600" />
                  <span>Ask Your Documents</span>
                </CardTitle>
                <div className="flex items-center gap-2">
                  <span className="hidden text-xs text-slate-500 sm:inline">
                    Hybrid BM25 + pgvector · Rerank
                  </span>
                  {hasResultState && !isStreaming ? (
                    <Button
                      type="button"
                      size="sm"
                      variant="ghost"
                      onClick={handleNewQuestion}
                    >
                      <Plus className="h-3.5 w-3.5" />
                      <span>New Question</span>
                    </Button>
                  ) : null}
                  <Button
                    type="button"
                    size="sm"
                    variant={showHistory ? "secondary" : "outline"}
                    onClick={() => setShowHistory((prev) => !prev)}
                  >
                    <History className="h-3.5 w-3.5" />
                    <span>History ({historyItems.length})</span>
                  </Button>
                  <Button
                    type="button"
                    size="sm"
                    variant={uploadOpen ? "secondary" : "outline"}
                    onClick={() => setShowUpload((prev) => !prev)}
                  >
                    <UploadCloud className="h-3.5 w-3.5" />
                    <span>{uploadOpen ? "Hide Upload" : "Upload PDF"}</span>
                  </Button>
                </div>
              </div>
            </CardHeader>
            <CardContent className="space-y-3">
              {uploadOpen ? (
                <UploadDocumentPanel
                  compact
                  onUploaded={(uploadedDoc) => {
                    loadDocuments();
                    setDocIdFilter(uploadedDoc.id);
                    setCompanyFilter("");
                    setDocTypeFilter("");
                    setShowUpload(false);
                  }}
                  onCancel={documents.length > 0 ? () => setShowUpload(false) : undefined}
                />
              ) : null}

              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  void submitQuestion(question);
                }}
                className="space-y-3"
              >
                <textarea
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && !e.shiftKey) {
                      e.preventDefault();
                      void submitQuestion(question);
                    }
                  }}
                  placeholder="Ask a question about your uploaded PDF documents..."
                  rows={3}
                  className="w-full resize-none rounded-md border border-slate-200 bg-white px-3 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-slate-400 focus:outline-none"
                />

                <div className="flex flex-wrap items-center gap-2">
                  <div className="flex items-center gap-1 text-xs text-slate-500">
                    <Filter className="h-3.5 w-3.5" />
                    <span>Scope:</span>
                  </div>
                  <select
                    value={companyFilter}
                    onChange={(e) => setCompanyFilter(e.target.value)}
                    aria-label="Filter by company"
                    className="h-8 rounded-md border border-slate-200 bg-white px-2 text-xs text-slate-700"
                  >
                    <option value="">All entities</option>
                    {companies.map(([slug, name]) => (
                      <option key={slug} value={slug}>
                        {name}
                      </option>
                    ))}
                  </select>

                  <select
                    value={docTypeFilter}
                    onChange={(e) => setDocTypeFilter(e.target.value)}
                    aria-label="Filter by document type"
                    className="h-8 rounded-md border border-slate-200 bg-white px-2 text-xs text-slate-700"
                  >
                    <option value="">All types</option>
                    {docTypes.map((dt) => (
                      <option key={dt} value={dt}>
                        {dt}
                      </option>
                    ))}
                  </select>

                  <select
                    value={docIdFilter}
                    onChange={(e) => setDocIdFilter(e.target.value)}
                    aria-label="Filter by specific document"
                    className="h-8 max-w-[220px] rounded-md border border-slate-200 bg-white px-2 text-xs text-slate-700"
                  >
                    <option value="">Auto-resolve document</option>
                    {documents.map((d) => (
                      <option key={d.id} value={d.id}>
                        {d.doc_name} ({formatPeriod(d.fiscal_year, d.fiscal_quarter)})
                        {d.source === "upload" ? " ★" : ""}
                      </option>
                    ))}
                  </select>

                  <div className="ml-auto flex items-center gap-2">
                    <Button
                      type="submit"
                      disabled={isStreaming || question.trim().length < 3 || documents.length === 0}
                    >
                      {isStreaming ? (
                        <>
                          <Loader2 className="h-4 w-4 animate-spin" />
                          <span>Running…</span>
                        </>
                      ) : (
                        <>
                          <Send className="h-4 w-4" />
                          <span>Ask</span>
                        </>
                      )}
                    </Button>
                  </div>
                </div>
              </form>

              {dynamicPrompts.length > 0 ? (
                <div className="border-t border-slate-100 pt-2.5">
                  <p className="mb-1.5 text-[11px] font-medium uppercase tracking-wide text-slate-400">
                    Suggested Questions for Indexed Documents
                  </p>
                  <div className="flex flex-wrap gap-1.5">
                    {dynamicPrompts.map((sample, idx) => (
                      <button
                        key={idx}
                        type="button"
                        disabled={isStreaming}
                        onClick={() => {
                          setQuestion(sample);
                          void submitQuestion(sample);
                        }}
                        className="max-w-full truncate rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-left text-xs text-slate-700 hover:bg-slate-100 disabled:opacity-50 cursor-pointer"
                      >
                        {sample.length > 74 ? `${sample.slice(0, 74)}…` : sample}
                      </button>
                    ))}
                  </div>
                </div>
              ) : docsLoaded ? (
                <div className="border-t border-slate-100 pt-2.5 text-xs text-slate-500">
                  No documents are indexed yet. Upload a PDF above to start asking questions.
                </div>
              ) : null}
            </CardContent>
          </Card>

          {statusLabel ? (
            <div className="flex items-center gap-2 rounded-lg border border-sky-200 bg-sky-50 px-3.5 py-2 text-xs font-medium text-sky-800">
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
              <span>{statusLabel}</span>
            </div>
          ) : null}

          {error ? (
            <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">
              {error}
            </div>
          ) : null}

          {plan ? (
            <Card>
              <button
                type="button"
                onClick={() => setShowPlan((prev) => !prev)}
                className="flex w-full items-center justify-between px-4 py-2.5 text-left text-xs font-medium text-slate-700 hover:bg-slate-50 cursor-pointer"
              >
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-semibold text-slate-900">Query Plan</span>
                  <Badge variant={plan.used_fallback ? "warning" : "info"}>
                    {plan.resolution_stage}
                  </Badge>
                  <span className="text-slate-500">
                    {plan.candidate_doc_names.length} candidate filing(s)
                  </span>
                </div>
                {showPlan ? (
                  <ChevronUp className="h-4 w-4 text-slate-400" />
                ) : (
                  <ChevronDown className="h-4 w-4 text-slate-400" />
                )}
              </button>
              {showPlan ? (
                <CardContent className="space-y-2 border-t border-slate-100 pt-3 text-xs text-slate-600">
                  <div>
                    <span className="font-semibold text-slate-800">Candidate filings: </span>
                    <span>{plan.candidate_doc_names.join(", ") || "All filings"}</span>
                  </div>
                  <div>
                    <span className="font-semibold text-slate-800">Sub-queries:</span>
                    <ul className="mt-1 list-disc space-y-0.5 pl-4">
                      {plan.plan.sub_queries.map((sq, idx) => (
                        <li key={idx}>{sq}</li>
                      ))}
                    </ul>
                  </div>
                </CardContent>
              ) : null}
            </Card>
          ) : null}

          {answer || insufficientEvidence ? (
            <Card>
              <CardHeader className="flex-row items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <CardTitle>Answer</CardTitle>
                  {grounding ? (
                    grounding.valid && !insufficientEvidence ? (
                      <Badge variant="success">
                        <ShieldCheck className="h-3.5 w-3.5" />
                        <span>
                          {grounding.grounded}/{grounding.numbers} numbers grounded
                        </span>
                      </Badge>
                    ) : (
                      <Badge variant="warning">
                        <ShieldAlert className="h-3.5 w-3.5" />
                        <span>
                          {insufficientEvidence ? "Insufficient evidence" : "Unverified"}
                        </span>
                      </Badge>
                    )
                  ) : null}
                </div>

                <div className="flex items-center gap-2">
                  {latencyMs !== null ? (
                    <Badge variant="neutral">{formatLatency(latencyMs)}</Badge>
                  ) : null}
                  {costUsd !== null ? <Badge variant="neutral">{formatUsd(costUsd)}</Badge> : null}
                  {savedQueryId ? (
                    <Button variant="outline" size="sm" onClick={() => void handleCopyShare()}>
                      {copiedShare ? (
                        <>
                          <Check className="h-3.5 w-3.5 text-emerald-600" />
                          <span>Copied</span>
                        </>
                      ) : (
                        <>
                          <Copy className="h-3.5 w-3.5" />
                          <span>Share</span>
                        </>
                      )}
                    </Button>
                  ) : null}
                </div>
              </CardHeader>

              <CardContent className="space-y-4">
                <div className="whitespace-pre-wrap text-sm leading-relaxed text-slate-800">
                  {renderAnswerWithCitations(
                    answer,
                    citationsById,
                    selectedCitation?.id ?? null,
                    setSelectedCitation,
                  )}
                </div>

                {citations.length > 0 ? (
                  <div className="border-t border-slate-100 pt-3">
                    <p className="mb-2 text-xs font-semibold text-slate-700">
                      Citations (click to inspect page &amp; bounding-box highlight)
                    </p>
                    <div className="flex flex-wrap gap-1.5">
                      {citations.map((cit) => {
                        const active = selectedCitation?.id === cit.id;
                        return (
                          <button
                            key={cit.id}
                            type="button"
                            onClick={() => setSelectedCitation(cit)}
                            className={cn(
                              "inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs transition-colors cursor-pointer",
                              active
                                ? "border-amber-500 bg-amber-50 text-amber-950 font-semibold"
                                : "border-slate-200 bg-white text-slate-700 hover:bg-slate-50",
                            )}
                          >
                            <span className="font-mono font-semibold text-amber-800">
                              [{cit.id}]
                            </span>
                            <span>{cit.doc_name}</span>
                            <span className="text-slate-400">p.{cit.page_number}</span>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                ) : null}

                {calculations.length > 0 ? (
                  <div className="border-t border-slate-100 pt-3">
                    <div className="mb-2 flex items-center gap-1.5 text-xs font-semibold text-slate-700">
                      <Calculator className="h-3.5 w-3.5 text-slate-500" />
                      <span>Python Calculator Steps</span>
                    </div>
                    <div className="overflow-x-auto rounded-md border border-slate-200">
                      <table className="w-full text-left text-xs">
                        <thead className="bg-slate-50 text-slate-500">
                          <tr>
                            <th className="px-2.5 py-1.5 font-medium">Step</th>
                            <th className="px-2.5 py-1.5 font-medium">Expression</th>
                            <th className="px-2.5 py-1.5 text-right font-medium">Result</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100">
                          {calculations.map((calc, idx) => (
                            <tr key={`${calc.label}-${idx}`}>
                              <td className="px-2.5 py-1.5 font-mono font-medium text-slate-800">
                                {calc.label}
                              </td>
                              <td className="px-2.5 py-1.5 font-mono text-slate-600">{calc.expr}</td>
                              <td className="px-2.5 py-1.5 text-right font-mono font-semibold tabular-nums text-slate-900">
                                {calc.result !== null
                                  ? calc.result.toLocaleString(undefined, {
                                      maximumFractionDigits: 4,
                                    })
                                  : calc.error ?? "Error"}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                ) : null}
              </CardContent>
            </Card>
          ) : null}

          {showHistory ? (
            <Card>
              <CardHeader className="flex-row flex-wrap items-center justify-between gap-2 pb-2">
                <CardTitle className="flex items-center gap-2">
                  <History className="h-4 w-4 text-slate-500" />
                  <span>Recent History ({historyItems.length})</span>
                </CardTitle>
                <div className="flex items-center gap-2">
                  <Link
                    href="/history"
                    className="text-xs font-medium text-slate-600 hover:text-slate-900 hover:underline"
                  >
                    View full history →
                  </Link>
                </div>
              </CardHeader>
              <CardContent className="space-y-3">
                {historyItems.length > 0 ? (
                  <div className="relative">
                    <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-400" />
                    <input
                      type="search"
                      value={historySearch}
                      onChange={(e) => setHistorySearch(e.target.value)}
                      placeholder="Filter recent questions…"
                      className="h-7 w-full rounded-md border border-slate-200 bg-white pl-8 pr-2.5 text-xs text-slate-800 placeholder:text-slate-400 focus:border-slate-400 focus:outline-none"
                    />
                  </div>
                ) : null}

                {!historyLoaded ? (
                  <div className="flex items-center gap-2 py-2 text-xs text-slate-500">
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    <span>Loading history…</span>
                  </div>
                ) : filteredHistory.length === 0 ? (
                  <p className="py-2 text-xs text-slate-500">
                    {historyItems.length === 0
                      ? "No saved queries yet. Ask a question to save your first cited session."
                      : "No recent queries match your filter."}
                  </p>
                ) : (
                  <div className="max-h-72 divide-y divide-slate-100 overflow-y-auto pr-1">
                    {filteredHistory.map((item) => {
                      const active = savedQueryId === item.id;
                      return (
                        <div
                          key={item.id}
                          className={cn(
                            "flex items-start justify-between gap-2 rounded-md px-2 py-2 transition-colors",
                            active ? "bg-amber-50/70" : "hover:bg-slate-50",
                          )}
                        >
                          <button
                            type="button"
                            disabled={isStreaming}
                            onClick={() => void loadSavedQuery(item.id, true)}
                            className="min-w-0 flex-1 text-left cursor-pointer disabled:opacity-50"
                          >
                            <p className="line-clamp-2 text-xs font-medium text-slate-800">
                              {item.question}
                            </p>
                            <div className="mt-1 flex flex-wrap items-center gap-1.5 text-[11px] text-slate-500">
                              <span>{formatTimestamp(item.created_at)}</span>
                              <span>·</span>
                              <span>{item.citation_count} citations</span>
                              {item.doc_names.length > 0 ? (
                                <>
                                  <span>·</span>
                                  <span className="truncate font-mono">
                                    {item.doc_names.join(", ")}
                                  </span>
                                </>
                              ) : null}
                            </div>
                          </button>

                          <Button
                            type="button"
                            size="sm"
                            variant="ghost"
                            disabled={deletingHistoryId === item.id}
                            onClick={() => void handleDeleteHistoryItem(item.id)}
                            aria-label={`Delete query ${item.question}`}
                            className="h-7 w-7 shrink-0 p-0"
                          >
                            {deletingHistoryId === item.id ? (
                              <Loader2 className="h-3.5 w-3.5 animate-spin text-rose-600" />
                            ) : (
                              <Trash2 className="h-3.5 w-3.5 text-slate-400 hover:text-rose-600" />
                            )}
                          </Button>
                        </div>
                      );
                    })}
                  </div>
                )}
              </CardContent>
            </Card>
          ) : null}
        </div>

        {/* Right column: Citation PDF viewer with bbox highlight overlays */}
        <div className="lg:col-span-6 lg:sticky lg:top-20 lg:h-[calc(100vh-6.5rem)]">
          {selectedCitation ? (
            <PdfViewer
              documentId={selectedCitation.document_id}
              docName={selectedCitation.doc_name}
              pageNumber={selectedCitation.page_number}
              bboxes={selectedCitation.bboxes}
              citationId={selectedCitation.id}
              sectionPath={selectedCitation.section_path}
              snippet={selectedCitation.snippet}
            />
          ) : selectedDocFallback ? (
            <PdfViewer
              documentId={selectedDocFallback.id}
              docName={selectedDocFallback.doc_name}
              pageNumber={1}
            />
          ) : (
            <div className="flex h-full min-h-[480px] flex-col items-center justify-center rounded-lg border border-dashed border-slate-300 bg-white p-8 text-center">
              <FileSearch className="mb-3 h-8 w-8 text-slate-400" />
              <p className="text-sm font-medium text-slate-700">Citation PDF Viewer</p>
              <p className="mt-1 max-w-sm text-xs text-slate-500">
                Ask a question or click any inline <span className="font-mono">[cN]</span>{" "}
                citation badge to inspect the exact filing page with bounding-box source
                highlights.
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
