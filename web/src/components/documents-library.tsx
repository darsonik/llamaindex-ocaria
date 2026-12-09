"use client";

import { ArrowUpRight, FileText, Loader2, Search, Trash2, UploadCloud } from "lucide-react";
import Link from "next/link";
import { useCallback, useEffect, useMemo, useState } from "react";

import { PdfViewer } from "@/components/pdf-viewer";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { UploadDocumentPanel } from "@/components/upload-document-panel";
import type { DeleteDocumentResponse, DocumentItem } from "@/lib/types";
import { cn, formatPeriod } from "@/lib/utils";

export function DocumentsLibrary() {
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [search, setSearch] = useState<string>("");
  const [docTypeFilter, setDocTypeFilter] = useState<string>("");
  const [selectedDoc, setSelectedDoc] = useState<DocumentItem | null>(null);
  const [showUpload, setShowUpload] = useState<boolean>(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const loadDocuments = useCallback((preferredSelect?: DocumentItem) => {
    fetch("/api/documents")
      .then(async (res) => {
        if (!res.ok) throw new Error(`Failed to fetch documents (${res.status})`);
        return (await res.json()) as DocumentItem[];
      })
      .then((docs) => {
        setDocuments(docs);
        if (preferredSelect) {
          setSelectedDoc(preferredSelect);
        } else {
          setSelectedDoc((prev) => {
            if (prev && docs.some((d) => d.id === prev.id)) return prev;
            return docs[0] ?? null;
          });
        }
      })
      .catch((err: unknown) => {
        setError(err instanceof Error ? err.message : "Failed to load documents");
      })
      .finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    loadDocuments();
  }, [loadDocuments]);

  const docTypes = useMemo(() => {
    return Array.from(new Set(documents.map((d) => d.doc_type))).sort();
  }, [documents]);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return documents.filter((d) => {
      if (docTypeFilter && d.doc_type !== docTypeFilter) return false;
      if (q) {
        return (
          d.doc_name.toLowerCase().includes(q) ||
          d.company_name.toLowerCase().includes(q) ||
          d.company_slug.toLowerCase().includes(q)
        );
      }
      return true;
    });
  }, [docTypeFilter, documents, search]);

  const handleDelete = async (doc: DocumentItem) => {
    if (deletingId) return;
    setDeletingId(doc.id);
    setError(null);
    try {
      const res = await fetch(`/api/documents/${encodeURIComponent(doc.id)}`, {
        method: "DELETE",
      });
      const payload = (await res.json()) as DeleteDocumentResponse & { detail?: string };
      if (!res.ok) {
        throw new Error(payload.detail || `Delete failed (${res.status})`);
      }
      window.dispatchEvent(new Event("documents-changed"));
      loadDocuments();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete document");
    } finally {
      setDeletingId(null);
    }
  };

  const uploadVisible = showUpload || (!loading && documents.length === 0);

  return (
    <div className="mx-auto max-w-[1440px] space-y-4 px-4 py-6 sm:px-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold text-slate-900">Document Library</h1>
          <p className="text-xs text-slate-500">
            Upload PDF filings, earnings releases, or reports to parse, index, and query with
            page-level citations.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="relative">
            <Search className="pointer-events-none absolute left-2.5 top-2.5 h-3.5 w-3.5 text-slate-400" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search company or doc..."
              className="h-8 rounded-md border border-slate-200 bg-white pl-8 pr-3 text-xs text-slate-800 placeholder:text-slate-400 focus:border-slate-400 focus:outline-none"
            />
          </div>
          <select
            value={docTypeFilter}
            onChange={(e) => setDocTypeFilter(e.target.value)}
            aria-label="Filter documents by type"
            className="h-8 rounded-md border border-slate-200 bg-white px-2.5 text-xs text-slate-700"
          >
            <option value="">All types</option>
            {docTypes.map((dt) => (
              <option key={dt} value={dt}>
                {dt}
              </option>
            ))}
          </select>
          <Button
            size="sm"
            variant={uploadVisible ? "secondary" : "default"}
            onClick={() => setShowUpload((prev) => !prev)}
          >
            <UploadCloud className="h-3.5 w-3.5" />
            <span>{uploadVisible ? "Hide Upload" : "Upload PDF"}</span>
          </Button>
        </div>
      </div>

      {uploadVisible ? (
        <UploadDocumentPanel
          onUploaded={(uploadedDoc) => {
            loadDocuments(uploadedDoc);
            setShowUpload(false);
          }}
          onCancel={documents.length > 0 ? () => setShowUpload(false) : undefined}
        />
      ) : null}

      {error ? (
        <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">
          {error}
        </div>
      ) : null}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <Card className="lg:col-span-6">
          <CardHeader>
            <CardTitle className="flex items-center justify-between">
              <span>Documents ({filtered.length})</span>
              <span className="text-xs font-normal text-slate-500">
                {filtered.reduce((acc, d) => acc + d.page_count, 0).toLocaleString()} total pages
              </span>
            </CardTitle>
          </CardHeader>
          <CardContent className="p-0">
            {loading ? (
              <div className="p-6 text-sm text-slate-500">Loading documents…</div>
            ) : filtered.length === 0 ? (
              <div className="p-6 text-sm text-slate-500">
                {documents.length === 0
                  ? "No documents indexed yet. Upload a PDF above to get started."
                  : "No documents match your filters."}
              </div>
            ) : (
              <div className="divide-y divide-slate-100">
                {filtered.map((doc) => {
                  const active = selectedDoc?.id === doc.id;
                  const isDeleting = deletingId === doc.id;
                  return (
                    <div
                      key={doc.id}
                      className={cn(
                        "flex flex-wrap items-center justify-between gap-3 px-4 py-3 transition-colors",
                        active ? "bg-slate-50" : "hover:bg-slate-50/60",
                      )}
                    >
                      <button
                        type="button"
                        onClick={() => setSelectedDoc(doc)}
                        className="min-w-0 flex-1 text-left cursor-pointer"
                      >
                        <div className="flex flex-wrap items-center gap-2">
                          <FileText className="h-4 w-4 shrink-0 text-slate-500" />
                          <span className="truncate text-sm font-semibold text-slate-900">
                            {doc.company_name}
                          </span>
                          <Badge variant="info">{doc.doc_type}</Badge>
                          <Badge variant="neutral">
                            {formatPeriod(doc.fiscal_year, doc.fiscal_quarter)}
                          </Badge>
                          {doc.source === "upload" ? (
                            <Badge variant="success">Uploaded</Badge>
                          ) : null}
                        </div>
                        <div className="mt-1 flex flex-wrap items-center gap-2 pl-6 text-xs text-slate-500">
                          <span className="font-mono">{doc.doc_name}</span>
                          <span>·</span>
                          <span className="tabular-nums">{doc.page_count} pages</span>
                          {doc.parse_tier ? (
                            <>
                              <span>·</span>
                              <span>{doc.parse_tier}</span>
                            </>
                          ) : null}
                        </div>
                      </button>

                      <div className="flex items-center gap-1.5">
                        <Link href={`/ask?doc=${encodeURIComponent(doc.id)}`}>
                          <Button variant="outline" size="sm">
                            <span>Ask</span>
                            <ArrowUpRight className="h-3.5 w-3.5" />
                          </Button>
                        </Link>
                        <Button
                          variant="ghost"
                          size="sm"
                          disabled={Boolean(deletingId)}
                          onClick={() => void handleDelete(doc)}
                          aria-label={`Delete ${doc.doc_name}`}
                          className="text-slate-500 hover:bg-rose-50 hover:text-rose-700"
                        >
                          {isDeleting ? (
                            <Loader2 className="h-3.5 w-3.5 animate-spin" />
                          ) : (
                            <Trash2 className="h-3.5 w-3.5" />
                          )}
                        </Button>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </CardContent>
        </Card>

        <div className="lg:col-span-6 lg:sticky lg:top-20 lg:h-[calc(100vh-6.5rem)]">
          {selectedDoc ? (
            <PdfViewer
              documentId={selectedDoc.id}
              docName={selectedDoc.doc_name}
              pageNumber={1}
            />
          ) : (
            <div className="flex h-96 items-center justify-center rounded-lg border border-dashed border-slate-300 bg-white text-sm text-slate-500">
              Select or upload a PDF document to preview it.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
