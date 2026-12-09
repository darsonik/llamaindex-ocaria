"use client";

import {
  ChevronLeft,
  ChevronRight,
  ExternalLink,
  FileText,
  LocateFixed,
  RotateCcw,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Document, Page, pdfjs } from "react-pdf";
import "react-pdf/dist/Page/AnnotationLayer.css";
import "react-pdf/dist/Page/TextLayer.css";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import type { BoundingBox, SignedPdfResponse } from "@/lib/types";

pdfjs.GlobalWorkerOptions.workerSrc = "/pdf.worker.min.mjs";

export interface PdfViewerProps {
  documentId: string;
  docName: string;
  pageNumber?: number;
  bboxes?: BoundingBox[];
  citationId?: string;
  sectionPath?: string;
  snippet?: string;
}

export default function PdfViewerInner({
  documentId,
  docName,
  pageNumber = 1,
  bboxes = [],
  citationId,
  sectionPath,
  snippet,
}: PdfViewerProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [containerWidth, setContainerWidth] = useState<number>(540);
  const [zoom, setZoom] = useState<number>(1);
  const [numPages, setNumPages] = useState<number>(0);

  const targetKey = `${documentId}:${pageNumber}:${citationId ?? ""}`;
  const [manualOverride, setManualOverride] = useState<{
    targetKey: string;
    page: number;
  } | null>(null);

  const activePage =
    manualOverride && manualOverride.targetKey === targetKey
      ? manualOverride.page
      : Math.max(1, pageNumber);

  const [urlByDoc, setUrlByDoc] = useState<Record<string, string>>({});
  const [errorByDoc, setErrorByDoc] = useState<Record<string, string>>({});

  const signedUrl = urlByDoc[documentId];
  const fetchError = errorByDoc[documentId];

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const updateWidth = () => {
      const next = Math.max(300, Math.floor(el.clientWidth - 32));
      setContainerWidth(next);
    };
    updateWidth();

    const observer = new ResizeObserver(updateWidth);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    if (!documentId || urlByDoc[documentId]) return;

    let cancelled = false;
    fetch(`/api/documents/${encodeURIComponent(documentId)}/pdf`)
      .then(async (res) => {
        if (!res.ok) {
          throw new Error(`Failed to load PDF URL (${res.status})`);
        }
        return (await res.json()) as SignedPdfResponse;
      })
      .then((data) => {
        if (!cancelled) {
          setUrlByDoc((prev) => ({ ...prev, [documentId]: data.url }));
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          const msg = err instanceof Error ? err.message : "Failed to load PDF";
          setErrorByDoc((prev) => ({ ...prev, [documentId]: msg }));
        }
      });

    return () => {
      cancelled = true;
    };
  }, [documentId, urlByDoc]);

  const renderedWidth = Math.round(containerWidth * zoom);
  const showHighlights = activePage === pageNumber && bboxes.length > 0;

  const goToPage = (next: number) => {
    const clamped = numPages > 0 ? Math.max(1, Math.min(numPages, next)) : Math.max(1, next);
    setManualOverride({ targetKey, page: clamped });
  };

  return (
    <div className="flex h-full flex-col rounded-lg border border-slate-200 bg-white shadow-2xs">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 bg-slate-50/70 px-3 py-2.5">
        <div className="flex min-w-0 items-center gap-2">
          <FileText className="h-4 w-4 shrink-0 text-slate-600" />
          <div className="min-w-0">
            <div className="flex items-center gap-1.5">
              {citationId ? <Badge variant="warning">[{citationId}]</Badge> : null}
              <span className="truncate text-xs font-semibold text-slate-900">{docName}</span>
            </div>
            {sectionPath ? (
              <p className="truncate text-[11px] text-slate-500">{sectionPath}</p>
            ) : null}
          </div>
        </div>

        {signedUrl ? (
          <a
            href={`${signedUrl}#page=${activePage}`}
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1 rounded border border-slate-200 bg-white px-2 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
          >
            <span>Open PDF</span>
            <ExternalLink className="h-3 w-3" />
          </a>
        ) : null}
      </div>

      {snippet ? (
        <div className="border-b border-amber-100 bg-amber-50/60 px-3 py-2 text-xs text-slate-700">
          <span className="font-semibold text-amber-900">Cited excerpt (p.{pageNumber}): </span>
          <span className="line-clamp-3">{snippet}</span>
        </div>
      ) : null}

      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-3 py-2">
        <div className="flex items-center gap-1">
          <Button
            variant="outline"
            size="sm"
            onClick={() => goToPage(activePage - 1)}
            disabled={activePage <= 1}
            aria-label="Previous page"
          >
            <ChevronLeft className="h-3.5 w-3.5" />
          </Button>
          <span className="px-2 text-xs font-medium tabular-nums text-slate-700">
            Page {activePage}
            {numPages > 0 ? ` / ${numPages}` : ""}
          </span>
          <Button
            variant="outline"
            size="sm"
            onClick={() => goToPage(activePage + 1)}
            disabled={numPages > 0 && activePage >= numPages}
            aria-label="Next page"
          >
            <ChevronRight className="h-3.5 w-3.5" />
          </Button>
          {activePage !== pageNumber ? (
            <Button
              variant="secondary"
              size="sm"
              onClick={() => goToPage(pageNumber)}
              className="ml-1"
            >
              <LocateFixed className="h-3.5 w-3.5" />
              <span>Jump to p.{pageNumber}</span>
            </Button>
          ) : null}
        </div>

        <div className="flex items-center gap-1">
          <Button
            variant="outline"
            size="sm"
            onClick={() => setZoom((z) => Math.max(0.6, Number((z - 0.15).toFixed(2))))}
            aria-label="Zoom out"
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </Button>
          <span className="w-11 text-center text-xs tabular-nums text-slate-600">
            {Math.round(zoom * 100)}%
          </span>
          <Button
            variant="outline"
            size="sm"
            onClick={() => setZoom((z) => Math.min(2.0, Number((z + 0.15).toFixed(2))))}
            aria-label="Zoom in"
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </Button>
          {zoom !== 1 ? (
            <Button
              variant="ghost"
              size="sm"
              onClick={() => setZoom(1)}
              aria-label="Reset zoom"
            >
              <RotateCcw className="h-3.5 w-3.5" />
            </Button>
          ) : null}
        </div>
      </div>

      <div
        ref={containerRef}
        className="flex-1 overflow-auto bg-slate-100/80 p-4 flex justify-center items-start min-h-[480px]"
      >
        {fetchError ? (
          <div className="rounded-md border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">
            {fetchError}
          </div>
        ) : !signedUrl ? (
          <div className="flex h-80 w-full items-center justify-center rounded-md border border-dashed border-slate-300 bg-white text-sm text-slate-500">
            Loading filing PDF…
          </div>
        ) : (
          <div className="relative inline-block border border-slate-300 bg-white shadow-sm">
            <Document
              file={signedUrl}
              onLoadSuccess={({ numPages: total }) => setNumPages(total)}
              loading={
                <div className="flex h-96 w-[480px] items-center justify-center text-sm text-slate-500">
                  Rendering PDF…
                </div>
              }
              error={
                <div className="p-4 text-sm text-rose-700">
                  Failed to render PDF document.
                </div>
              }
            >
              <Page
                pageNumber={activePage}
                width={renderedWidth}
                renderAnnotationLayer
                renderTextLayer
              />
            </Document>

            {showHighlights
              ? bboxes.map((box, index) => (
                  <div
                    key={`${index}-${box.x}-${box.y}`}
                    className="pointer-events-none absolute z-10 rounded-xs border-2 border-amber-500 bg-amber-400/20 shadow-[0_0_0_2px_rgba(245,158,11,0.18)]"
                    style={{
                      left: `${box.x * 100}%`,
                      top: `${box.y * 100}%`,
                      width: `${box.w * 100}%`,
                      height: `${box.h * 100}%`,
                    }}
                  />
                ))
              : null}
          </div>
        )}
      </div>
    </div>
  );
}
