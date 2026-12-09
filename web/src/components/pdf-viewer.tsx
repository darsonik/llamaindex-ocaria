"use client";

import dynamic from "next/dynamic";

import type { PdfViewerProps } from "@/components/pdf-viewer-inner";

const DynamicPdfViewer = dynamic(() => import("@/components/pdf-viewer-inner"), {
  ssr: false,
  loading: () => (
    <div className="flex h-[560px] items-center justify-center rounded-lg border border-slate-200 bg-white text-sm text-slate-500">
      Initializing PDF viewer…
    </div>
  ),
});

export function PdfViewer(props: PdfViewerProps) {
  return <DynamicPdfViewer {...props} />;
}
