"use client";

import { CheckCircle2, FileUp, Loader2, UploadCloud } from "lucide-react";
import { useRef, useState } from "react";

import { Button } from "@/components/ui/button";
import type { DocumentItem, UploadDocumentResponse } from "@/lib/types";
import { cn } from "@/lib/utils";

interface UploadDocumentPanelProps {
  onUploaded?: (doc: DocumentItem, response: UploadDocumentResponse) => void;
  onCancel?: () => void;
  compact?: boolean;
}

const DOC_TYPE_OPTIONS = ["OTHER", "10-K", "10-Q", "8-K", "EARNINGS"] as const;
const TIER_OPTIONS = [
  { value: "cost_effective", label: "Cost-effective (default)" },
  { value: "fast", label: "Fast (plain text)" },
  { value: "agentic", label: "Agentic (heavy tables/charts)" },
] as const;

function inferMetadataFromFilename(filename: string): {
  companyName: string;
  docType: string;
  fiscalYear: string;
  fiscalQuarter: string;
} {
  const stem = filename.replace(/\.pdf$/i, "");
  const upper = stem.toUpperCase();

  let docType = "OTHER";
  if (/(?:^|[^A-Z0-9])10-?K(?:$|[^A-Z0-9])/.test(upper)) docType = "10-K";
  else if (/(?:^|[^A-Z0-9])10-?Q(?:$|[^A-Z0-9])/.test(upper)) docType = "10-Q";
  else if (/(?:^|[^A-Z0-9])8-?K(?:$|[^A-Z0-9])/.test(upper)) docType = "8-K";
  else if (/(EARNINGS|RESULTS|DECK)/.test(upper)) docType = "EARNINGS";

  const yearMatch = stem.match(/(?<!\d)(19\d{2}|20[0-3]\d)(?!\d)/);
  const fiscalYear = yearMatch ? yearMatch[1] : "";

  const quarterMatch = stem.match(/(?:^|[^a-z0-9])Q([1-4])(?![a-z0-9])|\d{4}Q([1-4])/i);
  const fiscalQuarter = quarterMatch ? (quarterMatch[1] ?? quarterMatch[2] ?? "") : "";

  const rawCompany = stem
    .split(/[_-]?(?:19\d{2}|20[0-3]\d|Q[1-4]|10-?K|10-?Q|8-?K|earnings|report|filing|deck)\b/i)[0]
    .replace(/[_-]+/g, " ")
    .trim();

  const companyName = (rawCompany || stem.replace(/[_-]+/g, " ").trim())
    .split(/\s+/)
    .filter(Boolean)
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1).toLowerCase())
    .join(" ");

  return {
    companyName: companyName || "Uploaded Document",
    docType,
    fiscalYear,
    fiscalQuarter,
  };
}

export function UploadDocumentPanel({
  onUploaded,
  onCancel,
  compact = false,
}: UploadDocumentPanelProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);

  const [companyName, setCompanyName] = useState("");
  const [docType, setDocType] = useState("OTHER");
  const [fiscalYear, setFiscalYear] = useState("");
  const [fiscalQuarter, setFiscalQuarter] = useState("");
  const [tier, setTier] = useState("cost_effective");

  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [successMsg, setSuccessMsg] = useState<string | null>(null);

  const handleSelectFile = (file: File | null) => {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setError("Please select a valid .pdf file.");
      return;
    }
    setSelectedFile(file);
    setError(null);
    setSuccessMsg(null);
    const inferred = inferMetadataFromFilename(file.name);
    setCompanyName(inferred.companyName);
    setDocType(inferred.docType);
    setFiscalYear(inferred.fiscalYear);
    setFiscalQuarter(inferred.fiscalQuarter);
  };

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedFile || uploading) return;

    setUploading(true);
    setError(null);
    setSuccessMsg(null);

    try {
      const formData = new FormData();
      formData.append("file", selectedFile);
      if (companyName.trim()) formData.append("company_name", companyName.trim());
      if (docType.trim()) formData.append("doc_type", docType.trim());
      if (fiscalYear.trim()) formData.append("fiscal_year", fiscalYear.trim());
      if (fiscalQuarter.trim()) formData.append("fiscal_quarter", fiscalQuarter.trim());
      formData.append("tier", tier);

      const res = await fetch("/api/documents/upload", {
        method: "POST",
        body: formData,
      });

      const payload = (await res.json()) as UploadDocumentResponse & { detail?: string };
      if (!res.ok) {
        throw new Error(payload.detail || `Upload failed (${res.status})`);
      }

      const msg =
        payload.status === "skipped"
          ? `Already indexed (${payload.document.doc_name} · ${payload.document.page_count} pages, SHA-256 match).`
          : `Indexed ${payload.document.doc_name} (${payload.document.page_count} pages · ${payload.chunk_count} chunks).`;
      setSuccessMsg(msg);
      setSelectedFile(null);
      if (fileInputRef.current) fileInputRef.current.value = "";
      window.dispatchEvent(new Event("documents-changed"));
      onUploaded?.(payload.document, payload);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to upload PDF");
    } finally {
      setUploading(false);
    }
  };

  return (
    <form
      onSubmit={(e) => void handleUpload(e)}
      className={cn(
        "rounded-lg border border-slate-200 bg-slate-50/70 p-4 space-y-3",
        compact && "p-3",
      )}
    >
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          const dropped = e.dataTransfer.files?.[0] ?? null;
          handleSelectFile(dropped);
        }}
        onClick={() => fileInputRef.current?.click()}
        className={cn(
          "flex flex-col items-center justify-center rounded-md border-2 border-dashed px-4 py-5 text-center transition-colors cursor-pointer",
          dragOver
            ? "border-amber-500 bg-amber-50/60"
            : "border-slate-300 bg-white hover:border-slate-400",
        )}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept=".pdf,application/pdf"
          className="hidden"
          onChange={(e) => handleSelectFile(e.target.files?.[0] ?? null)}
        />
        <UploadCloud className="mb-2 h-6 w-6 text-slate-500" />
        {selectedFile ? (
          <div className="text-xs">
            <span className="font-semibold text-slate-900">{selectedFile.name}</span>{" "}
            <span className="text-slate-500">
              ({(selectedFile.size / (1024 * 1024)).toFixed(2)} MB)
            </span>
          </div>
        ) : (
          <div className="text-xs text-slate-600">
            <span className="font-semibold text-slate-900">Click to choose a PDF</span> or drag
            and drop here
          </div>
        )}
      </div>

      {selectedFile ? (
        <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-5">
          <label className="block text-[11px] font-medium text-slate-600">
            Company / Entity
            <input
              type="text"
              value={companyName}
              onChange={(e) => setCompanyName(e.target.value)}
              placeholder="e.g. Uber Technologies"
              className="mt-1 h-8 w-full rounded-md border border-slate-200 bg-white px-2.5 text-xs text-slate-800"
            />
          </label>

          <label className="block text-[11px] font-medium text-slate-600">
            Document Type
            <select
              value={docType}
              onChange={(e) => setDocType(e.target.value)}
              className="mt-1 h-8 w-full rounded-md border border-slate-200 bg-white px-2 text-xs text-slate-800"
            >
              {DOC_TYPE_OPTIONS.map((dt) => (
                <option key={dt} value={dt}>
                  {dt}
                </option>
              ))}
            </select>
          </label>

          <label className="block text-[11px] font-medium text-slate-600">
            Fiscal Year
            <input
              type="number"
              min={1990}
              max={2039}
              value={fiscalYear}
              onChange={(e) => setFiscalYear(e.target.value)}
              placeholder="e.g. 2025"
              className="mt-1 h-8 w-full rounded-md border border-slate-200 bg-white px-2.5 text-xs text-slate-800"
            />
          </label>

          <label className="block text-[11px] font-medium text-slate-600">
            Quarter (opt.)
            <select
              value={fiscalQuarter}
              onChange={(e) => setFiscalQuarter(e.target.value)}
              className="mt-1 h-8 w-full rounded-md border border-slate-200 bg-white px-2 text-xs text-slate-800"
            >
              <option value="">Annual / N/A</option>
              <option value="1">Q1</option>
              <option value="2">Q2</option>
              <option value="3">Q3</option>
              <option value="4">Q4</option>
            </select>
          </label>

          <label className="block text-[11px] font-medium text-slate-600">
            Parse Tier
            <select
              value={tier}
              onChange={(e) => setTier(e.target.value)}
              className="mt-1 h-8 w-full rounded-md border border-slate-200 bg-white px-2 text-xs text-slate-800"
            >
              {TIER_OPTIONS.map((t) => (
                <option key={t.value} value={t.value}>
                  {t.label}
                </option>
              ))}
            </select>
          </label>
        </div>
      ) : null}

      {error ? (
        <div className="rounded-md border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">
          {error}
        </div>
      ) : null}

      {successMsg ? (
        <div className="flex items-center gap-2 rounded-md border border-emerald-200 bg-emerald-50 px-3 py-2 text-xs text-emerald-800">
          <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600" />
          <span>{successMsg}</span>
        </div>
      ) : null}

      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-[11px] text-slate-500">
          {uploading
            ? "Parsing PDF via LlamaCloud, chunking & generating 1024-dim embeddings…"
            : "PDFs are deduplicated by SHA-256 and indexed into Postgres + BM25."}
        </span>
        <div className="flex items-center gap-2">
          {onCancel ? (
            <Button variant="ghost" size="sm" onClick={onCancel} disabled={uploading}>
              Close
            </Button>
          ) : null}
          <Button type="submit" size="sm" disabled={!selectedFile || uploading}>
            {uploading ? (
              <>
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                <span>Indexing…</span>
              </>
            ) : (
              <>
                <FileUp className="h-3.5 w-3.5" />
                <span>Upload &amp; Index</span>
              </>
            )}
          </Button>
        </div>
      </div>
    </form>
  );
}
