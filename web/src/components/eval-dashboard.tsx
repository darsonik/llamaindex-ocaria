"use client";

import {
  AlertCircle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Layers,
  XCircle,
} from "lucide-react";
import { Fragment, useEffect, useMemo, useState } from "react";

import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import type { EvalRunDetail, EvalRunSummary } from "@/lib/types";
import { cn, formatLatency, formatPercent, formatUsd } from "@/lib/utils";

type StageFilter = "all" | "m3" | "m2";
type VerdictFilter = "all" | "correct" | "incorrect";

function MetricBar({ value, colorClass = "bg-slate-800" }: { value?: number | null; colorClass?: string }) {
  const pct = value !== null && value !== undefined ? Math.max(0, Math.min(100, value * 100)) : 0;
  return (
    <div className="flex items-center gap-2">
      <div className="h-1.5 w-16 overflow-hidden rounded-full bg-slate-100">
        <div className={cn("h-full rounded-full", colorClass)} style={{ width: `${pct}%` }} />
      </div>
      <span className="tabular-nums text-xs text-slate-700">{formatPercent(value)}</span>
    </div>
  );
}

export function EvalDashboard() {
  const [runs, setRuns] = useState<EvalRunSummary[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string>("");
  const [detail, setDetail] = useState<EvalRunDetail | null>(null);
  const [loadingRuns, setLoadingRuns] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const [stageFilter, setStageFilter] = useState<StageFilter>("all");
  const [qTypeFilter, setQTypeFilter] = useState<string>("");
  const [verdictFilter, setVerdictFilter] = useState<VerdictFilter>("all");
  const [expandedIds, setExpandedIds] = useState<Record<string, boolean>>({});

  useEffect(() => {
    fetch("/api/eval/runs")
      .then(async (res) => {
        if (!res.ok) throw new Error(`Failed to fetch eval runs (${res.status})`);
        return (await res.json()) as EvalRunSummary[];
      })
      .then((data) => {
        setRuns(data);
        const preferred =
          data.find((r) => r.config_name === "m3_full__shared") ??
          data.find((r) => r.config_name.startsWith("m3_")) ??
          data[0];
        if (preferred) {
          setSelectedRunId(preferred.id);
        }
      })
      .catch((err: unknown) => {
        setError(err instanceof Error ? err.message : "Failed to load eval runs");
      })
      .finally(() => setLoadingRuns(false));
  }, []);

  useEffect(() => {
    if (!selectedRunId) return;
    let active = true;
    fetch(`/api/eval/runs/${encodeURIComponent(selectedRunId)}`)
      .then(async (res) => {
        if (!res.ok) throw new Error(`Failed to load eval run detail (${res.status})`);
        return (await res.json()) as EvalRunDetail;
      })
      .then((data) => {
        if (active) {
          setDetail(data);
          setExpandedIds({});
        }
      })
      .catch((err: unknown) => {
        if (active) {
          setError(err instanceof Error ? err.message : "Failed to load run details");
        }
      });
    return () => {
      active = false;
    };
  }, [selectedRunId]);

  const loadingDetail = Boolean(selectedRunId) && detail?.id !== selectedRunId;

  const filteredRuns = useMemo(() => {
    return runs.filter((r) => {
      if (stageFilter === "m3") return r.config_name.startsWith("m3_");
      if (stageFilter === "m2") return !r.config_name.startsWith("m3_");
      return true;
    });
  }, [runs, stageFilter]);

  const questionTypes = useMemo(() => {
    if (!detail) return [];
    return Array.from(
      new Set(detail.results.map((r) => r.question_type).filter((x): x is string => Boolean(x))),
    ).sort();
  }, [detail]);

  const filteredResults = useMemo(() => {
    if (!detail) return [];
    return detail.results.filter((r) => {
      if (qTypeFilter && r.question_type !== qTypeFilter) return false;
      if (verdictFilter === "correct" && r.correct !== true) return false;
      if (verdictFilter === "incorrect" && r.correct !== false) return false;
      return true;
    });
  }, [detail, qTypeFilter, verdictFilter]);

  const summary = detail?.summary_metrics;

  return (
    <div className="mx-auto max-w-[1440px] space-y-6 px-4 py-6 sm:px-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold text-slate-900">FinanceBench Evaluation Dashboard</h1>
          <p className="text-xs text-slate-500">
            Measured retrieval, answer correctness, citation precision, numeric grounding, cost &amp;
            latency across ablations.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <Badge variant="info">
            Paper baseline: 19% accurate (81% failed/refused on GPT-4-Turbo shared store)
          </Badge>
        </div>
      </div>

      {error ? (
        <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">
          {error}
        </div>
      ) : null}

      {/* Headline KPI strip for selected run */}
      {summary ? (
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
          <Card>
            <CardContent className="p-3.5">
              <p className="text-[11px] font-medium uppercase tracking-wide text-slate-500">
                Answer Accuracy
              </p>
              <p className="mt-1 text-2xl font-bold tabular-nums text-emerald-700">
                {formatPercent(summary.answer_accuracy)}
              </p>
              <p className="mt-0.5 text-[11px] text-slate-500">
                Refused: {formatPercent(summary.refusal_rate)}
              </p>
            </CardContent>
          </Card>

          <Card>
            <CardContent className="p-3.5">
              <p className="text-[11px] font-medium uppercase tracking-wide text-slate-500">
                Page Recall@5
              </p>
              <p className="mt-1 text-2xl font-bold tabular-nums text-slate-900">
                {formatPercent(summary.recall_at_5)}
              </p>
              <p className="mt-0.5 text-[11px] text-slate-500">
                MRR: {summary.mrr !== undefined ? summary.mrr.toFixed(3) : "—"}
              </p>
            </CardContent>
          </Card>

          <Card>
            <CardContent className="p-3.5">
              <p className="text-[11px] font-medium uppercase tracking-wide text-slate-500">
                Citation Precision
              </p>
              <p className="mt-1 text-2xl font-bold tabular-nums text-slate-900">
                {formatPercent(summary.citation_precision)}
              </p>
              <p className="mt-0.5 text-[11px] text-slate-500">Cross-family judge</p>
            </CardContent>
          </Card>

          <Card>
            <CardContent className="p-3.5">
              <p className="text-[11px] font-medium uppercase tracking-wide text-slate-500">
                Numeric Grounding
              </p>
              <p className="mt-1 text-2xl font-bold tabular-nums text-slate-900">
                {formatPercent(summary.numeric_grounding_rate)}
              </p>
              <p className="mt-0.5 text-[11px] text-slate-500">
                Doc res (narrow): {formatPercent(summary.narrow_doc_resolution_rate)}
              </p>
            </CardContent>
          </Card>

          <Card>
            <CardContent className="p-3.5">
              <p className="text-[11px] font-medium uppercase tracking-wide text-slate-500">
                Avg Cost / Query
              </p>
              <p className="mt-1 text-2xl font-bold tabular-nums text-slate-900">
                {formatUsd(summary.avg_cost_usd, 5)}
              </p>
              <p className="mt-0.5 text-[11px] text-slate-500">
                Total: {formatUsd(summary.total_cost_usd, 4)}
              </p>
            </CardContent>
          </Card>

          <Card>
            <CardContent className="p-3.5">
              <p className="text-[11px] font-medium uppercase tracking-wide text-slate-500">
                p50 Latency
              </p>
              <p className="mt-1 text-2xl font-bold tabular-nums text-slate-900">
                {formatLatency(summary.p50_latency_ms)}
              </p>
              <p className="mt-0.5 text-[11px] text-slate-500">
                p95: {formatLatency(summary.p95_latency_ms)}
              </p>
            </CardContent>
          </Card>
        </div>
      ) : null}

      {/* Ablation runs table */}
      <Card>
        <CardHeader className="flex-row flex-wrap items-center justify-between gap-2">
          <CardTitle className="flex items-center gap-2">
            <Layers className="h-4 w-4 text-slate-500" />
            <span>Ablation Runs ({filteredRuns.length})</span>
          </CardTitle>

          <div className="flex items-center gap-1 rounded-md border border-slate-200 bg-slate-50 p-0.5 text-xs">
            {(
              [
                ["all", "All Runs"],
                ["m3", "M3 Full"],
                ["m2", "M2 Retrieval"],
              ] as const
            ).map(([val, label]) => (
              <button
                key={val}
                type="button"
                onClick={() => setStageFilter(val)}
                className={cn(
                  "rounded px-2.5 py-1 font-medium transition-colors cursor-pointer",
                  stageFilter === val
                    ? "bg-white text-slate-900 shadow-2xs"
                    : "text-slate-600 hover:text-slate-900",
                )}
              >
                {label}
              </button>
            ))}
          </div>
        </CardHeader>

        <CardContent className="overflow-x-auto p-0">
          {loadingRuns ? (
            <div className="p-6 text-sm text-slate-500">Loading evaluation runs…</div>
          ) : (
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 bg-slate-50 text-slate-500">
                <tr>
                  <th className="px-4 py-2.5 font-medium">Config</th>
                  <th className="px-3 py-2.5 font-medium">N</th>
                  <th className="px-3 py-2.5 font-medium">Doc Res.</th>
                  <th className="px-3 py-2.5 font-medium">Recall@5</th>
                  <th className="px-3 py-2.5 font-medium">Accuracy</th>
                  <th className="px-3 py-2.5 font-medium">Cit. Prec.</th>
                  <th className="px-3 py-2.5 font-medium">Grounded</th>
                  <th className="px-3 py-2.5 text-right font-medium">$/Query</th>
                  <th className="px-4 py-2.5 text-right font-medium">p50</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {filteredRuns.map((run) => {
                  const m = run.summary_metrics;
                  const active = run.id === selectedRunId;
                  return (
                    <tr
                      key={run.id}
                      onClick={() => setSelectedRunId(run.id)}
                      className={cn(
                        "cursor-pointer transition-colors",
                        active ? "bg-amber-50/70" : "hover:bg-slate-50",
                      )}
                    >
                      <td className="px-4 py-2.5">
                        <div className="flex items-center gap-2">
                          <span className="font-mono font-semibold text-slate-900">
                            {run.config_name}
                          </span>
                          {run.git_sha ? (
                            <span className="font-mono text-[11px] text-slate-400">
                              {run.git_sha}
                            </span>
                          ) : null}
                        </div>
                      </td>
                      <td className="px-3 py-2.5 tabular-nums text-slate-700">
                        {m.question_count ?? run.result_count}
                      </td>
                      <td className="px-3 py-2.5">
                        <MetricBar value={m.narrow_doc_resolution_rate} colorClass="bg-sky-600" />
                      </td>
                      <td className="px-3 py-2.5">
                        <MetricBar value={m.recall_at_5} colorClass="bg-indigo-600" />
                      </td>
                      <td className="px-3 py-2.5">
                        <MetricBar value={m.answer_accuracy} colorClass="bg-emerald-600" />
                      </td>
                      <td className="px-3 py-2.5 tabular-nums text-slate-700">
                        {formatPercent(m.citation_precision)}
                      </td>
                      <td className="px-3 py-2.5 tabular-nums text-slate-700">
                        {formatPercent(m.numeric_grounding_rate)}
                      </td>
                      <td className="px-3 py-2.5 text-right tabular-nums text-slate-700">
                        {formatUsd(m.avg_cost_usd, 5)}
                      </td>
                      <td className="px-4 py-2.5 text-right tabular-nums text-slate-700">
                        {formatLatency(m.p50_latency_ms)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )}
        </CardContent>
      </Card>

      {/* Per-question drill-down */}
      {detail ? (
        <Card>
          <CardHeader className="flex-row flex-wrap items-center justify-between gap-2">
            <div>
              <CardTitle>
                Per-Question Breakdown —{" "}
                <span className="font-mono">{detail.config_name}</span>
              </CardTitle>
              <p className="text-xs text-slate-500">
                Click any row to compare gold vs. predicted answers and evidence pages.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <select
                value={qTypeFilter}
                onChange={(e) => setQTypeFilter(e.target.value)}
                aria-label="Filter by question type"
                className="h-8 rounded-md border border-slate-200 bg-white px-2 text-xs text-slate-700"
              >
                <option value="">All question types</option>
                {questionTypes.map((qt) => (
                  <option key={qt} value={qt}>
                    {qt}
                  </option>
                ))}
              </select>

              <select
                value={verdictFilter}
                onChange={(e) => setVerdictFilter(e.target.value as VerdictFilter)}
                aria-label="Filter by verdict"
                className="h-8 rounded-md border border-slate-200 bg-white px-2 text-xs text-slate-700"
              >
                <option value="all">All verdicts</option>
                <option value="correct">Correct only</option>
                <option value="incorrect">Incorrect / ungraded</option>
              </select>
            </div>
          </CardHeader>

          <CardContent className="overflow-x-auto p-0">
            {loadingDetail ? (
              <div className="p-6 text-sm text-slate-500">Loading question results…</div>
            ) : (
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-200 bg-slate-50 text-slate-500">
                  <tr>
                    <th className="w-8 px-3 py-2" />
                    <th className="px-3 py-2 font-medium">Question ID</th>
                    <th className="px-3 py-2 font-medium">Filing</th>
                    <th className="px-3 py-2 font-medium">Type</th>
                    <th className="px-3 py-2 font-medium">Verdict</th>
                    <th className="px-3 py-2 font-medium">Recall@5</th>
                    <th className="px-3 py-2 font-medium">Cit. Prec.</th>
                    <th className="px-3 py-2 text-right font-medium">Cost</th>
                    <th className="px-4 py-2 text-right font-medium">Latency</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {filteredResults.map((row) => {
                    const isExpanded = Boolean(expandedIds[row.id]);
                    return (
                      <Fragment key={row.id}>
                        <tr
                          onClick={() =>
                            setExpandedIds((prev) => ({ ...prev, [row.id]: !prev[row.id] }))
                          }
                          className="cursor-pointer hover:bg-slate-50"
                        >
                          <td className="px-3 py-2.5 text-slate-400">
                            {isExpanded ? (
                              <ChevronDown className="h-4 w-4" />
                            ) : (
                              <ChevronRight className="h-4 w-4" />
                            )}
                          </td>
                          <td className="px-3 py-2.5 font-mono text-slate-800">
                            {row.financebench_id}
                          </td>
                          <td className="px-3 py-2.5 font-mono text-slate-700">
                            {row.doc_name ?? "—"}
                          </td>
                          <td className="px-3 py-2.5 text-slate-600">
                            {row.question_type ?? "—"}
                          </td>
                          <td className="px-3 py-2.5">
                            {row.correct === true ? (
                              <Badge variant="success">
                                <CheckCircle2 className="h-3 w-3" />
                                <span>Correct</span>
                              </Badge>
                            ) : row.correct === false ? (
                              <Badge variant="danger">
                                <XCircle className="h-3 w-3" />
                                <span>Incorrect</span>
                              </Badge>
                            ) : (
                              <Badge variant="neutral">
                                <AlertCircle className="h-3 w-3" />
                                <span>Retrieval only</span>
                              </Badge>
                            )}
                          </td>
                          <td className="px-3 py-2.5 tabular-nums text-slate-700">
                            {formatPercent(row.page_recall_at_5)}
                          </td>
                          <td className="px-3 py-2.5 tabular-nums text-slate-700">
                            {formatPercent(row.citation_precision)}
                          </td>
                          <td className="px-3 py-2.5 text-right tabular-nums text-slate-700">
                            {formatUsd(row.cost_usd, 5)}
                          </td>
                          <td className="px-4 py-2.5 text-right tabular-nums text-slate-700">
                            {formatLatency(row.latency_ms)}
                          </td>
                        </tr>
                        {isExpanded ? (
                          <tr className="bg-slate-50/70">
                            <td colSpan={9} className="px-6 py-4">
                              <div className="space-y-3 text-xs">
                                {row.question ? (
                                  <div>
                                    <p className="font-semibold text-slate-700">Question</p>
                                    <p className="mt-0.5 text-slate-900">{row.question}</p>
                                  </div>
                                ) : null}
                                <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                                  <div className="rounded-md border border-slate-200 bg-white p-3">
                                    <p className="font-semibold text-slate-700">Gold Answer</p>
                                    <p className="mt-1 whitespace-pre-wrap text-slate-800">
                                      {row.gold_answer ?? "—"}
                                    </p>
                                    {row.gold_pages.length > 0 ? (
                                      <p className="mt-2 font-mono text-[11px] text-slate-500">
                                        Evidence pages:{" "}
                                        {row.gold_pages
                                          .map((g) => `${g.doc_name} p.${g.page_number}`)
                                          .join(", ")}
                                      </p>
                                    ) : null}
                                  </div>
                                  <div className="rounded-md border border-slate-200 bg-white p-3">
                                    <p className="font-semibold text-slate-700">Predicted Answer</p>
                                    <p className="mt-1 whitespace-pre-wrap text-slate-800">
                                      {row.predicted_answer ?? "(retrieval-only run)"}
                                    </p>
                                  </div>
                                </div>
                              </div>
                            </td>
                          </tr>
                        ) : null}
                      </Fragment>
                    );
                  })}
                </tbody>
              </table>
            )}
          </CardContent>
        </Card>
      ) : null}
    </div>
  );
}
