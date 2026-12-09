"use client";

import { BarChart3, FileText, History, MessageSquareText, ShieldCheck } from "lucide-react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";

import { Badge } from "@/components/ui/badge";
import type { HealthResponse } from "@/lib/types";
import { cn } from "@/lib/utils";

const NAV_ITEMS = [
  { href: "/ask", label: "Ask Documents", icon: MessageSquareText },
  { href: "/history", label: "History", icon: History },
  { href: "/documents", label: "Document Library", icon: FileText },
  { href: "/eval", label: "Eval Dashboard", icon: BarChart3 },
];

export function Navbar() {
  const pathname = usePathname();
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [offline, setOffline] = useState(false);

  useEffect(() => {
    let active = true;
    const loadHealth = () => {
      fetch("/api/healthz")
        .then(async (res) => {
          if (!res.ok) throw new Error("unhealthy");
          return (await res.json()) as HealthResponse;
        })
        .then((data) => {
          if (active) {
            setHealth(data);
            setOffline(false);
          }
        })
        .catch(() => {
          if (active) setOffline(true);
        });
    };
    loadHealth();
    window.addEventListener("documents-changed", loadHealth);
    return () => {
      active = false;
      window.removeEventListener("documents-changed", loadHealth);
    };
  }, []);

  return (
    <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur">
      <div className="mx-auto flex h-14 max-w-[1440px] items-center justify-between px-4 sm:px-6">
        <div className="flex items-center gap-6">
          <Link href="/ask" className="flex items-center gap-2">
            <div className="flex h-8 w-8 items-center justify-center rounded-md bg-slate-900 text-xs font-bold text-white">
              OA
            </div>
            <div className="leading-tight">
              <span className="block text-sm font-semibold text-slate-900">Ocaria Analyst</span>
              <span className="hidden text-[11px] text-slate-500 sm:block">
                Cited Document Q&amp;A
              </span>
            </div>
          </Link>

          <nav className="flex items-center gap-1">
            {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
              const active = pathname === href || pathname.startsWith(`${href}/`);
              return (
                <Link
                  key={href}
                  href={href}
                  className={cn(
                    "inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-sm font-medium transition-colors",
                    active
                      ? "bg-slate-900 text-white"
                      : "text-slate-600 hover:bg-slate-100 hover:text-slate-900",
                  )}
                >
                  <Icon className="h-4 w-4" />
                  <span>{label}</span>
                </Link>
              );
            })}
          </nav>
        </div>

        <div className="flex items-center gap-2">
          {health ? (
            <Badge variant="success" className="hidden sm:inline-flex">
              <ShieldCheck className="h-3.5 w-3.5" />
              <span>
                {health.document_count} docs · {health.bm25_chunk_count.toLocaleString()} chunks
              </span>
            </Badge>
          ) : offline ? (
            <Badge variant="danger">Backend offline</Badge>
          ) : (
            <Badge variant="neutral">Connecting…</Badge>
          )}
        </div>
      </div>
    </header>
  );
}
