"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { fetchHealth } from "@/lib/api";
import type { HealthResponse } from "@/lib/types";
import { FlaskIcon, HistoryIcon, ScanEyeIcon } from "./Icons";

const NAV_ITEMS = [
  { href: "/", label: "Detector", icon: ScanEyeIcon },
  { href: "/history", label: "History", icon: HistoryIcon },
  { href: "/research", label: "Research", icon: FlaskIcon },
];

export function Navbar() {
  const pathname = usePathname();
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [offline, setOffline] = useState(false);

  useEffect(() => {
    let active = true;
    fetchHealth()
      .then((res) => {
        if (!active) return;
        setHealth(res);
        setOffline(false);
      })
      .catch(() => {
        if (!active) return;
        setHealth(null);
        setOffline(true);
      });
    return () => {
      active = false;
    };
  }, [pathname]);

  const modeBadge = offline
    ? {
        dot: "bg-rose-500",
        text: "API Offline",
        cls: "border-rose-500/25 bg-rose-500/10 text-rose-700 dark:text-rose-300",
      }
    : !health
      ? {
          dot: "bg-slate-400 animate-pulse",
          text: "Connecting…",
          cls: "border-slate-300 bg-slate-100 text-slate-600 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300",
        }
      : health.weights_loaded
        ? {
            dot: "bg-emerald-500",
            text: `${health.model_arch} · Ready`,
            cls: "border-emerald-500/25 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300",
          }
        : {
            dot: "bg-amber-500",
            text: "Baseline Mode",
            cls: "border-amber-500/25 bg-amber-500/10 text-amber-700 dark:text-amber-300",
          };

  return (
    <header className="sticky top-0 z-40 border-b border-slate-200/80 bg-white/85 backdrop-blur-md dark:border-slate-800/80 dark:bg-[#0b1120]/85">
      <div className="mx-auto flex h-16 max-w-7xl items-center justify-between gap-4 px-4 sm:px-6 lg:px-8">
        <Link href="/" className="flex items-center gap-2.5 group">
          <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-indigo-600 to-cyan-500 text-white shadow-sm transition-transform group-hover:scale-[1.03]">
            <ScanEyeIcon className="h-5 w-5" />
          </span>
          <div className="leading-tight">
            <div className="text-sm font-semibold tracking-tight text-slate-900 dark:text-slate-100">
              VeriLens AI
            </div>
            <div className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
              AI Image Forensics Lab
            </div>
          </div>
        </Link>

        <nav className="flex items-center gap-1 rounded-xl border border-slate-200/70 bg-slate-100/70 p-1 dark:border-slate-800 dark:bg-slate-900/70">
          {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
            const active = pathname === href;
            return (
              <Link
                key={href}
                href={href}
                className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-medium transition-all ${
                  active
                    ? "bg-white text-indigo-600 shadow-xs dark:bg-slate-800 dark:text-cyan-300"
                    : "text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100"
                }`}
              >
                <Icon className="h-4 w-4" />
                <span>{label}</span>
              </Link>
            );
          })}
        </nav>

        <div
          className={`hidden items-center gap-2 rounded-full border px-3 py-1 font-mono text-[11px] font-medium sm:inline-flex ${modeBadge.cls}`}
          title={
            health
              ? `Storage: ${health.storage_backend} | Device: ${health.device} | Heatmap: ${health.heatmap_method}`
              : "Start FastAPI backend on port 8000"
          }
        >
          <span className={`h-2 w-2 rounded-full ${modeBadge.dot}`} />
          <span>{modeBadge.text}</span>
        </div>
      </div>
    </header>
  );
}
