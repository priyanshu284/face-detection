import type { Metadata } from "next";
import { Navbar } from "@/components/Navbar";
import "./globals.css";

export const metadata: Metadata = {
  title: "VeriLens AI — AI Image Detection & Forensics Lab",
  description:
    "BCA semester AI/ML research platform for probabilistic detection of AI-generated vs real photographs with Grad-CAM explainability.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="h-full antialiased">
      <body className="flex min-h-full flex-col bg-slate-50 text-slate-900 dark:bg-[#070b14] dark:text-slate-100">
        <Navbar />
        <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-7 sm:px-6 lg:px-8">
          {children}
        </main>
        <footer className="border-t border-slate-200/80 bg-white/60 py-4 text-center text-xs text-slate-500 dark:border-slate-800/80 dark:bg-slate-950/40 dark:text-slate-400">
          VeriLens AI · Probabilistic AI Image Detection Research Platform · EfficientNet-B0 + Grad-CAM + FastAPI + Next.js
        </footer>
      </body>
    </html>
  );
}
