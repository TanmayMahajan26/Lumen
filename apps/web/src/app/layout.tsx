import type { Metadata } from "next";
import { Instrument_Serif, IBM_Plex_Sans, IBM_Plex_Mono } from "next/font/google";
import Link from "next/link";
import "./globals.css";

const serif = Instrument_Serif({ subsets: ["latin"], weight: "400", variable: "--font-serif" });
const sans = IBM_Plex_Sans({ subsets: ["latin"], weight: ["400", "500", "600"], variable: "--font-sans" });
const mono = IBM_Plex_Mono({ subsets: ["latin"], weight: ["400", "500"], variable: "--font-mono" });

export const metadata: Metadata = {
  title: "Lumen — signal in the noise",
  description: "A calibrated, cited, manipulation-resistant AI research desk. Educational only.",
};

const NAV = [
  ["/", "Desk"],
  ["/portfolio", "Portfolio"],
  ["/shield", "Shield"],
  ["/proof", "Proof"],
];

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className={`${serif.variable} ${sans.variable} ${mono.variable} font-sans antialiased`}>
        <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:left-4 focus:top-4 focus:z-20 focus:rounded focus:bg-panel focus:px-3 focus:py-2">
          Skip to content
        </a>
        <header className="sticky top-0 z-10 border-b border-line bg-bg/90 backdrop-blur">
          <div className="mx-auto flex max-w-6xl items-center justify-between px-6 py-4">
            <Link href="/" aria-label="Lumen home" className="text-2xl" style={{ fontFamily: "var(--font-serif)" }}>
              Lumen<span className="text-accent">.</span>
            </Link>
            <nav aria-label="Main" className="flex gap-6 text-sm text-muted">
              {NAV.map(([href, label]) => (
                <Link key={href} href={href} className="hover:text-ink">{label}</Link>
              ))}
            </nav>
          </div>
        </header>
        <main id="main" className="mx-auto max-w-6xl px-6 py-10">{children}</main>
        <footer className="border-t border-line px-6 py-6 text-center text-xs text-muted">
          Educational research tool, not investment advice. Paper trades only, on a dated snapshot of public NSE data. No returns are promised.
          Probabilities are uncertain estimates, never promised returns.
        </footer>
      </body>
    </html>
  );
}
