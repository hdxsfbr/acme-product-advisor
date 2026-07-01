import "./globals.css";
import Link from "next/link";
export const metadata = { title: "Acme Product Advisor", description: "Technical product discovery for Acme Instruments" };
export default function Layout({ children }: { children: React.ReactNode }) {
  return <html lang="en"><body><header className="border-b border-slate-800 bg-slate-950/90 px-5 py-4"><div className="mx-auto flex max-w-7xl items-center justify-between"><Link href="/" className="font-semibold"><span className="mr-3 rounded bg-cyan-400 px-2 py-1 text-slate-950">Acme</span> Product Advisor</Link><nav className="flex gap-5 text-sm text-slate-400"><Link href="/">Advisor</Link><Link href="/admin">Sales dashboard</Link></nav></div></header>{children}</body></html>;
}
