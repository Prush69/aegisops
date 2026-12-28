import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "AegisOps | Enterprise AI Operations & LLMOps Console",
  description: "Multi-tenant LLMOps Gateway, LangGraph Agents, 11-Layer RAG, SQL Policy, and Voice AI Console",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
