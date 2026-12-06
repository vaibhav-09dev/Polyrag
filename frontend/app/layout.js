import "./globals.css";

export const metadata = {
  title: "PolyRAG — Multilingual Corrective RAG",
  description: "Ask questions across documents in any language with citations and grounding verification.",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
