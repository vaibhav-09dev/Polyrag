"use client";

import { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  BookOpen,
  CheckCircle2,
  Clock,
  FileText,
  Globe,
  Loader2,
  Menu,
  Palette,
  RefreshCw,
  Send,
  ShieldAlert,
  ShieldCheck,
  Trash2,
  UploadCloud,
  X,
} from "lucide-react";
import { askQuestion, checkHealth, uploadPdf } from "@/lib/api";

const LANGUAGE_OPTIONS = [
  { code: "auto", label: "Auto (Match question)" },
  { code: "en", label: "English (en)" },
  { code: "hi", label: "Hindi / हिन्दी (hi)" },
  { code: "es", label: "Spanish / Español (es)" },
  { code: "fr", label: "French / Français (fr)" },
  { code: "de", label: "German / Deutsch (de)" },
  { code: "mr", label: "Marathi / मराठी (mr)" },
  { code: "ta", label: "Tamil / தமிழ் (ta)" },
  { code: "ar", label: "Arabic / العربية (ar)" },
];

const THEME_PALETTES = [
  { id: "paper", name: "Paper & Ink", colors: ["#f5f1e8", "#c2410c", "#1c1917"] },
  { id: "obsidian", name: "Obsidian", colors: ["#0d0d0b", "#f59e0b", "#f3f1ea"] },
  { id: "sage", name: "Sage & Moss", colors: ["#ecf2ec", "#1b6b46", "#13251b"] },
  { id: "swiss", name: "Swiss Grid", colors: ["#ffffff", "#1d4ed8", "#0f172a"] },
];

const STARTER_PROMPTS = [
  "What is Artificial Intelligence?",
  "इस दस्तावेज़ में मुख्य विषय क्या है?",
  "How does a solar panel work?",
  "Explain rechargeable batteries in Hindi.",
];

export default function HomePage() {
  const [apiStatus, setApiStatus] = useState("checking");
  const [language, setLanguage] = useState("auto");
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [isSending, setIsSending] = useState(false);

  const [isDragging, setIsDragging] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadError, setUploadError] = useState(null);
  const [uploadedDocs, setUploadedDocs] = useState([]);

  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [theme, setTheme] = useState("paper");

  const fileInputRef = useRef(null);
  const messagesEndRef = useRef(null);

  useEffect(() => {
    const saved = window.localStorage.getItem("polyrag-theme");
    if (saved && THEME_PALETTES.some((p) => p.id === saved)) {
      setTheme(saved);
    }
  }, []);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    window.localStorage.setItem("polyrag-theme", theme);
  }, [theme]);

  const refreshHealth = async () => {
    setApiStatus("checking");
    try {
      await checkHealth();
      setApiStatus("online");
    } catch {
      setApiStatus("offline");
    }
  };

  useEffect(() => {
    refreshHealth();
  }, []);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isSending]);

  const handleFileUpload = async (file) => {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setUploadError("Only PDF files (.pdf) are supported.");
      return;
    }

    setUploadError(null);
    setIsUploading(true);
    try {
      const result = await uploadPdf(file);
      setUploadedDocs((prev) => [
        {
          id: `${result.filename}-${Date.now()}`,
          filename: result.filename,
          chunksStored: result.chunks_stored,
        },
        ...prev,
      ]);
    } catch (err) {
      setUploadError(err.message || "Failed to upload PDF.");
    } finally {
      setIsUploading(false);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    handleFileUpload(file);
  };

  const handleSend = async (promptOverride) => {
    const text = (promptOverride ?? input).trim();
    if (!text || isSending) return;

    const userMsg = {
      id: `user-${Date.now()}`,
      role: "user",
      content: text,
      language,
    };

    setMessages((prev) => [...prev, userMsg]);
    if (promptOverride === undefined) {
      setInput("");
    }
    setIsSending(true);

    try {
      const data = await askQuestion(text, language);
      const assistantMsg = {
        id: `assistant-${Date.now()}`,
        role: "assistant",
        content: data.answer,
        detectedLanguage: data.detected_language,
        responseLanguage: data.response_language,
        citations: data.citations || [],
        retryCount: data.retry_count ?? 0,
        answerSupported: Boolean(data.answer_supported),
        latencyMs: data.latency_ms ?? null,
        stageLatencies: data.stage_latencies_ms || null,
        error: data.error || null,
      };
      setMessages((prev) => [...prev, assistantMsg]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          id: `error-${Date.now()}`,
          role: "assistant",
          isError: true,
          content: err.message || "Failed to get a response from PolyRAG API.",
        },
      ]);
    } finally {
      setIsSending(false);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  return (
    <div className="app-shell" data-theme={theme}>
      {sidebarOpen && (
        <div
          className="sidebar-backdrop"
          onClick={() => setSidebarOpen(false)}
          aria-hidden="true"
        />
      )}

      <aside className={`sidebar ${sidebarOpen ? "open" : ""}`}>
        <div className="sidebar-header">
          <div className="brand">
            <div className="brand-mark">PR</div>
            <div>
              <h1>PolyRAG</h1>
              <p>Multilingual Corrective RAG</p>
            </div>
          </div>
          <button
            type="button"
            className="icon-btn mobile-only"
            onClick={() => setSidebarOpen(false)}
            aria-label="Close sidebar"
          >
            <X size={18} />
          </button>
        </div>

        <div className="status-card">
          <div className="status-left">
            <span className={`status-dot ${apiStatus}`} />
            <span className="status-text">
              {apiStatus === "online" && "Backend Connected"}
              {apiStatus === "offline" && "Backend Offline"}
              {apiStatus === "checking" && "Checking Backend..."}
            </span>
          </div>
          <button
            type="button"
            className="icon-btn"
            onClick={refreshHealth}
            title="Recheck backend health"
            aria-label="Recheck backend health"
          >
            <RefreshCw size={14} className={apiStatus === "checking" ? "spin" : ""} />
          </button>
        </div>

        <section className="sidebar-section">
          <span className="section-label">
            <Palette size={14} />
            Theme &amp; Design
          </span>
          <div className="theme-grid" role="group" aria-label="Color palette">
            {THEME_PALETTES.map((palette) => (
              <button
                key={palette.id}
                type="button"
                className={`theme-btn ${theme === palette.id ? "active" : ""}`}
                onClick={() => setTheme(palette.id)}
                aria-pressed={theme === palette.id}
              >
                <span className="theme-swatches" aria-hidden="true">
                  {palette.colors.map((hex) => (
                    <span
                      key={hex}
                      className="swatch"
                      style={{ backgroundColor: hex }}
                    />
                  ))}
                </span>
                <span>{palette.name}</span>
              </button>
            ))}
          </div>
        </section>

        <section className="sidebar-section">
          <label className="section-label" htmlFor="language-select">
            <Globe size={14} />
            Response Language
          </label>
          <select
            id="language-select"
            className="select-input"
            value={language}
            onChange={(e) => setLanguage(e.target.value)}
          >
            {LANGUAGE_OPTIONS.map((opt) => (
              <option key={opt.code} value={opt.code}>
                {opt.label}
              </option>
            ))}
          </select>
        </section>

        <section className="sidebar-section">
          <span className="section-label">
            <UploadCloud size={14} />
            Ingest PDF Document
          </span>

          <div
            className={`dropzone ${isDragging ? "dragging" : ""} ${
              isUploading ? "disabled" : ""
            }`}
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={handleDrop}
            onClick={() => !isUploading && fileInputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if ((e.key === "Enter" || e.key === " ") && !isUploading) {
                fileInputRef.current?.click();
              }
            }}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".pdf,application/pdf"
              hidden
              onChange={(e) => handleFileUpload(e.target.files?.[0])}
            />
            {isUploading ? (
              <div className="dropzone-content">
                <Loader2 size={22} className="spin accent" />
                <span>Chunking &amp; indexing PDF...</span>
              </div>
            ) : (
              <div className="dropzone-content">
                <UploadCloud size={22} className="accent" />
                <span>Drop a PDF here or click to upload</span>
                <small>Indexed into Pinecone for Q&amp;A</small>
              </div>
            )}
          </div>

          {uploadError && (
            <div className="inline-alert error">
              <AlertCircle size={14} />
              <span>{uploadError}</span>
            </div>
          )}

          {uploadedDocs.length > 0 && (
            <div className="uploaded-list">
              {uploadedDocs.map((doc) => (
                <div key={doc.id} className="uploaded-item">
                  <FileText size={15} className="accent" />
                  <div className="uploaded-meta">
                    <span className="uploaded-name" title={doc.filename}>
                      {doc.filename}
                    </span>
                    <small>{doc.chunksStored} chunks indexed</small>
                  </div>
                  <CheckCircle2 size={15} className="success-icon" />
                </div>
              ))}
            </div>
          )}
        </section>

        <div className="sidebar-footer">
          <button
            type="button"
            className="clear-btn"
            onClick={() => setMessages([])}
            disabled={messages.length === 0}
          >
            <Trash2 size={15} />
            Clear Conversation
          </button>
        </div>
      </aside>

      <main className="chat-main">
        <header className="chat-topbar">
          <div className="topbar-left">
            <button
              type="button"
              className="icon-btn mobile-only"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open sidebar"
            >
              <Menu size={20} />
            </button>
            <div>
              <h2>Document Q&amp;A</h2>
              <p>Ask in any language — answers are grounded and cited from Pinecone</p>
            </div>
          </div>
          <span className="lang-pill">
            <Globe size={13} />
            {language === "auto" ? "Auto-detect" : language.toUpperCase()}
          </span>
        </header>

        <div className="messages-container">
          {messages.length === 0 ? (
            <div className="empty-state">
              <span className="empty-eyebrow">
                <BookOpen size={14} />
                Corrective Multilingual Retrieval
              </span>
              <h3>Ask your documents in any language</h3>
              <p>
                PolyRAG detects your question language, retrieves matching chunks from
                Pinecone, grades relevance, rewrites queries if needed, and validates
                factual grounding.
              </p>
              <div className="starter-grid">
                {STARTER_PROMPTS.map((prompt, index) => (
                  <button
                    key={prompt}
                    type="button"
                    className="starter-chip"
                    onClick={() => handleSend(prompt)}
                    disabled={isSending}
                  >
                    <span className="starter-index">0{index + 1}</span>
                    <span>{prompt}</span>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="messages-list">
              {messages.map((msg) => (
                <div key={msg.id} className={`message-row ${msg.role}`}>
                  <div
                    className={`message-bubble ${msg.role} ${
                      msg.isError ? "error-bubble" : ""
                    }`}
                  >
                    {msg.role === "user" ? (
                      <p className="message-text">{msg.content}</p>
                    ) : msg.isError ? (
                      <div className="error-content">
                        <AlertCircle size={16} />
                        <span>{msg.content}</span>
                      </div>
                    ) : (
                      <>
                        <p className="message-text">{msg.content}</p>

                        <div className="meta-badges">
                          <span
                            className={`badge ${
                              msg.answerSupported ? "badge-ok" : "badge-warn"
                            }`}
                          >
                            {msg.answerSupported ? (
                              <ShieldCheck size={13} />
                            ) : (
                              <ShieldAlert size={13} />
                            )}
                            {msg.answerSupported
                              ? "Grounded in docs"
                              : "Unverified"}
                          </span>

                          {msg.responseLanguage && (
                            <span className="badge badge-neutral">
                              <Globe size={13} />
                              {msg.detectedLanguage &&
                              msg.detectedLanguage !== "unknown" &&
                              msg.detectedLanguage !== msg.responseLanguage
                                ? `${msg.detectedLanguage} -> ${msg.responseLanguage}`
                                : `lang: ${msg.responseLanguage}`}
                            </span>
                          )}

                          {msg.retryCount > 0 && (
                            <span className="badge badge-neutral">
                              Rewritten ×{msg.retryCount}
                            </span>
                          )}

                          {msg.latencyMs != null && (
                            <span
                              className="badge badge-neutral"
                              title={
                                msg.stageLatencies
                                  ? Object.entries(msg.stageLatencies)
                                      .map(([k, v]) => `${k}: ${v}ms`)
                                      .join(" | ")
                                  : undefined
                              }
                            >
                              <Clock size={13} />
                              {msg.latencyMs >= 1000
                                ? `${(msg.latencyMs / 1000).toFixed(2)}s`
                                : `${Math.round(msg.latencyMs)}ms`}
                            </span>
                          )}
                        </div>

                        {msg.citations?.length > 0 && (
                          <div className="citations-box">
                            <span className="citations-title">Sources</span>
                            <div className="citations-list">
                              {msg.citations.map((cite) => (
                                <span
                                  key={`${msg.id}-cite-${cite.id}`}
                                  className="citation-chip"
                                >
                                  <strong>[{cite.id}]</strong> {cite.source || "Document"}
                                  {cite.page != null ? ` · Page ${cite.page}` : ""}
                                </span>
                              ))}
                            </div>
                          </div>
                        )}
                      </>
                    )}
                  </div>
                </div>
              ))}

              {isSending && (
                <div className="message-row assistant">
                  <div className="message-bubble assistant loading-bubble">
                    <Loader2 size={16} className="spin accent" />
                    <span>Retrieving, grading &amp; validating answer...</span>
                  </div>
                </div>
              )}

              <div ref={messagesEndRef} />
            </div>
          )}
        </div>

        <footer className="composer-bar">
          <div className="composer-inner">
            <textarea
              className="composer-input"
              rows={1}
              placeholder="Ask a question in English, Hindi, Hinglish, Spanish..."
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              disabled={isSending}
            />
            <button
              type="button"
              className="send-btn"
              onClick={() => handleSend()}
              disabled={!input.trim() || isSending}
              aria-label="Send message"
            >
              {isSending ? <Loader2 size={18} className="spin" /> : <Send size={18} />}
            </button>
          </div>
        </footer>
      </main>
    </div>
  );
}
