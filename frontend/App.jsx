import { useMemo, useState } from "react";
import { useDropzone } from "react-dropzone";

const API_BASE = import.meta.env.VITE_API_BASE_URL || "";

function ConfidenceBar({ label, confidence, detected }) {
  return (
    <div className="result-row">
      <div className="result-topline">
        <span className="result-label">{label.replaceAll("_", " ")}</span>
        <span className={`result-badge ${detected ? "alert" : ""}`}>
          {detected ? "Flagged" : "Low signal"}
        </span>
      </div>
      <div className="result-meter">
        <div
          className={`result-fill ${detected ? "alert" : ""}`}
          style={{ width: `${Math.min(confidence, 100)}%` }}
        />
      </div>
      <div className="result-meta">{confidence.toFixed(1)}% confidence</div>
    </div>
  );
}

function QuestionChip({ text, onClick, active }) {
  return (
    <button type="button" className={`history-chip ${active ? "active" : ""}`} onClick={onClick}>
      {text}
    </button>
  );
}

export default function App() {
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [results, setResults] = useState([]);
  const [heatmap, setHeatmap] = useState("");
  const [showViewer, setShowViewer] = useState(false);
  const [chatInput, setChatInput] = useState("");
  const [activeHistory, setActiveHistory] = useState("");
  const [chatMessages, setChatMessages] = useState([
    {
      role: "assistant",
      content:
        "I can explain the screening output in plain language, but I cannot diagnose disease. Please consult a licensed physician for medical advice.",
    },
  ]);
  const [loadingPredict, setLoadingPredict] = useState(false);
  const [loadingChat, setLoadingChat] = useState(false);
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");

  const questionHistory = useMemo(() => {
    const seen = new Set();
    return chatMessages
      .filter((message) => message.role === "user")
      .map((message) => message.content.trim())
      .filter((text) => {
        if (!text || seen.has(text)) return false;
        seen.add(text);
        return true;
      })
      .slice(-6)
      .reverse();
  }, [chatMessages]);

  const topResults = useMemo(
    () => [...results].sort((a, b) => b.confidence - a.confidence).slice(0, 6),
    [results],
  );

  const onDrop = (acceptedFiles) => {
    const selected = acceptedFiles[0];
    if (!selected) return;

    setFile(selected);
    setPreviewUrl(URL.createObjectURL(selected));
    setResults([]);
    setHeatmap("");
    setShowViewer(false);
    setError("");
    setNotice("");
  };

  const { getRootProps, getInputProps, open } = useDropzone({
    accept: { "image/*": [".png", ".jpg", ".jpeg"] },
    maxFiles: 1,
    noClick: true,
    onDrop,
  });

  const highlightedMessageIndex = activeHistory
    ? chatMessages.findIndex(
        (message) => message.role === "user" && message.content.trim() === activeHistory,
      )
    : -1;

  const runPrediction = async () => {
    if (!file) {
      setError("Please attach a chest X-ray image first.");
      return;
    }

    setLoadingPredict(true);
    setError("");

    try {
      const formData = new FormData();
      formData.append("file", file);

      const response = await fetch(`${API_BASE}/predict`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || "Prediction failed.");
      }

      setResults(data.predictions || []);
      setHeatmap(data.heatmap_base64 || "");
      setNotice(data.model_notice || data.gradcam_notice || "");
    } catch (err) {
      setError(err.message || "Prediction failed.");
    } finally {
      setLoadingPredict(false);
    }
  };

  const sendChat = async () => {
    const trimmed = chatInput.trim();
    if (!trimmed || loadingChat) return;

    const historyForRequest = [...chatMessages, { role: "user", content: trimmed }];
    setChatMessages(historyForRequest);
    setLoadingChat(true);
    setError("");
    setChatInput("");

    try {
      const response = await fetch(`${API_BASE}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: trimmed,
          diagnosis_context: results,
          chat_history: historyForRequest.slice(-8),
        }),
      });

      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || "Chat request failed.");
      }

      setChatMessages((prev) => [...prev, { role: "assistant", content: data.response }]);
      if (data.model_notice) {
        setNotice(data.model_notice);
      }
    } catch (err) {
      setChatMessages((prev) => prev.slice(0, -1));
      setChatInput(trimmed);
      setError(err.message || "Chat request failed.");
    } finally {
      setLoadingChat(false);
    }
  };

  const handleInputKeyDown = async (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      await sendChat();
    }
  };

  return (
    <div className="app-shell" {...getRootProps()}>
      <input {...getInputProps()} />

      <aside className="insights-panel">
        <div className="brand-block">
          <div className="eyebrow">Clinical Assistant</div>
          <h1>Chest X-ray Review</h1>
          <p>Upload, analyze, review.</p>
        </div>

        <div className="tool-row">
          <button type="button" className="ghost-button" onClick={open}>
            {file ? "Replace X-ray" : "Attach X-ray"}
          </button>
          <button type="button" className="primary-button" onClick={runPrediction} disabled={loadingPredict}>
            {loadingPredict ? "Analyzing..." : "Analyze"}
          </button>
        </div>

        {file ? (
          <div className="attachment-card">
            <div>
              <div className="attachment-name">{file.name}</div>
              <div className="attachment-meta">Image attached</div>
            </div>
            <div className="attachment-actions">
              <button type="button" className="mini-button" onClick={() => setShowViewer(true)}>
                View
              </button>
            </div>
          </div>
        ) : (
          <div className="attachment-empty">
            <div className="empty-kicker">Image</div>
            <div className="empty-title">No study attached</div>
            <div className="empty-copy">Attach a chest X-ray to begin analysis.</div>
          </div>
        )}

        {notice ? <div className="notice">{notice}</div> : null}
        {error ? <div className="error">{error}</div> : null}

        <div className="results-card">
          <div className="section-head">
            <h2>Findings</h2>
            <span>{results.length ? `${results.length} labels` : "Awaiting analysis"}</span>
          </div>
          <p className="section-copy">Probabilistic screening output.</p>
          <div className="results-list">
            {topResults.length ? (
              topResults.map((item) => (
                <ConfidenceBar
                  key={item.label}
                  label={item.label}
                  confidence={item.confidence}
                  detected={item.detected}
                />
              ))
            ) : (
              <div className="placeholder-copy">
                <div className="empty-kicker">Findings</div>
                <div className="empty-title">No results yet</div>
                <div className="empty-copy">Model output will appear here after analysis.</div>
              </div>
            )}
          </div>
        </div>
      </aside>

      <main className="chat-stage">
        <div className="chat-topbar">
          <div>
            <div className="eyebrow">Consultation</div>
            <h2>Patient Assistant</h2>
          </div>
        </div>

        {questionHistory.length ? (
          <div className="history-strip">
            {questionHistory.map((text) => (
              <QuestionChip
                key={text}
                text={text}
                onClick={() => {
                  setChatInput(text);
                  setActiveHistory(text);
                }}
                active={activeHistory === text}
              />
            ))}
          </div>
        ) : null}

        <div className="chat-thread">
          {chatMessages.map((message, index) => (
            <div
              key={`${message.role}-${index}`}
              className={`message ${message.role} ${index === highlightedMessageIndex ? "focus" : ""}`}
            >
              {message.content}
            </div>
          ))}
          {loadingChat ? <div className="message assistant shimmer">Thinking through your question...</div> : null}
        </div>

        <div className="composer">
          <textarea
            value={chatInput}
            onChange={(event) => setChatInput(event.target.value)}
            onKeyDown={handleInputKeyDown}
            placeholder="Ask about the report, findings, or next steps."
            rows={3}
          />
          <div className="composer-footer">
            <button type="button" className="send-button" onClick={sendChat} disabled={loadingChat}>
              {loadingChat ? "Sending..." : "Send"}
            </button>
          </div>
        </div>
      </main>

      {showViewer && previewUrl ? (
        <div className="viewer-backdrop" onClick={() => setShowViewer(false)}>
          <div className="viewer" onClick={(event) => event.stopPropagation()}>
            <div className="viewer-head">
              <div>
                <div className="attachment-name">{file?.name || "Chest X-ray"}</div>
                <div className="attachment-meta">
                  {heatmap ? "Heatmap overlay" : "Original image"}
                </div>
              </div>
              <button type="button" className="mini-button" onClick={() => setShowViewer(false)}>
                Close
              </button>
            </div>
            <div className="viewer-stage">
              <img src={previewUrl} alt="Uploaded chest X-ray" className="viewer-image" />
              {heatmap ? (
                <img
                  src={`data:image/png;base64,${heatmap}`}
                  alt="Grad-CAM overlay"
                  className="viewer-image overlay"
                />
              ) : null}
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}
