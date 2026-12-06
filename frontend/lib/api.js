const API_BASE = process.env.NEXT_PUBLIC_API_BASE_URL || "/api";

async function parseJsonOrThrow(response) {
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const message =
      data?.detail || `Request failed with status ${response.status}`;
    throw new Error(message);
  }
  return data;
}

export async function checkHealth() {
  const response = await fetch(`${API_BASE}/health`);
  return parseJsonOrThrow(response);
}

export async function uploadPdf(file) {
  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch(`${API_BASE}/upload`, {
    method: "POST",
    body: formData,
  });
  return parseJsonOrThrow(response);
}

export async function askQuestion(question, language = "auto") {
  const response = await fetch(`${API_BASE}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, language }),
  });
  return parseJsonOrThrow(response);
}
