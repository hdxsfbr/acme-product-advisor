export const API_URL = process.env.API_URL || process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";
export async function api<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`${API_URL}${path}`, { ...options, headers: { "Content-Type": "application/json", ...options?.headers }, cache: "no-store" });
  if (!response.ok) throw new Error(await response.text());
  return response.json();
}

export type Citation = { title: string; url: string };
export type StreamCallbacks = {
  onMeta?: (meta: { conversation_id: string; citations: Citation[] }) => void;
  onToken?: (text: string) => void;
};

// Streams the SSE chat endpoint, dispatching `meta`/`token` events to callbacks.
// Resolves once the stream ends. Throws on non-2xx so the caller can fall back.
export async function streamChat(body: { conversation_id: string | null; message: string }, cb: StreamCallbacks): Promise<void> {
  const response = await fetch(`${API_URL}/api/chat/stream`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), cache: "no-store" });
  if (!response.ok || !response.body) throw new Error(await response.text());
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let sep: number;
    while ((sep = buffer.indexOf("\n\n")) !== -1) {
      const frame = buffer.slice(0, sep);
      buffer = buffer.slice(sep + 2);
      let event = "message";
      let data = "";
      for (const line of frame.split("\n")) {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) data += line.slice(5).trim();
      }
      if (!data) continue;
      const parsed = JSON.parse(data);
      if (event === "meta") cb.onMeta?.(parsed);
      else if (event === "token") cb.onToken?.(parsed.text);
    }
  }
}
