import apiClient from "../api/axios";
import type { ChatRequest, ChatResponse } from "../types/chat";

/**
 * Send a chat message to the backend.
 *
 * The backend validates message, category, section, and semester fields.
 */
export async function sendChatMessage(
  { signal, ...request }: ChatRequest & { signal?: AbortSignal },
): Promise<ChatResponse> {
  // Exceed the backend's configured 60-second provider timeout so the client
  // does not abandon a request while the provider is still within its limit.
  // This is not a guarantee of server-side cancellation or idempotency.
  const { data } = await apiClient.post<ChatResponse>("/chat", request, { timeout: 75_000, signal });
  return data;
}

export function pdfUrl(documentId: string, page?: number, _filename?: string) {
  const base = (apiClient.defaults.baseURL ?? "").replace(/\/$/, "");
  return `${base}/documents/${encodeURIComponent(documentId)}/pdf${page ? `#page=${page}` : ""}`;
}
