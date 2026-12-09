import { ApiError } from "../api/apiError";
import type { ChatRequest, ChatResponse } from "../types/chat";

let worker: Worker | undefined;
const campus = import.meta.env.MODE === "pages-campus";

export function sendChatMessage({ signal, ...request }: ChatRequest & { signal?: AbortSignal }): Promise<ChatResponse> {
  return new Promise((resolve, reject) => {
    signal?.throwIfAborted();
    const active = worker ??= campus
      ? new Worker(new URL("./campus.worker.ts", import.meta.url), { type: "module" })
      : new Worker(new URL("./model.worker.ts", import.meta.url), { type: "module" });
    function finish() {
      clearTimeout(timeout);
      active.removeEventListener("message", receive);
      active.removeEventListener("error", fail);
      signal?.removeEventListener("abort", abort);
    }
    function reset() {
      finish();
      active.terminate();
      worker = undefined;
    }
    function abort() {
      reset();
      reject(signal?.reason);
    }
    function fail() {
      reset();
      reject(new ApiError("The local model could not load. Check your connection and browser support, then try again.",
        { code: "browser_model_unavailable", kind: "client" }));
    }
    function receive(event: MessageEvent<{ answer?: ChatResponse }>) {
      if (!event.data.answer) return fail();
      finish();
      resolve(event.data.answer);
    }
    const timeout = setTimeout(fail, 120_000);
    active.addEventListener("message", receive);
    active.addEventListener("error", fail);
    signal?.addEventListener("abort", abort, { once: true });
    active.postMessage(request);
  });
}

export function pdfUrl(id: string, page?: number, filename?: string) {
  if (!/^[0-9a-f]{24}$/.test(id)) return "";
  if (campus) {
    if (!filename || /[/\\]/.test(filename) || !/\.pdf$/i.test(filename)) return "";
    return `${import.meta.env.BASE_URL}campus/pdfs/${id}/${encodeURIComponent(filename)}${page ? `#page=${page}` : ""}`;
  }
  return `${import.meta.env.BASE_URL}synthetic/${id}.pdf${page ? `#page=${page}` : ""}`;
}
