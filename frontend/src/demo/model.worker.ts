import type { ChatRequest } from "../types/chat";
import { createEmbedder } from "./embedder";
import { respond, type Evidence } from "./retrieval";

const base = new URL(`${import.meta.env.BASE_URL}synthetic/`, self.location.origin);
const asset = (name: string) => new URL(name, base).href;

async function json(name: string) {
  const response = await fetch(asset(name));
  if (!response.ok) throw new Error("Synthetic asset unavailable");
  return response.json();
}

async function initialize() {
  const [evidence, embed] = await Promise.all([json("index.json") as Promise<Evidence[]>, createEmbedder(base)]);
  return { evidence, embed };
}

let runtime: ReturnType<typeof initialize> | undefined;
self.addEventListener("message", async ({ data }: MessageEvent<ChatRequest>) => {
  try {
    const { evidence, embed } = await (runtime ??= initialize());
    self.postMessage({ answer: await respond(data, evidence, embed) });
  } catch (error) {
    console.error("Local synthetic retrieval failed", error);
    self.postMessage({ failed: true });
  }
});
