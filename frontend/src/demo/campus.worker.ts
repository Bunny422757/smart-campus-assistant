import type { loadPyodide as LoadPyodide } from "pyodide";
import type { ChatRequest, ChatResponse } from "../types/chat";
import { createEmbedder } from "./embedder";

const base = new URL(`${import.meta.env.BASE_URL}campus/`, self.location.origin);
const runtimePath = new URL(`${import.meta.env.BASE_URL}python-runtime/`, self.location.origin);
const asset = async (name: string) => {
  const response = await fetch(new URL(name, base));
  if (!response.ok) throw new Error(`Campus asset unavailable: ${name}`);
  return response.arrayBuffer();
};

async function initialize() {
  const moduleUrl = new URL("pyodide.mjs", runtimePath).href;
  const loadPython = (import(/* @vite-ignore */ moduleUrl) as Promise<{ loadPyodide: typeof LoadPyodide }>)
    .then(module => module.loadPyodide({ indexURL: runtimePath.href }));
  const [python, source, index] = await Promise.all([
    loadPython, asset("search.zip"), asset("index.pack"),
  ]);
  let vectors: Float32Array;
  const dimension = 384;
  const embeddings = new Map<string, Float32Array>();
  python.registerJsModule("browser_vectors", {
    scores(query: string, indices: { toJs(): number[] }) {
      const vector = embeddings.get(query);
      if (!vector) return [];
      return indices.toJs().map(i => {
        let score = 0;
        const offset = i * dimension;
        for (let j = 0; j < dimension; j++) score += vectors[offset + j] * vector[j];
        return Math.fround(score);
      });
    },
  });
  python.unpackArchive(source, "zip");
  python.FS.writeFile("/campus-index.json.gz", new Uint8Array(index));
  const { initialize: open, evaluate } = python.runPython("import deploy.pages_runtime as runtime\nruntime");
  const count = open("/campus-index.json.gz", import.meta.env.SCA_PAGES_LOCAL_REVIEW === "1");
  python.FS.unlink("/campus-index.json.gz");
  let dense: Promise<Awaited<ReturnType<typeof createEmbedder>>> | undefined;
  async function initializeDense() {
    const [bytes, embed] = await Promise.all([asset("vectors.f32"), createEmbedder(base)]);
    vectors = new Float32Array(bytes);
    if (vectors.length !== count * dimension) throw new Error("Campus embeddings do not match the index");
    return embed;
  }
  return async (request: ChatRequest, rankings: string) => {
    for (let step = 0; step < 24; step++) {
      const result = JSON.parse(evaluate(request.message, request.category ?? "", JSON.stringify(request.history ?? []), rankings)) as {
        answer?: ChatResponse;
        query?: string;
      };
      if (result.answer) return result;
      if (!result.query || embeddings.has(result.query)) break;
      const embed = await (dense ??= initializeDense());
      embeddings.set(result.query, await embed(result.query));
      if (embeddings.size > 128) embeddings.delete(embeddings.keys().next().value!);
    }
    throw new Error("Campus query exceeded its retrieval budget");
  };
}

let runtime: ReturnType<typeof initialize> | undefined;
self.addEventListener("message", async ({ data }: MessageEvent<ChatRequest & { rankings?: string }>) => {
  try {
    const evaluate = await (runtime ??= initialize());
    self.postMessage(await evaluate(data, import.meta.env.SCA_PAGES_LOCAL_REVIEW === "1" ? data.rankings ?? "" : ""));
  } catch (error) {
    console.error("Local campus retrieval failed", error);
    self.postMessage({ failed: true });
  }
});
