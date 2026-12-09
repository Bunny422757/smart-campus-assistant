import { Tokenizer } from "@huggingface/tokenizers";
import { env, InferenceSession, Tensor } from "onnxruntime-web/wasm";
import type { ChatRequest } from "../types/chat";
import { respond, type Evidence } from "./retrieval";

const base = new URL(`${import.meta.env.BASE_URL}synthetic/`, self.location.origin);
const asset = (name: string) => new URL(name, base).href;

async function json(name: string) {
  const response = await fetch(asset(name));
  if (!response.ok) throw new Error("Synthetic asset unavailable");
  return response.json();
}

async function initialize() {
  env.wasm.numThreads = 1;
  const [config, evidence, session] = await Promise.all([
    json("tokenizer.json"), json("index.json") as Promise<Evidence[]>,
    InferenceSession.create(asset("model.onnx"), { executionProviders: ["wasm"] }),
  ]);
  const tokenizer = new Tokenizer(config, {});
  async function embed(text: string) {
    const encoded = tokenizer.encode(text);
    // Keep the terminal [SEP] token when limiting the encoder to 256 tokens.
    const ids = encoded.ids.length > 256 ? [...encoded.ids.slice(0, 255), encoded.ids.at(-1)!] : encoded.ids;
    const shape = [1, ids.length];
    const features = {
      input_ids: new Tensor("int64", BigInt64Array.from(ids, BigInt), shape),
      attention_mask: new Tensor("int64", new BigInt64Array(ids.length).fill(1n), shape),
      token_type_ids: new Tensor("int64", new BigInt64Array(ids.length), shape),
    };
    const outputs = await session.run(features);
    const output = outputs.last_hidden_state;
    try {
      const hidden = output.data as Float32Array;
      const size = output.dims[2];
      const vector = new Float32Array(size);
      for (let i = 0; i < ids.length; i++) {
        for (let j = 0; j < size; j++) vector[j] += hidden[i * size + j];
      }
      const norm = Math.hypot(...vector) || 1;
      return vector.map(value => value / norm);
    } finally {
      output.dispose();
      for (const tensor of Object.values(features)) tensor.dispose();
    }
  }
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
