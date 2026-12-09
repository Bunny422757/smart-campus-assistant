import { Tokenizer } from "@huggingface/tokenizers";
import { env, InferenceSession, Tensor } from "onnxruntime-web/wasm";

export async function createEmbedder(base: URL) {
  env.wasm.numThreads = 1;
  const [config, session] = await Promise.all([
    fetch(new URL("tokenizer.json", base)).then(response => {
      if (!response.ok) throw new Error("MiniLM tokenizer unavailable");
      return response.json();
    }),
    InferenceSession.create(new URL("model.onnx", base).href, { executionProviders: ["wasm"] }),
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
  return embed;
}
