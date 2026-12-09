import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { readFileSync } from "node:fs";
import path from "path";

// https://vite.dev/config/
export default defineConfig(({ mode }) => {
  const pages = mode === "pages";
  return {
    base: pages ? "/smart-campus-assistant/" : "/",
    ...(pages && {
      publicDir: "pages-public",
      build: { outDir: "dist-pages" },
      worker: { format: "es" as const },
      define: {
        "import.meta.env.VITE_SYNTHETIC_DEMO": JSON.stringify("1"),
        "import.meta.env.VITE_BROWSER_DEMO": JSON.stringify("1"),
      },
    }),
    plugins: [react(), tailwindcss(), pages && {
      name: "pages-local-assets",
      transformIndexHtml: (html: string) => html.replace(/<link\b[^>]*https:\/\/fonts\.(?:googleapis|gstatic)\.com[^>]*>/g, ""),
      generateBundle() {
        const notice = [
          "MiniLM model and vocabulary: sentence-transformers/all-MiniLM-L6-v2, Apache-2.0.",
          "Source: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/c9745ed1d9f207416be6d2e6f8de32d1f16199bf",
          "Hugging Face Tokenizers.js (Apache-2.0):",
          readFileSync(path.join(import.meta.dirname, "node_modules/@huggingface/tokenizers/LICENSE"), "utf8"),
          "ONNX Runtime Web (MIT):",
          readFileSync(path.join(import.meta.dirname, "pages-onnxruntime-LICENSE.txt"), "utf8"),
        ].join("\n\n");
        this.emitFile({ type: "asset", fileName: "synthetic/NOTICE.txt", source: notice });
      },
    }],
    resolve: {
      alias: {
        ...(pages && { "@/services/chatService": path.resolve(import.meta.dirname, "./src/demo/chatService.ts") }),
        "@": path.resolve(import.meta.dirname, "./src"),
      },
    },
    server: {
      port: 5173,
      proxy: {
        "/api": {
          target: process.env.SCA_DEV_API_TARGET || "http://127.0.0.1:8000",
          changeOrigin: true,
          rewrite: (p) => p.replace(/^\/api/, ""),
        },
      },
    },
  };
});
