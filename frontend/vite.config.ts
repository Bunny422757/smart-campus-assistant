import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { readFileSync } from "node:fs";
import path from "path";

// https://vite.dev/config/
export default defineConfig(({ mode }) => {
  const campus = mode === "pages-campus";
  const pages = mode === "pages" || campus;
  const local = mode === "desktop";
  const publicDir = campus ? "campus-pages-public" : "pages-public";
  return {
    base: pages ? "/smart-campus-assistant/" : "/",
    ...(local && { define: { "import.meta.env.VITE_API_URL": JSON.stringify("/api"),
                            "import.meta.env.VITE_SYNTHETIC_DEMO": JSON.stringify("0") } }),
    ...(pages && {
      publicDir,
      build: { outDir: campus ? "dist-pages-campus" : "dist-pages" },
      worker: { format: "es" as const },
      define: {
        "import.meta.env.VITE_SYNTHETIC_DEMO": JSON.stringify(campus ? "0" : "1"),
        "import.meta.env.VITE_BROWSER_DEMO": JSON.stringify("1"),
        "import.meta.env.SCA_PAGES_LOCAL_REVIEW": JSON.stringify(campus && process.env.SCA_PAGES_LOCAL_REVIEW === "1" ? "1" : "0"),
      },
    }),
    plugins: [react(), tailwindcss(), (pages || local) && {
      name: "offline-font-fallback",
      transformIndexHtml: (html: string) => html.replace(/<link\b[^>]*https:\/\/fonts\.(?:googleapis|gstatic)\.com[^>]*>/g, ""),
    }, pages && {
      name: "pages-local-assets",
      generateBundle() {
        const notice = [
          "MiniLM model and vocabulary: sentence-transformers/all-MiniLM-L6-v2, Apache-2.0.",
          "Source: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/c9745ed1d9f207416be6d2e6f8de32d1f16199bf",
          "Hugging Face Tokenizers.js (Apache-2.0):",
          readFileSync(path.join(import.meta.dirname, "node_modules/@huggingface/tokenizers/LICENSE"), "utf8"),
          "ONNX Runtime Web (MIT):",
          readFileSync(path.join(import.meta.dirname, "pages-onnxruntime-LICENSE.txt"), "utf8"),
        ].join("\n\n");
        this.emitFile({ type: "asset", fileName: `${campus ? "campus" : "synthetic"}/NOTICE.txt`, source: notice });
        if (campus) {
          this.emitFile({ type: "asset", fileName: "python-runtime/LICENSE.txt",
            source: "Pyodide 314.0.8 source: https://github.com/pyodide/pyodide/tree/314.0.8\n\n"
              + readFileSync(path.join(import.meta.dirname, "pages-pyodide-LICENSE.txt"), "utf8") });
          for (const file of ["pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "pyodide-lock.json", "python_stdlib.zip"]) {
            this.emitFile({ type: "asset", fileName: `python-runtime/${file}`,
              source: readFileSync(path.join(import.meta.dirname, "node_modules/pyodide", file)) });
          }
        }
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
