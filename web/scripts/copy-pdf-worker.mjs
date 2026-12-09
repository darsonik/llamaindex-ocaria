import { copyFileSync, existsSync, mkdirSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const scriptDir = dirname(fileURLToPath(import.meta.url));
const webRoot = resolve(scriptDir, "..");

const candidates = [
  resolve(webRoot, "node_modules/pdfjs-dist/build/pdf.worker.min.mjs"),
  resolve(webRoot, "node_modules/react-pdf/node_modules/pdfjs-dist/build/pdf.worker.min.mjs"),
];

const source = candidates.find((p) => existsSync(p));
if (!source) {
  console.warn("[copy-pdf-worker] pdf.worker.min.mjs not found; skipping.");
  process.exit(0);
}

const destDir = resolve(webRoot, "public");
mkdirSync(destDir, { recursive: true });
const dest = resolve(destDir, "pdf.worker.min.mjs");
copyFileSync(source, dest);
console.log(`[copy-pdf-worker] Copied ${source} -> ${dest}`);
