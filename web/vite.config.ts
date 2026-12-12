import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const results = fileURLToPath(new URL("../bench/results", import.meta.url));

export default defineConfig({
  base: process.env.BASE_PATH ?? "/",
  plugins: [react()],
  resolve: { alias: { "@results": results } },
  server: { fs: { allow: [".", results] } },
  build: { target: "es2022", chunkSizeWarningLimit: 900 },
});
