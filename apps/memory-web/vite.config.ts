import { stylexVite } from "@base-design-system/react/vite";
import react from "@vitejs/plugin-react";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";

import { memoryMockPlugin } from "./mock/plugin.ts";

const rootDir = path.dirname(fileURLToPath(import.meta.url));

export default defineConfig({
  plugins: [memoryMockPlugin(), stylexVite(rootDir, { externalPackages: ["@base-design-system/react"] }), react()],
});
