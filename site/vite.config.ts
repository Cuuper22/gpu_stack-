import { defineConfig } from "vite";
import preact from "@preact/preset-vite";

export default defineConfig({
  base: "/gpu_stack-/",
  plugins: [preact()],
  build: {
    target: "es2022",
    outDir: "dist",
    assetsInlineLimit: 0,
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes("node_modules/preact")) return "preact";
          if (id.includes("src/wasm/pkg")) return "wasm-glue";
          if (id.includes("src/widgets/explain/explain-visuals")) return "explain-visuals";
          if (id.includes("src/widgets/figures")) return "story-figures";
          if (id.includes("src/widgets/heatwave")) return "heatwave-widget";
        },
      },
    },
  },
  test: {
    environment: "node",
    include: ["tests/**/*.test.ts"],
  },
});
