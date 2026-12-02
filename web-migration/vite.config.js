import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { existsSync, readFileSync } from "node:fs";

const fontLicenses = {
  "source-sans-3": "@fontsource-variable/source-sans-3",
  "material-symbols": "material-symbols",
};

export default defineConfig({
  plugins: [
    react(),
    {
      name: "font-licenses",
      generateBundle() {
        if (!existsSync(new URL("./public/fonts/material-symbols-rounded.woff2", import.meta.url))) {
          this.emitFile({
            type: "asset",
            fileName: "fonts/material-symbols-rounded.woff2",
            source: readFileSync(new URL("./node_modules/material-symbols/material-symbols-rounded.woff2", import.meta.url)),
          });
        }
        for (const [font, dependency] of Object.entries(fontLicenses)) {
          this.emitFile({
            type: "asset",
            fileName: `licenses/${font}.txt`,
            source: readFileSync(new URL(`./node_modules/${dependency}/LICENSE`, import.meta.url)),
          });
        }
      },
    },
  ],
});
