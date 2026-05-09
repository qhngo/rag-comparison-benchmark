import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      "/api": {
        target: "http://localhost:8000",
        configure: (proxy) => {
          proxy.on("error", (_err, req) => {
            console.warn(
              `[proxy] Backend unreachable — ${req.method} ${req.url}\n` +
              "  Make sure the FastAPI server is running: uvicorn backend.main:app --reload"
            );
          });
        },
      },
    },
  },
});
