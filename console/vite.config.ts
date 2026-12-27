import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

/* In dev the service is cross-origin, so this proxy keeps the browser on one
   origin and the admin token off a preflight. */
export default defineConfig({
  plugins: [react()],
  // served by the service at /console/
  base: "/console/",
  server: {
    proxy: {
      "/api": {
        target: process.env.VITE_PROMYTHIUM_API ?? "http://127.0.0.1:8000",
        changeOrigin: true,
      },
    },
  },
});
