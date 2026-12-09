import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./src/**/*.{js,ts,jsx,tsx,mdx}"],
  theme: {
    extend: {
      colors: {
        studio: {
          bg: "#090D16",
          panel: "#111827",
          border: "#1F2937",
          gold: "#D4A853",
        },
      },
    },
  },
  plugins: [],
};

export default config;

