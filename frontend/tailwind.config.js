/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        bg: "var(--vt-bg)",
        sidebar: "var(--vt-surface)",
        card: "var(--vt-card)",
        elevated: "var(--vt-elevated)",
        border: "var(--vt-border)",
        primary: "var(--vt-primary)",
        success: "var(--vt-success)",
        warning: "var(--vt-warning)",
        danger: "var(--vt-danger)",
        text: "var(--vt-text)",
        secondary: "var(--vt-secondary)",
        muted: "var(--vt-muted)",
      },
      fontFamily: {
        sans: ['"Plus Jakarta Sans"', "ui-sans-serif", "system-ui", "-apple-system", "sans-serif"],
        mono: ['"JetBrains Mono"', "ui-monospace", "SFMono-Regular", "monospace"],
      },
      borderRadius: {
        card: "0.875rem",
      },
    },
  },
  plugins: [],
};
