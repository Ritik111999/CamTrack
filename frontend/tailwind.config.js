/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        bg: "rgb(var(--vt-bg-rgb) / <alpha-value>)",
        sidebar: "rgb(var(--vt-surface-rgb) / <alpha-value>)",
        card: "rgb(var(--vt-card-rgb) / <alpha-value>)",
        elevated: "rgb(var(--vt-elevated-rgb) / <alpha-value>)",
        border: "rgb(var(--vt-border-rgb) / <alpha-value>)",
        stage: "rgb(var(--vt-stage-rgb) / <alpha-value>)",
        ink: "rgb(var(--vt-ink-rgb) / <alpha-value>)",
        primary: "rgb(var(--vt-primary-rgb) / <alpha-value>)",
        "primary-hover": "rgb(var(--vt-primary-hover-rgb) / <alpha-value>)",
        success: "rgb(var(--vt-success-rgb) / <alpha-value>)",
        warning: "rgb(var(--vt-warning-rgb) / <alpha-value>)",
        danger: "rgb(var(--vt-danger-rgb) / <alpha-value>)",
        text: "rgb(var(--vt-text-rgb) / <alpha-value>)",
        secondary: "rgb(var(--vt-secondary-rgb) / <alpha-value>)",
        muted: "rgb(var(--vt-muted-rgb) / <alpha-value>)",
      },
      fontFamily: {
        sans: ['"Plus Jakarta Sans"', "ui-sans-serif", "system-ui", "-apple-system", "sans-serif"],
        mono: ['"JetBrains Mono"', "ui-monospace", "SFMono-Regular", "monospace"],
      },
      borderRadius: {
        card: "1.125rem",
      },
      boxShadow: {
        card: "0 1px 2px rgba(23, 22, 20, 0.03), 0 6px 20px rgba(23, 22, 20, 0.035)",
        float: "0 4px 18px rgba(23, 22, 20, 0.06), 0 1px 3px rgba(23, 22, 20, 0.04)",
        vermilion: "0 4px 14px rgba(232, 76, 30, 0.24)",
      },
    },
  },
  plugins: [],
};
