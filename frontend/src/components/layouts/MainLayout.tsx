import { useEffect, useRef, useState } from "react";
import { Link, Outlet, useLocation, useNavigate } from "react-router-dom";
import {
  Activity,
  AlertTriangle,
  Aperture,
  BarChart3,
  Bell,
  Camera,
  ChevronDown,
  FileText,
  Film,
  Flame,
  LayoutDashboard,
  LogOut,
  Monitor,
  Moon,
  Settings as SettingsIcon,
  Square,
  Sun,
} from "lucide-react";
import { useAppStore } from "@/stores/useAppStore";
import { useCameraEvents } from "@/hooks/useCameraEvents";
import { alertService, authService } from "@/services/api";

const primaryNav = [
  { key: "dashboard", label: "Overview", icon: LayoutDashboard, path: "/" },
  { key: "live", label: "Live", icon: Monitor, path: "/live" },
  { key: "zones-lines", label: "Zones", icon: Square, path: "/zones-lines" },
  { key: "people", label: "Activity", icon: Activity, path: "/people" },
  { key: "heatmaps", label: "Heatmaps", icon: Flame, path: "/heatmaps" },
  { key: "analytics", label: "Analytics", icon: BarChart3, path: "/analytics" },
  { key: "alerts", label: "Alerts", icon: AlertTriangle, path: "/alerts" },
];

const moreNav = [
  { key: "cameras", label: "Cameras", desc: "Webcams, RTSP & health", icon: Camera, path: "/cameras" },
  { key: "reports", label: "Reports", desc: "CSV ledger exports", icon: FileText, path: "/reports" },
  { key: "video-upload", label: "Video Lab", desc: "Offline clip analysis", icon: Film, path: "/video-upload" },
  { key: "settings", label: "Settings", desc: "Hardware & privacy", icon: SettingsIcon, path: "/settings" },
];

const allNav = [...primaryNav, ...moreNav];

export default function MainLayout() {
  const location = useLocation();
  const navigate = useNavigate();
  const [moreOpen, setMoreOpen] = useState(false);
  const [profileOpen, setProfileOpen] = useState(false);
  const moreRef = useRef<HTMLDivElement>(null);
  const profileRef = useRef<HTMLDivElement>(null);

  const [theme, setTheme] = useState<"light" | "dark">(() => {
    const saved = localStorage.getItem("vt_theme_v2");
    return saved === "dark" ? "dark" : "light";
  });
  const [nowText, setNowText] = useState(() =>
    new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false })
  );
  const [activeAlerts, setActiveAlerts] = useState(0);
  const [userEmail, setUserEmail] = useState<string>("");
  const { setConnected } = useAppStore();

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("vt_theme_v2", theme);
  }, [theme]);

  useEffect(() => {
    function handleOutside(e: MouseEvent) {
      if (moreRef.current && !moreRef.current.contains(e.target as Node)) setMoreOpen(false);
      if (profileRef.current && !profileRef.current.contains(e.target as Node)) setProfileOpen(false);
    }
    document.addEventListener("mousedown", handleOutside);
    return () => document.removeEventListener("mousedown", handleOutside);
  }, []);

  const { connected } = useCameraEvents((evt) => {
    if (evt.type === "alert_created" || evt.type === "alert_resolved") {
      refreshAlerts();
    }
  });

  useEffect(() => {
    setConnected(connected);
  }, [connected, setConnected]);

  useEffect(() => {
    const t = setInterval(
      () =>
        setNowText(
          new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false })
        ),
      1000
    );
    return () => clearInterval(t);
  }, []);

  useEffect(() => {
    authService.me().then((r) => setUserEmail(r.data.email)).catch(() => {});
    refreshAlerts();
    const iv = setInterval(refreshAlerts, 10000);
    return () => clearInterval(iv);
  }, []);

  function refreshAlerts() {
    alertService.list({ status: "active" }).then((r) => setActiveAlerts(r.data.length)).catch(() => {});
  }

  function handleLogout() {
    authService.logout().catch(() => {});
    localStorage.removeItem("vt_token");
    localStorage.removeItem("vt_user");
    navigate("/login");
  }

  const activeMore = moreNav.find((n) => n.path === location.pathname);

  return (
    <div className="min-h-screen bg-bg text-text flex flex-col">
      {/* Floating Daylight Aperture Top Pill Navigation (NO left sidebar) */}
      <div className="sticky top-0 z-30 px-3 sm:px-5 lg:px-7 pt-3 pb-2 bg-bg/85 backdrop-blur-md">
        <header className="max-w-[1600px] mx-auto h-14 px-3.5 sm:px-4 rounded-2xl bg-card/95 border border-border shadow-card flex items-center justify-between gap-3">
          {/* Brand Wordmark */}
          <Link to="/" className="flex items-center gap-2.5 shrink-0 group">
            <div className="w-8 h-8 rounded-full bg-ink text-white flex items-center justify-center relative shadow-sm">
              <Aperture className="w-4 h-4" />
              <span className="w-2 h-2 rounded-full bg-primary absolute bottom-0.5 right-0.5 ring-2 ring-ink" />
            </div>
            <div className="leading-none">
              <div className="font-bold text-[15px] tracking-tight text-text">VisionTrack AI</div>
            </div>
          </Link>

          {/* Centered Segmented Route Pills */}
          <nav className="hidden xl:flex items-center gap-1 p-1 rounded-full bg-bg border border-border">
            {primaryNav.map((item) => {
              const active = location.pathname === item.path;
              return (
                <Link
                  key={item.key}
                  to={item.path}
                  className={`relative px-3.5 py-1.5 rounded-full text-[13px] transition flex items-center gap-1.5 ${
                    active
                      ? "bg-ink text-bg font-semibold shadow-sm"
                      : "text-secondary hover:text-text font-medium"
                  }`}
                >
                  {item.label}
                  {item.key === "alerts" && activeAlerts > 0 && (
                    <span
                      className={`w-1.5 h-1.5 rounded-full ${active ? "bg-primary" : "bg-danger"}`}
                    />
                  )}
                </Link>
              );
            })}

            {/* More Dropdown (or displays active secondary screen directly as a dark pill!) */}
            <div ref={moreRef} className="relative">
              <button
                type="button"
                onClick={() => setMoreOpen((o) => !o)}
                className={`px-3.5 py-1.5 rounded-full text-[13px] transition flex items-center gap-1 ${
                  activeMore
                    ? "bg-ink text-bg font-semibold shadow-sm"
                    : "text-secondary hover:text-text font-medium"
                }`}
              >
                {activeMore ? activeMore.label : "More"}
                <ChevronDown className={`w-3.5 h-3.5 transition ${moreOpen ? "rotate-180" : ""}`} />
              </button>

              {moreOpen && (
                <div className="absolute right-0 mt-2.5 w-60 p-1.5 rounded-2xl bg-card border border-border shadow-float z-50">
                  {moreNav.map((m) => {
                    const mActive = location.pathname === m.path;
                    return (
                      <Link
                        key={m.key}
                        to={m.path}
                        onClick={() => setMoreOpen(false)}
                        className={`flex items-start gap-2.5 px-3 py-2.5 rounded-xl transition ${
                          mActive ? "bg-elevated text-text" : "hover:bg-bg text-secondary hover:text-text"
                        }`}
                      >
                        <m.icon className={`w-4 h-4 mt-0.5 shrink-0 ${mActive ? "text-primary" : "text-muted"}`} />
                        <div className="min-w-0">
                          <div className={`text-[13px] leading-tight ${mActive ? "font-semibold text-text" : "font-medium"}`}>
                            {m.label}
                          </div>
                          <div className="text-[11px] text-muted mt-0.5 truncate">{m.desc}</div>
                        </div>
                      </Link>
                    );
                  })}
                </div>
              )}
            </div>
          </nav>

          {/* Compact Mobile/Tablet Route Selector */}
          <div className="xl:hidden flex-1 min-w-0 max-w-[200px]">
            <select
              value={location.pathname}
              onChange={(e) => navigate(e.target.value)}
              className="w-full px-3 py-1.5 rounded-full bg-bg border border-border text-xs font-medium text-text focus:outline-none focus:border-primary"
            >
              {allNav.map((item) => (
                <option key={item.key} value={item.path}>
                  {item.label}
                </option>
              ))}
            </select>
          </div>

          {/* Right Status Cluster */}
          <div className="flex items-center gap-2 shrink-0">
            <span
              className={`hidden sm:inline-flex items-center gap-1.5 text-[11px] font-mono font-semibold px-2.5 py-1 rounded-full border ${
                connected
                  ? "bg-success/10 text-success border-success/25"
                  : "bg-warning/10 text-warning border-warning/25"
              }`}
            >
              <span className={`w-1.5 h-1.5 rounded-full ${connected ? "bg-success animate-pulse" : "bg-warning"}`} />
              {connected ? "LOCAL OK" : "SYNCING"}
            </span>

            <span className="hidden md:inline-block font-mono text-xs text-secondary tabular-nums px-1.5">
              {nowText}
            </span>

            <button
              onClick={() => setTheme((t) => (t === "light" ? "dark" : "light"))}
              title={theme === "light" ? "Switch to dark mode" : "Switch to light mode"}
              className="p-2 rounded-full text-secondary hover:text-text hover:bg-elevated transition"
            >
              {theme === "light" ? <Moon className="w-4 h-4" /> : <Sun className="w-4 h-4" />}
            </button>

            <Link
              to="/alerts"
              className="relative p-2 rounded-full text-secondary hover:text-text hover:bg-elevated transition"
              title="Alerts"
            >
              <Bell className="w-4 h-4" />
              {activeAlerts > 0 && (
                <span className="absolute top-1 right-1 min-w-[15px] h-[15px] px-1 rounded-full bg-primary text-white text-[9px] font-mono font-bold flex items-center justify-center ring-2 ring-card">
                  {activeAlerts > 99 ? "99" : activeAlerts}
                </span>
              )}
            </Link>

            <div ref={profileRef} className="relative">
              <button
                type="button"
                onClick={() => setProfileOpen((p) => !p)}
                className="w-8 h-8 rounded-full bg-elevated border border-border flex items-center justify-center text-xs font-bold text-text hover:border-primary/50 transition"
                title={userEmail || "Account"}
              >
                {(userEmail || "A").slice(0, 1).toUpperCase()}
              </button>
              {profileOpen && (
                <div className="absolute right-0 mt-2.5 w-52 p-1.5 rounded-2xl bg-card border border-border shadow-float z-50">
                  <div className="px-3 py-2 border-b border-border mb-1">
                    <div className="text-[11px] font-mono uppercase tracking-wider text-muted">Local Node</div>
                    <div className="text-xs font-medium text-text truncate mt-0.5">{userEmail || "Administrator"}</div>
                  </div>
                  <Link
                    to="/settings"
                    onClick={() => setProfileOpen(false)}
                    className="flex items-center gap-2 px-3 py-2 rounded-xl text-xs font-medium text-secondary hover:text-text hover:bg-bg transition"
                  >
                    <SettingsIcon className="w-3.5 h-3.5" />
                    Settings &amp; Hardware
                  </Link>
                  <button
                    onClick={handleLogout}
                    className="w-full flex items-center gap-2 px-3 py-2 rounded-xl text-xs font-medium text-danger hover:bg-danger/10 transition"
                  >
                    <LogOut className="w-3.5 h-3.5" />
                    Sign out
                  </button>
                </div>
              )}
            </div>
          </div>
        </header>
      </div>

      {/* Full-Width Architectural Bento Canvas */}
      <main className="flex-1 w-full max-w-[1600px] mx-auto px-3 sm:px-5 lg:px-7 pt-2 pb-7 min-w-0">
        <Outlet />
      </main>
    </div>
  );
}
