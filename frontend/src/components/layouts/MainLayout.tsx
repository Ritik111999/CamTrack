import { useEffect, useState } from "react";
import { Link, Outlet, useLocation, useNavigate } from "react-router-dom";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Bell,
  Camera,
  ChevronLeft,
  ChevronRight,
  FileText,
  Film,
  Flame,
  LayoutDashboard,
  LogOut,
  Monitor,
  Moon,
  ScanEye,
  Settings as SettingsIcon,
  Square,
  Sun,
} from "lucide-react";
import { useAppStore } from "@/stores/useAppStore";
import { useCameraEvents } from "@/hooks/useCameraEvents";
import { alertService, authService } from "@/services/api";

const navGroups = [
  {
    title: "Monitor",
    items: [
      { key: "dashboard", label: "Overview", icon: LayoutDashboard, path: "/" },
      { key: "live", label: "Live Console", icon: Monitor, path: "/live" },
      { key: "zones-lines", label: "Zones & Lines", icon: Square, path: "/zones-lines" },
    ],
  },
  {
    title: "Analyze",
    items: [
      { key: "people", label: "Activity Log", icon: Activity, path: "/people" },
      { key: "heatmaps", label: "Heatmaps", icon: Flame, path: "/heatmaps" },
      { key: "analytics", label: "Analytics", icon: BarChart3, path: "/analytics" },
      { key: "reports", label: "Reports", icon: FileText, path: "/reports" },
    ],
  },
  {
    title: "System",
    items: [
      { key: "cameras", label: "Cameras", icon: Camera, path: "/cameras" },
      { key: "alerts", label: "Alerts", icon: AlertTriangle, path: "/alerts" },
      { key: "video-upload", label: "Video Lab", icon: Film, path: "/video-upload" },
      { key: "settings", label: "Settings", icon: SettingsIcon, path: "/settings" },
    ],
  },
];

const allNav = navGroups.flatMap((g) => g.items);

export default function MainLayout() {
  const location = useLocation();
  const navigate = useNavigate();
  const [collapsed, setCollapsed] = useState(true);
  const [theme, setTheme] = useState<"dark" | "light">(() => {
    const saved = localStorage.getItem("vt_theme");
    return saved === "light" ? "light" : "dark";
  });
  const [nowText, setNowText] = useState(() =>
    new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false })
  );
  const [dateText] = useState(() =>
    new Date().toLocaleDateString([], { weekday: "short", day: "2-digit", month: "short" })
  );
  const [activeAlerts, setActiveAlerts] = useState(0);
  const [userEmail, setUserEmail] = useState<string>("");
  const { setConnected } = useAppStore();

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("vt_theme", theme);
  }, [theme]);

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

  const currentItem = allNav.find((n) => n.path === location.pathname) || allNav[0];

  function handleLogout() {
    authService.logout().catch(() => {});
    localStorage.removeItem("vt_token");
    localStorage.removeItem("vt_user");
    navigate("/login");
  }

  return (
    <div className="flex min-h-screen bg-bg text-text">
      {/* Slim Grouped Command Rail */}
      <aside
        className={`fixed left-0 top-0 h-full border-r border-border bg-sidebar z-30 flex flex-col transition-all duration-200 ${
          collapsed ? "w-[64px]" : "w-[224px]"
        }`}
      >
        {/* Brand */}
        <div className="h-14 px-3 flex items-center gap-2.5 border-b border-border shrink-0">
          <Link
            to="/"
            className="w-9 h-9 rounded-xl bg-primary/15 border border-primary/40 flex items-center justify-center text-primary shrink-0"
          >
            <ScanEye className="w-4.5 h-4.5" />
          </Link>
          {!collapsed && (
            <div className="leading-none overflow-hidden">
              <div className="font-semibold text-sm tracking-tight text-text truncate">VisionTrack</div>
              <div className="text-[10px] font-mono uppercase tracking-widest text-primary mt-1">Optics · AI</div>
            </div>
          )}
        </div>

        {/* Grouped Navigation */}
        <nav className="flex-1 overflow-y-auto py-3 px-2 space-y-4">
          {navGroups.map((group) => (
            <div key={group.title} className="space-y-0.5">
              {!collapsed && (
                <div className="px-2.5 pb-1 text-[10px] font-mono uppercase tracking-widest text-muted">
                  {group.title}
                </div>
              )}
              {group.items.map((item) => {
                const active = location.pathname === item.path;
                return (
                  <Link
                    key={item.key}
                    to={item.path}
                    title={collapsed ? item.label : undefined}
                    className={`relative flex items-center gap-2.5 rounded-lg text-[13px] transition ${
                      collapsed ? "justify-center p-2.5" : "px-2.5 py-2"
                    } ${
                      active
                        ? "bg-elevated text-text font-medium"
                        : "text-secondary hover:text-text hover:bg-elevated/60"
                    }`}
                  >
                    {active && (
                      <span className="absolute left-0 top-1.5 bottom-1.5 w-[3px] rounded-r-full bg-primary" />
                    )}
                    <item.icon className={`w-4 h-4 shrink-0 ${active ? "text-primary" : ""}`} />
                    {!collapsed && <span className="truncate">{item.label}</span>}
                    {item.key === "alerts" && activeAlerts > 0 && (
                      <span
                        className={`${
                          collapsed
                            ? "absolute top-1.5 right-1.5 w-2 h-2 rounded-full bg-danger"
                            : "ml-auto px-1.5 py-0.5 text-[10px] font-mono font-semibold rounded-md bg-danger/15 text-rose-400"
                        }`}
                      >
                        {collapsed ? "" : activeAlerts}
                      </span>
                    )}
                  </Link>
                );
              })}
            </div>
          ))}
        </nav>

        {/* Bottom Controls */}
        <div className="p-2 border-t border-border space-y-1 shrink-0">
          <button
            onClick={() => setCollapsed((c) => !c)}
            title={collapsed ? "Expand rail" : "Collapse rail"}
            className={`flex items-center gap-2.5 w-full rounded-lg text-secondary hover:text-text hover:bg-elevated/70 text-xs transition ${
              collapsed ? "justify-center p-2" : "px-2.5 py-2"
            }`}
          >
            {collapsed ? <ChevronRight className="w-4 h-4" /> : <ChevronLeft className="w-4 h-4" />}
            {!collapsed && <span>Collapse</span>}
          </button>
          <button
            onClick={handleLogout}
            title="Sign out"
            className={`flex items-center gap-2.5 w-full rounded-lg text-secondary hover:text-rose-400 hover:bg-danger/10 text-xs transition ${
              collapsed ? "justify-center p-2" : "px-2.5 py-2"
            }`}
          >
            <LogOut className="w-4 h-4 shrink-0" />
            {!collapsed && <span>Sign out</span>}
          </button>
        </div>
      </aside>

      {/* Main Content Shell */}
      <div
        className={`flex-1 flex flex-col min-w-0 transition-all duration-200 ${
          collapsed ? "pl-[64px]" : "pl-[224px]"
        }`}
      >
        {/* Minimal Floating Top Command Strip */}
        <header className="h-14 border-b border-border flex items-center justify-between px-4 lg:px-6 bg-sidebar/85 backdrop-blur-md sticky top-0 z-20 gap-3">
          <div className="flex items-center gap-4 min-w-0">
            <div className="flex items-center gap-2 min-w-0">
              <currentItem.icon className="w-4 h-4 text-primary shrink-0" />
              <h1 className="font-semibold text-sm tracking-tight truncate" id="page-title">
                {currentItem.label}
              </h1>
            </div>

            {/* Quick Workspace Jump Pills */}
            <div className="hidden lg:flex items-center gap-1 p-0.5 rounded-lg bg-bg border border-border">
              {[
                { label: "Overview", path: "/" },
                { label: "Live", path: "/live" },
                { label: "Cameras", path: "/cameras" },
                { label: "Zones", path: "/zones-lines" },
              ].map((t) => {
                const active = location.pathname === t.path;
                return (
                  <Link
                    key={t.path}
                    to={t.path}
                    className={`px-2.5 py-1 rounded-md text-xs font-medium transition ${
                      active
                        ? "bg-elevated text-text shadow-sm"
                        : "text-secondary hover:text-text"
                    }`}
                  >
                    {t.label}
                  </Link>
                );
              })}
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <span
              className={`hidden sm:inline-flex items-center gap-1.5 text-[11px] font-mono px-2.5 py-1 rounded-full border ${
                connected
                  ? "bg-primary/10 text-teal-400 border-primary/30"
                  : "bg-warning/10 text-amber-400 border-warning/30"
              }`}
            >
              <span className={`w-1.5 h-1.5 rounded-full ${connected ? "bg-teal-400 animate-pulse" : "bg-amber-400"}`} />
              {connected ? "STREAM OK" : "SYNCING"}
            </span>

            <div className="hidden md:flex items-center gap-2 text-[11px] font-mono text-secondary px-2.5 py-1 rounded-lg bg-bg border border-border tabular-nums">
              <span className="text-muted">{dateText}</span>
              <span className="text-text font-medium">{nowText}</span>
            </div>

            <button
              onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
              title="Switch theme"
              className="p-2 rounded-lg border border-border bg-bg text-secondary hover:text-text hover:bg-elevated transition"
            >
              {theme === "dark" ? <Sun className="w-3.5 h-3.5" /> : <Moon className="w-3.5 h-3.5" />}
            </button>

            <Link
              to="/alerts"
              className="relative p-2 rounded-lg border border-border bg-bg text-secondary hover:text-text hover:bg-elevated transition"
              title="Alerts"
            >
              <Bell className="w-3.5 h-3.5" />
              {activeAlerts > 0 && (
                <span className="absolute top-1.5 right-1.5 w-1.5 h-1.5 rounded-full bg-danger" />
              )}
            </Link>

            <div
              className="w-8 h-8 rounded-lg bg-primary/15 border border-primary/40 flex items-center justify-center text-xs font-mono font-semibold text-primary"
              title={userEmail || "Admin"}
            >
              {(userEmail || "A").slice(0, 1).toUpperCase()}
            </div>
          </div>
        </header>

        {/* Full-Width Fluid Canvas */}
        <main className="flex-1 p-4 lg:p-5 w-full min-w-0">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
