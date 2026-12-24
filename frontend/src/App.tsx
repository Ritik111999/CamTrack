import { FormEvent, useEffect, useState } from "react";
import { BrowserRouter, Navigate, Route, Routes, useNavigate } from "react-router-dom";
import { Toaster, toast } from "sonner";
import { Aperture, Cpu, Lock, ShieldCheck } from "lucide-react";

import MainLayout from "@/components/layouts/MainLayout";
import Dashboard from "@/pages/Dashboard";
import LiveMonitoring from "@/pages/LiveMonitoring";
import Cameras from "@/pages/Cameras";
import ZonesLines from "@/pages/ZonesLines";
import PeopleActivity from "@/pages/PeopleActivity";
import Heatmaps from "@/pages/Heatmaps";
import Analytics from "@/pages/Analytics";
import Alerts from "@/pages/Alerts";
import Reports from "@/pages/Reports";
import Settings from "@/pages/Settings";
import VideoUpload from "@/pages/VideoUpload";
import { authService } from "@/services/api";

function AuthGuard({ children }: { children: React.ReactNode }) {
  const token = localStorage.getItem("vt_token");
  return token ? <>{children}</> : <Navigate to="/login" replace />;
}

function LoginPage() {
  const navigate = useNavigate();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [needsSetup, setNeedsSetup] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", localStorage.getItem("vt_theme_v2") === "dark" ? "dark" : "light");
    authService
      .setupStatus()
      .then((res) => setNeedsSetup(res.data.needs_setup))
      .catch(() => {});
  }, []);

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    setError("");
    if (!email || !password) {
      setError("Please enter email and password.");
      return;
    }
    setLoading(true);
    try {
      const res = needsSetup
        ? await authService.setup(email, password)
        : await authService.login(email, password);
      localStorage.setItem("vt_token", res.data.access_token);
      if (res.data.user) {
        localStorage.setItem("vt_user", JSON.stringify(res.data.user));
      }
      toast.success(needsSetup ? "Administrator account created" : "Signed in");
      navigate("/");
    } catch (err: any) {
      setError(err.response?.data?.detail || "Authentication failed");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="min-h-screen bg-bg text-text p-4 sm:p-6 lg:p-10 flex items-center justify-center">
      <div className="w-full max-w-[1280px] grid lg:grid-cols-[1.28fr_1fr] gap-6 lg:gap-10 items-center">
        {/* Left Architectural Showcase Card */}
        <div className="hidden lg:flex flex-col justify-between p-8 rounded-[28px] bg-card border border-border shadow-card min-h-[600px]">
          {/* Visual Spatial Preview Frame */}
          <div className="relative flex-1 min-h-[320px] rounded-2xl bg-stage overflow-hidden border border-border vt-grid-bg flex items-center justify-center">
            {/* Subtle architectural viewfinder grid & vermilion corner brackets */}
            <div className="absolute inset-6 border border-white/10 rounded-lg pointer-events-none" />
            <span className="absolute top-6 left-6 w-6 h-6 border-t-2 border-l-2 border-primary rounded-tl-sm" />
            <span className="absolute top-6 right-6 w-6 h-6 border-t-2 border-r-2 border-primary rounded-tr-sm" />
            <span className="absolute bottom-6 left-6 w-6 h-6 border-b-2 border-l-2 border-primary rounded-bl-sm" />
            <span className="absolute bottom-6 right-6 w-6 h-6 border-b-2 border-r-2 border-primary rounded-br-sm" />

            {/* Stylized Spatial Floor Telemetry */}
            <div className="relative flex flex-col items-center gap-4 text-center px-8">
              <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-white/10 backdrop-blur-sm border border-white/15 text-[11px] font-mono text-white/90">
                <span className="w-2 h-2 rounded-full bg-success animate-pulse" />
                ON-DEVICE INFERENCE · ZERO CLOUD
              </div>
              <div className="grid grid-cols-3 gap-3 w-full max-w-md pt-2">
                <div className="p-3 rounded-xl bg-white/5 border border-white/10 text-left">
                  <div className="text-[10px] font-mono uppercase text-white/50">Model</div>
                  <div className="text-sm font-mono font-semibold text-white mt-0.5">YOLOv8m</div>
                </div>
                <div className="p-3 rounded-xl bg-white/5 border border-white/10 text-left">
                  <div className="text-[10px] font-mono uppercase text-white/50">Tracker</div>
                  <div className="text-sm font-mono font-semibold text-white mt-0.5">ByteTrack</div>
                </div>
                <div className="p-3 rounded-xl bg-primary/15 border border-primary/40 text-left">
                  <div className="text-[10px] font-mono uppercase text-primary">Privacy</div>
                  <div className="text-sm font-mono font-semibold text-white mt-0.5">Anonymous</div>
                </div>
              </div>
            </div>
          </div>

          <div className="pt-7 space-y-3.5">
            <h2 className="text-3xl xl:text-[34px] font-bold tracking-tight leading-[1.12] text-text">
              Spatial intelligence, kept strictly on-device.
            </h2>
            <p className="text-sm text-secondary leading-relaxed max-w-xl">
              Anonymous people tracking, zone dwell analytics, and virtual line counting — running 100% locally with zero cloud uploads or biometrics.
            </p>
            <div className="flex flex-wrap items-center gap-2 pt-1">
              <span className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-bg border border-border text-xs font-medium text-text">
                <Cpu className="w-3.5 h-3.5 text-primary" />
                Apple MPS / CUDA / CPU
              </span>
              <span className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-bg border border-border text-xs font-medium text-text">
                <Lock className="w-3.5 h-3.5 text-secondary" />
                Session-Scoped Anonymous IDs
              </span>
              <span className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-bg border border-border text-xs font-medium text-text">
                <ShieldCheck className="w-3.5 h-3.5 text-success" />
                Zero Cloud Telemetry
              </span>
            </div>
          </div>
        </div>

        {/* Right Elevated Sign-In Card */}
        <div className="flex items-center justify-center">
          <div className="w-full max-w-[420px] p-8 rounded-[24px] bg-card border border-border shadow-float space-y-6">
            <div className="flex items-center gap-2.5">
              <div className="w-9 h-9 rounded-full bg-ink text-white flex items-center justify-center relative">
                <Aperture className="w-4.5 h-4.5" />
                <span className="w-2 h-2 rounded-full bg-primary absolute bottom-0.5 right-0.5 ring-2 ring-ink" />
              </div>
              <div className="font-bold text-lg tracking-tight">VisionTrack AI</div>
            </div>

            <div>
              <h1 className="text-2xl font-bold tracking-tight text-text">
                {needsSetup ? "Initialize node" : "Sign in to node"}
              </h1>
              <p className="text-xs text-secondary mt-1">
                {needsSetup
                  ? "Create your local administrator credentials."
                  : "Enter local administrator credentials to open console."}
              </p>
            </div>

            {needsSetup && (
              <div className="p-3 rounded-xl bg-success/10 border border-success/25 text-xs text-success flex items-start gap-2">
                <ShieldCheck className="w-4 h-4 shrink-0 mt-0.5" />
                <span>First-run setup: minimum 8-character password required.</span>
              </div>
            )}

            <form onSubmit={handleSubmit} className="space-y-4">
              <div>
                <label className="text-xs font-semibold text-text block mb-1.5">Email</label>
                <input
                  id="email"
                  type="email"
                  autoComplete="email"
                  required
                  placeholder="admin@visiontrack.local"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  className="w-full px-3.5 py-2.5 rounded-xl bg-bg border border-border text-sm text-text placeholder:text-muted focus:outline-none focus:border-primary focus:bg-card transition"
                />
              </div>
              <div>
                <label className="text-xs font-semibold text-text block mb-1.5">Password</label>
                <input
                  id="password"
                  type="password"
                  autoComplete={needsSetup ? "new-password" : "current-password"}
                  required
                  minLength={needsSetup ? 8 : 1}
                  placeholder={needsSetup ? "Min 8 characters" : "Enter password"}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  className="w-full px-3.5 py-2.5 rounded-xl bg-bg border border-border text-sm text-text placeholder:text-muted focus:outline-none focus:border-primary focus:bg-card transition"
                />
              </div>

              <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-bg border border-border text-[11px] font-mono text-secondary">
                <span className="w-1.5 h-1.5 rounded-full bg-success" />
                Local Node · 127.0.0.1:8000
              </div>

              {error && (
                <div className="text-xs text-danger bg-danger/10 border border-danger/25 rounded-xl px-3.5 py-2.5">
                  {error}
                </div>
              )}

              <button
                id="login"
                type="submit"
                disabled={loading}
                className="w-full px-4 py-2.5 vt-btn-primary text-sm"
              >
                {loading ? "Authenticating..." : needsSetup ? "Create Admin & Continue" : "Continue to Console"}
              </button>
            </form>

            <p className="text-[11px] text-muted text-center">
              No external accounts · Local encrypted auth
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <Toaster position="top-right" richColors />
      <Routes>
        <Route path="/login" element={<LoginPage />} />
        <Route
          element={
            <AuthGuard>
              <MainLayout />
            </AuthGuard>
          }
        >
          <Route path="/" element={<Dashboard />} />
          <Route path="live" element={<LiveMonitoring />} />
          <Route path="cameras" element={<Cameras />} />
          <Route path="zones-lines" element={<ZonesLines />} />
          <Route path="people" element={<PeopleActivity />} />
          <Route path="heatmaps" element={<Heatmaps />} />
          <Route path="analytics" element={<Analytics />} />
          <Route path="alerts" element={<Alerts />} />
          <Route path="reports" element={<Reports />} />
          <Route path="video-upload" element={<VideoUpload />} />
          <Route path="settings" element={<Settings />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}
