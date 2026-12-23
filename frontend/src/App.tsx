import { FormEvent, useEffect, useState } from "react";
import { BrowserRouter, Navigate, Route, Routes, useNavigate } from "react-router-dom";
import { Toaster, toast } from "sonner";
import { Cpu, Lock, ScanEye, ShieldCheck } from "lucide-react";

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
    <div className="min-h-screen bg-bg text-text grid lg:grid-cols-[1.15fr_1fr]">
      {/* Left Architectural Showcase */}
      <div className="hidden lg:flex flex-col justify-between p-12 border-r border-border vt-grid-bg relative overflow-hidden">
        <div className="absolute -bottom-32 -left-32 w-96 h-96 rounded-full bg-primary/10 blur-3xl pointer-events-none" />
        <div className="flex items-center gap-3 relative">
          <div className="w-10 h-10 rounded-xl bg-primary/15 border border-primary/40 flex items-center justify-center text-primary">
            <ScanEye className="w-5 h-5" />
          </div>
          <div>
            <div className="font-semibold text-base tracking-tight">VisionTrack AI</div>
            <div className="text-[11px] font-mono uppercase tracking-widest text-primary">Spatial Intelligence Console</div>
          </div>
        </div>

        <div className="max-w-lg space-y-5 relative">
          <h2 className="text-4xl font-semibold tracking-tight leading-[1.12]">
            Private, on-device spatial video analytics.
          </h2>
          <p className="text-sm text-secondary leading-relaxed">
            Real-time anonymous tracking, zone dwell monitoring, motion intelligence, and line crossing — running 100% locally with zero cloud uploads or biometrics.
          </p>
          <div className="grid grid-cols-2 gap-3 pt-2">
            <div className="p-3.5 rounded-xl bg-card/80 border border-border">
              <Cpu className="w-4 h-4 text-primary mb-2" />
              <div className="text-xs font-medium">Local Acceleration</div>
              <div className="text-[11px] text-muted mt-0.5">Apple MPS / CUDA / CPU fallback</div>
            </div>
            <div className="p-3.5 rounded-xl bg-card/80 border border-border">
              <Lock className="w-4 h-4 text-warning mb-2" />
              <div className="text-xs font-medium">Privacy First</div>
              <div className="text-[11px] text-muted mt-0.5">Session-scoped IDs, optional blur</div>
            </div>
          </div>
        </div>

        <div className="text-[11px] font-mono text-muted relative">
          LOCAL NODE · ZERO EXTERNAL TELEMETRY
        </div>
      </div>

      {/* Right Sign-In Column */}
      <div className="flex items-center justify-center p-6 lg:p-12">
        <div className="w-full max-w-sm space-y-6">
          <div className="lg:hidden flex items-center gap-3 mb-2">
            <div className="w-9 h-9 rounded-xl bg-primary/15 border border-primary/40 flex items-center justify-center text-primary">
              <ScanEye className="w-5 h-5" />
            </div>
            <div className="font-semibold text-base">VisionTrack AI</div>
          </div>

          <div>
            <h1 className="text-2xl font-semibold tracking-tight">
              {needsSetup ? "Initialize node" : "Sign in"}
            </h1>
            <p className="text-xs text-secondary mt-1">
              {needsSetup
                ? "Create your local administrator credentials."
                : "Enter your console credentials to continue."}
            </p>
          </div>

          {needsSetup && (
            <div className="p-3 rounded-xl bg-primary/10 border border-primary/30 text-xs text-teal-300 flex items-start gap-2">
              <ShieldCheck className="w-4 h-4 shrink-0 mt-0.5 text-primary" />
              <span>First-run setup: minimum 8-character password required.</span>
            </div>
          )}

          <form onSubmit={handleSubmit} className="space-y-4">
            <div>
              <label className="text-[11px] font-mono uppercase tracking-wider text-secondary block mb-1.5">
                Email
              </label>
              <input
                id="email"
                type="email"
                autoComplete="email"
                required
                placeholder="admin@visiontrack.local"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                className="w-full px-3.5 py-2.5 rounded-xl bg-card border border-border text-sm text-text placeholder:text-muted focus:outline-none focus:border-primary transition"
              />
            </div>
            <div>
              <label className="text-[11px] font-mono uppercase tracking-wider text-secondary block mb-1.5">
                Password
              </label>
              <input
                id="password"
                type="password"
                autoComplete={needsSetup ? "new-password" : "current-password"}
                required
                minLength={needsSetup ? 8 : 1}
                placeholder={needsSetup ? "Min 8 characters" : "Enter password"}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                className="w-full px-3.5 py-2.5 rounded-xl bg-card border border-border text-sm text-text placeholder:text-muted focus:outline-none focus:border-primary transition"
              />
            </div>
            {error && (
              <div className="text-xs text-rose-400 bg-danger/10 border border-danger/30 rounded-xl px-3.5 py-2.5">
                {error}
              </div>
            )}
            <button
              id="login"
              type="submit"
              disabled={loading}
              className="w-full px-4 py-2.5 bg-primary text-zinc-950 font-semibold text-sm rounded-xl hover:bg-teal-400 disabled:opacity-50 transition"
            >
              {loading ? "Authenticating..." : needsSetup ? "Create Admin & Continue" : "Continue to Console"}
            </button>
          </form>

          <p className="text-[11px] text-muted text-center">
            All inference runs locally on this machine.
          </p>
        </div>
      </div>
    </div>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <Toaster position="top-right" theme="dark" richColors />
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
