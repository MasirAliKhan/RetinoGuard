import { createFileRoute, useNavigate, Link } from "@tanstack/react-router";
import { useState } from "react";
import { Eye, Lock, Mail, ArrowRight } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { MedicalDisclaimer } from "@/components/states";

export const Route = createFileRoute("/login")({
  component: LoginPage,
});

function LoginPage() {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const navigate = useNavigate();

  const onSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    // No auth backend in scope — proceed for demo
    navigate({ to: "/dashboard" });
  };

  return (
    <div className="min-h-screen flex flex-col lg:flex-row">
      <div className="hidden lg:flex flex-1 relative overflow-hidden p-12">
        <div className="absolute inset-0" style={{
          background: "radial-gradient(600px 400px at 30% 30%, rgba(183,243,107,0.18), transparent), radial-gradient(800px 500px at 80% 80%, rgba(30,77,54,0.4), transparent)",
        }} />
        <div className="relative z-10 flex flex-col justify-between w-full">
          <div className="flex items-center gap-2">
            <div className="grid place-items-center h-10 w-10 rounded-xl bg-primary/15 ring-1 ring-primary/30">
              <Eye className="h-5 w-5 text-primary" />
            </div>
            <span className="font-semibold text-lg">Retina<span className="text-primary">AI</span></span>
          </div>
          <div className="space-y-4 max-w-md">
            <h2 className="text-4xl font-semibold leading-tight">
              Clinical-grade <span className="text-gradient-accent">decision support</span> for diabetic retinopathy.
            </h2>
            <p className="text-muted-foreground">
              Upload a fundus image, get stage classification, and consult an AI clinical assistant
              — all in one secure workspace.
            </p>
          </div>
          <MedicalDisclaimer compact />
        </div>
      </div>

      <div className="flex-1 flex items-center justify-center p-6 lg:p-12">
        <div className="w-full max-w-md space-y-6">
          <div className="lg:hidden flex items-center gap-2">
            <div className="grid place-items-center h-10 w-10 rounded-xl bg-primary/15 ring-1 ring-primary/30">
              <Eye className="h-5 w-5 text-primary" />
            </div>
            <span className="font-semibold text-lg">Retina<span className="text-primary">AI</span></span>
          </div>

          <div>
            <h1 className="text-2xl font-semibold">Welcome back</h1>
            <p className="text-sm text-muted-foreground mt-1">Sign in to access your workspace.</p>
          </div>

          <form onSubmit={onSubmit} className="glass p-6 space-y-4">
            <div className="space-y-1.5">
              <label htmlFor="email" className="text-xs uppercase tracking-wider text-muted-foreground">Email</label>
              <div className="relative">
                <Mail className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-muted-foreground" />
                <Input
                  id="email"
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="clinician@hospital.org"
                  className="pl-9 h-11 bg-white/5 border-white/10"
                />
              </div>
            </div>
            <div className="space-y-1.5">
              <label htmlFor="password" className="text-xs uppercase tracking-wider text-muted-foreground">Password</label>
              <div className="relative">
                <Lock className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-muted-foreground" />
                <Input
                  id="password"
                  type="password"
                  required
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="••••••••"
                  className="pl-9 h-11 bg-white/5 border-white/10"
                />
              </div>
            </div>
            <Button type="submit" variant="glow" className="w-full h-11">
              Sign in <ArrowRight className="h-4 w-4" />
            </Button>
            <Button type="button" variant="glass" className="w-full h-11" asChild>
              <Link to="/dashboard">Continue as guest</Link>
            </Button>
          </form>

          <MedicalDisclaimer compact />
        </div>
      </div>
    </div>
  );
}
