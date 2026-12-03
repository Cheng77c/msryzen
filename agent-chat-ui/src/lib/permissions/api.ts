// Global permission settings (backend api/permission_settings.py).
import { resolveBrowserApiBase } from "@/lib/backend-url";

export type OutsideRead = "allow" | "ask_per_dir";
export const OUTSIDE_READ_CHOICES: OutsideRead[] = ["allow", "ask_per_dir"];

export type PermissionSettings = { outside_read: OutsideRead; choices: OutsideRead[] };

function url(): string {
  const base = resolveBrowserApiBase() || "/api";
  return `${base}/permissions-settings`;
}

async function send(init?: RequestInit): Promise<PermissionSettings> {
  const res = await fetch(url(), { cache: "no-store", ...init });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return (await res.json()) as PermissionSettings;
}

export function fetchPermissionSettings(): Promise<PermissionSettings> {
  return send();
}

export function saveOutsideRead(value: OutsideRead): Promise<PermissionSettings> {
  return send({
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ outside_read: value }),
  });
}
