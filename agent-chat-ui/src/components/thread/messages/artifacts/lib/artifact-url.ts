import { resolveSdkApiUrl } from "@/lib/backend-url";

export function resolveArtifactUrl(url: string): string {
  if (/^https?:\/\//i.test(url)) return url;

  const apiBase = resolveSdkApiUrl();

  return apiBase ? `${apiBase}${url.startsWith("/") ? url : `/${url}`}` : url;
}
