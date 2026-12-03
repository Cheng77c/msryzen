import { BACKEND_URL, backendAuthHeaders } from "@/lib/backend-url";

type Context = { params: Promise<{ path?: string[] }> };

async function proxy(req: Request, context: Context) {
  const { path = [] } = await context.params;
  const ifMatch = req.headers.get("if-match");
  try {
    const response = await fetch(
      `${BACKEND_URL}/api/model-config${path.length ? `/${path.map(encodeURIComponent).join("/")}` : ""}`,
      {
        method: req.method,
        headers: {
          ...backendAuthHeaders(),
          "Content-Type": "application/json",
          ...(ifMatch ? { "If-Match": ifMatch } : {}),
        },
        body: ["POST", "PUT"].includes(req.method) ? await req.text() : undefined,
        cache: "no-store",
      },
    );
    const etag = response.headers.get("etag");
    return new Response(response.status === 204 ? null : await response.text(), {
      status: response.status,
      headers: {
        "Content-Type": "application/json",
        "Cache-Control": "no-store",
        ...(etag ? { ETag: etag } : {}),
      },
    });
  } catch {
    return Response.json({ error: "model_service_unavailable" }, { status: 502 });
  }
}

export const GET = proxy;
export const POST = proxy;
export const PUT = proxy;
export const DELETE = proxy;
