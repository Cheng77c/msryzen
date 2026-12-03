import { proxyToViewer } from "@/lib/viewer-proxy";

export const dynamic = "force-dynamic";

type Ctx = { params: Promise<{ path?: string[] }> };
const wrap = (req: Request, ctx: Ctx) =>
  ctx.params.then((p) => proxyToViewer(req, "/api/v1", p.path));

export const GET = wrap;
export const POST = wrap;
export const PUT = wrap;
export const PATCH = wrap;
export const DELETE = wrap;
