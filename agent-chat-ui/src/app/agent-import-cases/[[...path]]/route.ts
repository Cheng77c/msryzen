import { proxyToViewer } from "@/lib/viewer-proxy";

export const dynamic = "force-dynamic";

type Ctx = { params: Promise<{ path?: string[] }> };
export const GET = (req: Request, ctx: Ctx) =>
  ctx.params.then((p) => proxyToViewer(req, "/agent-import-cases", p.path));
