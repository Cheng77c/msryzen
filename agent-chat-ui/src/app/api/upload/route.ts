/**
 * Upload proxy: forwards POST /api/upload (multipart, optional chunked)
 * to the Python backend /uploads. Backend handles all filesystem
 * concerns — this route is stateless plumbing.
 */
import { NextRequest, NextResponse } from "next/server";

import { BACKEND_URL, backendAuthHeaders } from "@/lib/backend-url";

const BACKEND = BACKEND_URL;

export const runtime = "nodejs";
export const maxDuration = 300; // allow long chunked uploads
const DEMO_REQUEST_LIMIT = 6 * 1024 * 1024; // 5 MiB chunk plus multipart fields

function requestTooLarge() {
  return NextResponse.json({ error: "The request exceeds the chunk limit." }, { status: 413 });
}

export async function POST(req: NextRequest) {
  try {
    const mode = await fetch(`${BACKEND}/demo-presets`, { headers: backendAuthHeaders(), cache: "no-store" });
    if (!mode.ok) throw new Error("Unable to determine deployment mode");
    const demo = mode.headers.get("x-studio-demo") !== "0";
    let body: FormData | ArrayBuffer;
    const headers: Record<string, string> = { ...backendAuthHeaders() };
    if (demo) {
      const length = req.headers.get("content-length");
      if (length !== null && (!/^\d+$/.test(length) || !Number.isSafeInteger(Number(length)))) {
        return NextResponse.json({ error: "Invalid Content-Length" }, { status: 400 });
      }
      if (length !== null && Number(length) > DEMO_REQUEST_LIMIT) return requestTooLarge();
      const parts: Uint8Array[] = [];
      let size = 0;
      const reader = req.body?.getReader();
      if (reader) {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          size += value.byteLength;
          if (size > DEMO_REQUEST_LIMIT) {
            void reader.cancel().catch(() => {});
            return requestTooLarge();
          }
          parts.push(value);
        }
      }
      const bytes = new Uint8Array(size);
      let offset = 0;
      for (const part of parts) {
        bytes.set(part, offset);
        offset += part.byteLength;
      }
      body = bytes.buffer;
      const contentType = req.headers.get("content-type");
      if (contentType) headers["content-type"] = contentType;
    } else {
      body = await req.formData();
    }
    const upstream = await fetch(`${BACKEND}/uploads${req.nextUrl.search}`, {
      headers,
      method: "POST",
      body,
    });
    const text = await upstream.text();
    return new NextResponse(text, {
      status: upstream.status,
      headers: {
        "content-type":
          upstream.headers.get("content-type") ?? "application/json",
      },
    });
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return NextResponse.json({ error: msg }, { status: 502 });
  }
}

export async function DELETE(req: NextRequest) {
  try {
    const upstream = await fetch(`${BACKEND}/uploads${req.nextUrl.search}`, {
      headers: backendAuthHeaders(), method: "DELETE",
    });
    return new NextResponse(await upstream.text(), {
      status: upstream.status,
      headers: { "content-type": upstream.headers.get("content-type") ?? "application/json" },
    });
  } catch (err) {
    return NextResponse.json({ error: err instanceof Error ? err.message : String(err) }, { status: 502 });
  }
}
