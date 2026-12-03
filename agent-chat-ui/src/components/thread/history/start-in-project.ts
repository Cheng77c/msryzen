import { apiError } from "@/lib/api-error";
import { v4 as uuidv4 } from "uuid";

import { registerThread } from "../shell/useRegisteredThreadId";
import { rememberWorkspace } from "../workspace-gate";

/**
 * 「在此项目中新建对话」/「添加项目」：先铸好线程并设上工作区，成功后才切过去。
 * 这样新对话一打开就带着项目，不必在页面之间传递「待套用的工作区」；
 * 设置失败（文件夹已不存在、不可访问）时抛出后端给的原因，由调用方提示，不切换对话。
 */
export async function startChatInProject(path: string): Promise<string> {
  const id = uuidv4();
  await registerThread(id);
  const res = await fetch(`/api/threads/${encodeURIComponent(id)}/workspace`, {
    method: "PUT",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ path }),
  });
  if (!res.ok) {
    const body = (await res.json().catch(() => ({}))) as { error?: string };
    throw new Error(apiError(body, `HTTP ${res.status}`));
  }
  rememberWorkspace(path);
  return id;
}
