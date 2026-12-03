import { Client } from "@langchain/langgraph-sdk";

import { resolveSdkApiUrl } from "@/lib/backend-url";

export function createClient(
  apiUrl: string,
  apiKey: string | undefined,
  authScheme: string | undefined,
) {
  return new Client({
    apiKey,
    apiUrl: resolveSdkApiUrl(apiUrl).replace(/\/$/, ""),
    ...(authScheme && {
      defaultHeaders: {
        "X-Auth-Scheme": authScheme,
      },
    }),
  });
}
