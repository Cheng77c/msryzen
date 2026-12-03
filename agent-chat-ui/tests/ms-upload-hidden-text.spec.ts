import { expect, test } from "@playwright/test";
import type { Message } from "@langchain/langgraph-sdk";

import { getContentString } from "../src/components/thread/utils";
import { isHiddenMessage } from "../src/lib/message-visibility";

const UPLOAD_PROMPT_BLOCK =
  "Uploaded mass spectrometry file available on the server.\nFilename: GC-qMS_01.CDF\nPath: /home/topdown_agent/dataset/GC-qMS_01.CDF\nUse this path only if it is the file the user is referring to.";

test("getContentString joins text blocks without legacy prefix filtering", () => {
  const content = [
    { type: "text", text: UPLOAD_PROMPT_BLOCK },
    { type: "text", text: "Please convert to mzML" },
  ] as const;
  expect(getContentString(content as never)).toBe(
    `${UPLOAD_PROMPT_BLOCK} Please convert to mzML`,
  );
});

test("isHiddenMessage hides skill_invocation and keeps ordinary human uploads visible", () => {
  const hidden = {
    type: "human",
    id: "skill-1",
    content: "# Skill body",
    additional_kwargs: { skill_invocation: "toppic" },
  } as unknown as Message;
  const uploadMsg = {
    type: "human",
    id: "u-1",
    content: [{ type: "text", text: UPLOAD_PROMPT_BLOCK }],
    additional_kwargs: {
      upload_refs: [{ filename: "GC-qMS_01.CDF", rel_path: "/home/topdown_agent/dataset/GC-qMS_01.CDF" }],
      display_text: "",
    },
  } as unknown as Message;

  expect(isHiddenMessage(hidden)).toBe(true);
  expect(isHiddenMessage(uploadMsg)).toBe(false);
});
