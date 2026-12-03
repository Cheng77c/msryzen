import type { Message } from "@langchain/langgraph-sdk";
import { describe, expect, it } from "vitest";

import { attachArtifactsToFollowingAssistant } from "./artifact-message-flow";

const artifactResult = {
  type: "tool",
  id: "artifact-result",
  name: "create_artifact",
  tool_call_id: "create-1",
  content: JSON.stringify({
    ok: true,
    kind: "artifact",
    data: {
      artifact_id: "artifact-1",
      version: 1,
      title: "Results",
      kind: "table",
      mime: "text/csv",
      bytes: 100,
      sha256: "abc",
      url: "/artifacts/artifact-1?version=1",
    },
  }),
} as Message;

describe("attachArtifactsToFollowingAssistant", () => {
  it("places an artifact after the assistant's closing text", () => {
    const closingReply = {
      type: "ai",
      id: "closing-reply",
      content: "表格已经整理好了。",
    } as Message;

    const presented = attachArtifactsToFollowingAssistant([
      {
        type: "ai",
        id: "tool-call",
        content: "",
        tool_calls: [{ id: "create-1", name: "create_artifact", args: {} }],
      } as Message,
      artifactResult,
      closingReply,
    ]);

    expect(presented.map(({ message }) => message.id)).toEqual([
      "tool-call",
      "closing-reply",
    ]);
    expect(presented[1].trailingArtifacts[0].title).toBe("Results");
  });

  // B14: four edits of the same report in one turn left four identical cards
  // stacked under the same reply.
  it("keeps one card per artifact, at the newest version", () => {
    const edit = (version: number, bytes: number) =>
      ({
        type: "tool",
        id: `edit-${version}`,
        name: "edit_artifact",
        tool_call_id: `edit-${version}`,
        content: JSON.stringify({
          ok: true,
          kind: "artifact",
          data: {
            artifact_id: "artifact-1",
            version,
            title: "Results",
            kind: "html",
            mime: "text/html",
            bytes,
            sha256: `sha-${version}`,
            url: `/artifacts/artifact-1?version=${version}`,
          },
        }),
      }) as Message;

    const presented = attachArtifactsToFollowingAssistant([
      artifactResult,
      edit(2, 200),
      edit(3, 300),
      {
        type: "tool",
        id: "other-result",
        name: "create_artifact",
        tool_call_id: "create-2",
        content: JSON.stringify({
          ok: true,
          kind: "artifact",
          data: {
            artifact_id: "artifact-2",
            version: 1,
            title: "Figure",
            kind: "image",
            mime: "image/png",
            bytes: 10,
            sha256: "def",
            url: "/artifacts/artifact-2?version=1",
          },
        }),
      } as Message,
      { type: "ai", id: "closing-reply", content: "报告已更新。" } as Message,
    ]);

    expect(presented.map(({ message }) => message.id)).toEqual(["closing-reply"]);
    const cards = presented[0].trailingArtifacts;
    expect(cards.map((a) => [a.artifact_id, a.version])).toEqual([
      ["artifact-1", 3],
      ["artifact-2", 1],
    ]);
  });

  // cai2019 BU: the same report registered ten times under ten ids put ten
  // identical cards under the final reply.
  it("shows a report registered again under a new id once, at its newest", () => {
    const report = (n: number, bytes: number) =>
      ({
        type: "tool",
        id: `report-${n}`,
        name: "create_artifact",
        tool_call_id: `report-${n}`,
        content: JSON.stringify({
          ok: true,
          kind: "artifact",
          data: {
            artifact_id: `report-id-${n}`,
            version: 1,
            title: "Proteomics Report",
            kind: "html",
            mime: "text/html",
            bytes,
            sha256: `sha-${n}`,
            url: `/artifacts/report-id-${n}?version=1`,
          },
        }),
      }) as Message;

    const presented = attachArtifactsToFollowingAssistant([
      report(1, 100),
      report(2, 200),
      report(3, 300),
      artifactResult,
      { type: "ai", id: "closing-reply", content: "Report attached." } as Message,
    ]);

    const cards = presented[0].trailingArtifacts;
    expect(cards.map((a) => a.artifact_id)).toEqual(["report-id-3", "artifact-1"]);
  });

  it("keeps the artifact in place until closing text exists", () => {
    const presented = attachArtifactsToFollowingAssistant([artifactResult]);

    expect(presented).toHaveLength(1);
    expect(presented[0].message.id).toBe("artifact-result");
    expect(presented[0].trailingArtifacts).toEqual([]);
  });
});
