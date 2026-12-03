import { expect, test } from "@playwright/test";
import {
  applyPendingCheckpointOverride,
  normalizeCheckpointOverride,
} from "../src/providers/stream-submit";

test("normalizeCheckpointOverride strips thread_id from persisted checkpoints", () => {
  expect(
    normalizeCheckpointOverride({
      thread_id: "thread-1",
      checkpoint_id: "cp-1",
      checkpoint_ns: "",
    }),
  ).toEqual({
    checkpoint_id: "cp-1",
    checkpoint_ns: "",
  });
});

test("applyPendingCheckpointOverride injects the refreshed checkpoint when submit options are empty", () => {
  expect(
    applyPendingCheckpointOverride(undefined, {
      checkpoint_id: "cp-2",
      checkpoint_ns: "",
    }),
  ).toEqual({
    checkpoint: {
      checkpoint_id: "cp-2",
      checkpoint_ns: "",
    },
  });
});

test("applyPendingCheckpointOverride keeps explicit checkpoint decisions intact", () => {
  expect(
    applyPendingCheckpointOverride(
      {
        checkpoint: null,
        streamMode: ["values"],
      },
      {
        checkpoint_id: "cp-3",
        checkpoint_ns: "",
      },
    ),
  ).toEqual({
    checkpoint: null,
    streamMode: ["values"],
  });

  expect(
    applyPendingCheckpointOverride(
      {
        checkpoint: {
          checkpoint_id: "explicit",
          checkpoint_ns: "",
        },
      },
      {
        checkpoint_id: "cp-4",
        checkpoint_ns: "",
      },
    ),
  ).toEqual({
    checkpoint: {
      checkpoint_id: "explicit",
      checkpoint_ns: "",
    },
  });
});
