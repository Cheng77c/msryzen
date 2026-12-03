// The parameter-suggestion surface ParamsForm talks to.
//
// These types used to live in `panels/top-down/lib/draft-client.ts` — a
// 481-line client for the legacy top-down panel. ParamsForm never needed that
// client, only its two suggester methods (it says so itself: "Slim DraftClient
// surface"), so when the top-down panel was deleted the surface moved here at
// its real size instead of dragging the whole client along. The shapes below
// are copied verbatim from that file, not re-derived.
//
// Nothing in the workbench passes a client today: ParamsSection renders
// <ParamsForm> without one, which leaves the suggestion overlay dormant. The
// types stay so the feature can be wired back up without another dig through
// git history.

/** Body for POST /nodes/{id}/suggest-params. `scope: "all"` asks the
 *  param-suggester subagent for whole-form suggestions; `scope: "field"`
 *  asks for one specific field, with `field` required and `current_params`
 *  carrying whatever the user has already filled so the subagent can stay
 *  consistent. */
export interface SuggestParamsRequest {
  scope: "all" | "field";
  field?: string;
  current_params?: Record<string, unknown>;
  thread_id?: string;
}

/** Body for POST /nodes/{parent_id}/preflight-suggest-params. Same as the
 *  edit-mode request shape, plus `tool` (the unborn child's tool) is required
 *  because there is no node yet to read it from. */
export interface PreflightSuggestParamsRequest extends SuggestParamsRequest {
  tool: string;
}

/** Response: an array of field-level suggestions. Each entry pairs a
 *  schema-valid value with a one-sentence reason citing the run-tree context
 *  that drove the choice. `overall_note` is an optional cross-field rationale
 *  shown as a banner above the form. */
export interface SuggestParamsResponse {
  fields: Array<{
    name: string;
    value: unknown;
    reason: string;
  }>;
  overall_note: string | null;
}

/** Just the suggester methods. Named DraftClient for source compatibility with
 *  the `Pick<DraftClient, …>` ParamsForm already declares. */
export interface DraftClient {
  suggestParams(
    nodeId: string,
    body: SuggestParamsRequest,
  ): Promise<SuggestParamsResponse>;
  preflightSuggestParams(
    parentNodeId: string,
    body: PreflightSuggestParamsRequest,
  ): Promise<SuggestParamsResponse>;
}

/** Thrown when the server responds 400 with a `{ error, field_errors }` body. */
export class DraftClientError extends Error {
  status: number;
  code: string;
  constructor(message: string, status: number, code = "client_error") {
    super(message);
    this.name = "DraftClientError";
    this.status = status;
    this.code = code;
  }
}
