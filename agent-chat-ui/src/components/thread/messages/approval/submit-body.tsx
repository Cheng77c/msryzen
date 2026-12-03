import { ParamsReview } from "@/lib/params-review-interrupt";
import { ToolParamRow } from "./tool-param-row";

/** Body for `action: "submit"` — one collapsible row per tool in the pipeline. */
export function SubmitBody({ reviews }: { reviews: ParamsReview[] }) {
  return (
    <div className="flex flex-col gap-2">
      {reviews.map((review, i) => (
        <ToolParamRow key={review.tool_name ?? i} review={review} />
      ))}
    </div>
  );
}
