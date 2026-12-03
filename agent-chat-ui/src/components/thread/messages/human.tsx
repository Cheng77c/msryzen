import { useT } from "@/i18n";
import { useStreamContext } from "@/providers/Stream";
import { Message } from "@langchain/langgraph-sdk";
import { memo, useState } from "react";
import { getContentString } from "../utils";
import { cn } from "@/lib/utils";
import { Textarea } from "@/components/ui/textarea";
import { BranchSwitcher, CommandBar } from "./shared";
import { toast } from "sonner";
import { MultimodalPreview } from "@/components/thread/MultimodalPreview";
import { isBase64ContentBlock } from "@/lib/multimodal-utils";
import { File } from "lucide-react";
import { FileChip } from "@/components/thread/chat/FileChip";
import { splitFileRefs } from "@/components/thread/chat/file-open-context";
import { TOOL_LABELS } from "@/components/thread/jobs-panel/utils";
import { registryCache } from "@/lib/tool-registry/registry";
import type { ContentBlock } from "@langchain/core/messages";

const formatToolName = (tool: string): string =>
  registryCache.byName[tool]?.label ?? TOOL_LABELS[tool.toLowerCase()] ?? tool;

interface StructuredNodeContext {
  nodeId: string;
  tool: string;
  status: string;
}

interface StructuredUploadRef {
  filename: string;
  relPath: string;
}

function readKwargs(message: Message): Record<string, unknown> | undefined {
  const raw = (message as { additional_kwargs?: unknown }).additional_kwargs;
  return raw && typeof raw === "object" && !Array.isArray(raw)
    ? (raw as Record<string, unknown>)
    : undefined;
}

function readNodeContext(kwargs: Record<string, unknown> | undefined): StructuredNodeContext | null {
  const raw = kwargs?.node_context;
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
  const rec = raw as Record<string, unknown>;
  if (typeof rec.node_id !== "string" || !rec.node_id) return null;
  const tool = typeof rec.tool === "string" && rec.tool ? rec.tool : "unknown";
  const status = typeof rec.status === "string" ? rec.status : "";
  return { nodeId: rec.node_id, tool, status };
}

function readUploadRefs(kwargs: Record<string, unknown> | undefined): StructuredUploadRef[] {
  const raw = kwargs?.upload_refs;
  if (!Array.isArray(raw)) return [];
  const out: StructuredUploadRef[] = [];
  for (const item of raw) {
    if (!item || typeof item !== "object") continue;
    const rec = item as Record<string, unknown>;
    if (typeof rec.filename !== "string" || !rec.filename) continue;
    const relPath = typeof rec.rel_path === "string" ? rec.rel_path : "";
    out.push({ filename: rec.filename, relPath });
  }
  return out;
}

function renderAttachments(content: Message["content"], uploadRefs: StructuredUploadRef[]) {
  const base64Blocks: ContentBlock.Multimodal.Data[] = [];
  if (Array.isArray(content)) {
    for (const block of content) {
      if (isBase64ContentBlock(block)) base64Blocks.push(block);
    }
  }
  if (base64Blocks.length === 0 && uploadRefs.length === 0) return null;
  return (
    <div className="flex flex-wrap items-end justify-end gap-2">
      {base64Blocks.map((block, idx) => (
        <MultimodalPreview
          key={idx}
          block={block}
          size="md"
        />
      ))}
      {uploadRefs.map((ref, idx) => (
        <div
          key={`ms-file-${idx}-${ref.filename}`}
          className="relative flex items-center gap-2 rounded-md border border-line bg-muted px-2.5 py-1.5 text-xs text-foreground"
        >
          <File className="size-4 flex-shrink-0 text-fg-muted" />
          <span className="truncate">{ref.filename}</span>
        </div>
      ))}
    </div>
  );
}

function EditableContent({
  value,
  setValue,
  onSubmit,
}: {
  value: string;
  setValue: React.Dispatch<React.SetStateAction<string>>;
  onSubmit: () => void;
}) {
  const t = useT();
  const handleKeyDown = (e: React.KeyboardEvent) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      onSubmit();
    }
  };

  return (
    <Textarea
      value={value}
      onChange={(e) => setValue(e.target.value)}
      onKeyDown={handleKeyDown}
      autoFocus
      placeholder={t("message.editPlaceholder")}
      className={cn(
        "min-h-[88px] resize-none rounded-xl border border-line-strong bg-card px-4 py-3 text-foreground shadow-sm transition-colors",
        "placeholder:text-fg-subtle focus-visible:border-brand focus-visible:ring-0",
      )}
    />
  );
}

function HumanMessageImpl({
  message,
  isLoading,
  readOnly = false,
}: {
  message: Message;
  isLoading: boolean;
  readOnly?: boolean;
}) {
  const t = useT();
  const thread = useStreamContext();
  const meta = thread.getMessagesMetadata(message);
  const parentCheckpoint = meta?.firstSeenState?.parent_checkpoint;

  const [isEditing, setIsEditing] = useState(false);
  const [value, setValue] = useState("");
  const kwargs = readKwargs(message);
  const nodeContext = readNodeContext(kwargs);
  const uploadRefs = readUploadRefs(kwargs);
  const contentString =
    typeof kwargs?.display_text === "string"
      ? kwargs.display_text
      : getContentString(message.content);

  const handleSubmitEdit = () => {
    // Without the parent checkpoint there is nothing to fork from, and
    // `checkpoint: undefined` does NOT mean "edit in place" — it means "run
    // from the tip of the thread", i.e. the edit silently turns into a new
    // message appended at the bottom, duplicating the conversation. Refuse
    // instead of degrading, and keep the editor open so the text isn't lost.
    if (!parentCheckpoint) {
      toast.error(t("message.editImpossible"), {
        description: t("message.editImpossibleHint"),
        richColors: true,
      });
      return;
    }

    setIsEditing(false);

    const newMessage: Message = { type: "human", content: value };
    thread.submit(
      { messages: [newMessage] },
      {
        checkpoint: parentCheckpoint,
        streamMode: ["values"],
        streamSubgraphs: true,
        streamResumable: true,
        optimisticValues: (prev) => {
          const values = meta?.firstSeenState?.values;
          if (!values) return prev;

          const msgs = values.messages ?? [];
          const idx = msgs.findIndex((m) => m && m.id === message.id);
          const truncated = idx >= 0 ? msgs.slice(0, idx) : msgs;

          return {
            ...values,
            messages: [...truncated, newMessage],
          };
        },
      },
    );
  };

  return (
    <div
      className={cn(
        "group ml-auto flex items-center gap-2",
        !isEditing && "max-w-[80%] min-w-0",
        isEditing && "w-full max-w-xl",
      )}
    >
      <div className={cn("flex flex-col gap-2", isEditing && "w-full")}>
        {isEditing && !readOnly ? (
          <EditableContent
            value={value}
            setValue={setValue}
            onSubmit={handleSubmitEdit}
          />
        ) : (
          <div className="flex flex-col gap-2">
            {renderAttachments(message.content, uploadRefs)}
            {/* Node context tag — shown as a compact label above the bubble */}
            {nodeContext && (
              <div className="ml-auto flex items-center gap-1.5 text-[11px] text-fg-subtle">
                <span className="inline-flex items-center gap-1 rounded-md bg-muted px-2 py-0.5 font-mono text-[10px] font-medium text-fg-muted">
                  <span className="inline-block size-1.5 rounded-full bg-brand" />
                  {formatToolName(nodeContext.tool)}
                  <span className="text-fg-subtle">·</span>
                  {nodeContext.nodeId.slice(0, 8)}
                </span>
              </div>
            )}
            {/* Render text if present */}
            {contentString ? (
              <p className="ml-auto w-fit rounded-[20px] bg-muted px-[18px] py-2 text-left text-[15px] leading-6 whitespace-pre-wrap [overflow-wrap:anywhere] text-foreground">
                {splitFileRefs(contentString).map((part, i) =>
                  part.kind === "file" ? (
                    <FileChip key={i} path={part.path} tone="card" inline />
                  ) : (
                    <span key={i}>{part.text}</span>
                  ),
                )}
              </p>
            ) : null}
          </div>
        )}

        <div
          className={cn(
            "ml-auto flex items-center gap-2 transition-opacity",
            "opacity-0 group-focus-within:opacity-100 group-hover:opacity-100",
            isEditing && "opacity-100",
          )}
        >
          {/* Edits fork the thread, so a message can have several versions.
              Without a switcher the older ones are unreachable. */}
          <BranchSwitcher
            branch={meta?.branch}
            branchOptions={meta?.branchOptions}
            onSelect={(branch) => thread.setBranch(branch)}
            isLoading={isLoading}
          />
          <CommandBar
            isLoading={isLoading}
            content={contentString}
            isEditing={isEditing && !readOnly}
            canEdit={!readOnly && !!parentCheckpoint}
            setIsEditing={(c) => {
              if (c) {
                setValue(contentString);
              }
              setIsEditing(c);
            }}
            handleSubmitEdit={handleSubmitEdit}
            isHumanMessage={true}
          />
        </div>
      </div>
    </div>
  );
}

const isSkillInvocationMessage = (message: Message): boolean => {
  const kwargs = (message as { additional_kwargs?: Record<string, unknown> }).additional_kwargs;
  return Boolean(kwargs?.skill_invocation);
};

interface StructuredPlatformAction {
  kind: string;
  nodeId: string;
  tool: string;
  label: string;
}

function readPlatformAction(
  kwargs: Record<string, unknown> | undefined,
): StructuredPlatformAction | null {
  const raw = kwargs?.platform_action;
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
  const rec = raw as Record<string, unknown>;
  if (typeof rec.kind !== "string" || !rec.kind) return null;
  const nodeId = typeof rec.node_id === "string" ? rec.node_id : "";
  const tool = typeof rec.tool === "string" && rec.tool ? rec.tool : "unknown";
  const label = typeof kwargs?.display_text === "string" ? kwargs.display_text : "";
  return { kind: rec.kind, nodeId, tool, label };
}

function PlatformActionPill({ action }: { action: StructuredPlatformAction }) {
  const t = useT();
  const label = action.label || t("chat.action.analyzeNode");
  return (
    <div className="ml-auto flex items-center gap-1.5 text-[11px] text-fg-subtle">
      <span
        data-testid="platform-action-pill"
        className="inline-flex items-center gap-1 rounded-md bg-muted px-2 py-0.5 font-mono text-[10px] font-medium text-fg-muted"
      >
        <span className="inline-block size-1.5 rounded-full bg-brand" />
        <span>{label}</span>
        <span className="text-fg-subtle">·</span>
        {formatToolName(action.tool)}
        {action.nodeId ? (
          <>
            <span className="text-fg-subtle">·</span>
            {action.nodeId.slice(0, 8)}
          </>
        ) : null}
      </span>
    </div>
  );
}

function HumanMessageWithGuard(props: {
  message: Message;
  isLoading: boolean;
  readOnly?: boolean;
}) {
  if (isSkillInvocationMessage(props.message)) {
    return null;
  }
  const platformAction = readPlatformAction(readKwargs(props.message));
  if (platformAction) {
    return <PlatformActionPill action={platformAction} />;
  }
  return <HumanMessageImpl {...props} />;
}

// Shallow-memoized: skips re-render when message reference and isLoading
// are unchanged. Stable ids keep the DOM mounted across parent re-renders,
// which is what kills the send/edit flicker.
export const HumanMessage = memo(HumanMessageWithGuard);
