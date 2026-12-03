"use client";

// Spike — DAG template editor POC. Isolated playground route.
// Goal: drag a tool onto the canvas, draw an edge, click "Save" to log the
// serialized {steps, edges} JSON matching topdown_agent/templates/loader.py.
// No backend wiring; no shared state with the production tree panel.

import React, { useCallback, useMemo, useRef, useState } from "react";
import {
  ReactFlow,
  ReactFlowProvider,
  Background,
  Controls,
  addEdge,
  useNodesState,
  useEdgesState,
  type Connection,
  type Edge,
  type Node,
  type NodeMouseHandler,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";

// Sample palette — final version reads from generated/tool-params/.
const PALETTE: string[] = [
  "msconvert",
  "topfd",
  "toppic",
  "flashdeconv",
  "pbfgen",
  "promex",
  "mspathfindert",
  "msfragger-closed",
  "percolator",
  "philosopher-database",
  "philosopher-report",
  "ionquant",
];

interface StepData extends Record<string, unknown> {
  tool: string;
  step_id: string;
  params: Record<string, unknown>;
}

let idSeq = 0;
const nextStepId = (tool: string) => `${tool}-${++idSeq}`;

function PaletteItem({ tool }: { tool: string }) {
  const onDragStart = (e: React.DragEvent) => {
    e.dataTransfer.setData("application/x-tool", tool);
    e.dataTransfer.effectAllowed = "move";
  };
  return (
    <div
      draggable
      onDragStart={onDragStart}
      className="cursor-grab rounded border border-gray-300 bg-white px-2 py-1 text-xs hover:bg-gray-50"
    >
      {tool}
    </div>
  );
}

function DagEditorBody() {
  const wrapperRef = useRef<HTMLDivElement>(null);
  const [nodes, setNodes, onNodesChange] = useNodesState<Node<StepData>>([]);
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>([]);

  const onConnect = useCallback(
    (c: Connection) => setEdges((es) => addEdge({ ...c, animated: false }, es)),
    [setEdges],
  );

  const onDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.dataTransfer.dropEffect = "move";
  }, []);

  const onDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      const tool = e.dataTransfer.getData("application/x-tool");
      if (!tool || !wrapperRef.current) return;
      const bounds = wrapperRef.current.getBoundingClientRect();
      const position = {
        x: e.clientX - bounds.left - 90,
        y: e.clientY - bounds.top - 25,
      };
      const stepId = nextStepId(tool);
      const node: Node<StepData> = {
        id: stepId,
        position,
        data: { tool, step_id: stepId, params: {} },
        // Use default node type; label via `data.label`.
        type: "default",
      };
      // React Flow's default node renders `data.label` only.
      (node.data as unknown as { label: string }).label = `${tool}\n${stepId}`;
      setNodes((ns) => ns.concat(node));
    },
    [setNodes],
  );

  const onNodeClick: NodeMouseHandler = useCallback(
    (_, n) => {
      const current = (n.data as StepData).step_id;
      const next = window.prompt("Edit step_id:", current);
      if (!next || next === current) return;
      setNodes((ns) =>
        ns.map((x) =>
          x.id === n.id
            ? {
                ...x,
                id: next,
                data: {
                  ...(x.data as StepData),
                  step_id: next,
                  label: `${(x.data as StepData).tool}\n${next}`,
                } as StepData,
              }
            : x,
        ),
      );
      setEdges((es) =>
        es.map((e) => ({
          ...e,
          source: e.source === n.id ? next : e.source,
          target: e.target === n.id ? next : e.target,
        })),
      );
    },
    [setNodes, setEdges],
  );

  const serialize = useCallback(() => {
    const payload = {
      id: "user-spike-template",
      label: "Spike template",
      description: "POC serialization output",
      steps: nodes.map((n) => {
        const d = n.data as StepData;
        return { step_id: d.step_id, tool: d.tool, params: d.params };
      }),
      edges: edges.map((e) => ({ from: e.source, to: e.target })),
      metadata: {},
    };
    // eslint-disable-next-line no-console
    console.log("DAG template payload:", payload);
    window.alert(`Serialized (see console):\n${JSON.stringify(payload, null, 2)}`);
  }, [nodes, edges]);

  const palette = useMemo(
    () => PALETTE.map((t) => <PaletteItem key={t} tool={t} />),
    [],
  );

  return (
    <div className="flex h-screen w-screen">
      <aside className="flex w-48 flex-col gap-2 border-r border-gray-200 bg-gray-50 p-3">
        <h2 className="font-mono text-xs text-gray-500">Tool palette</h2>
        {palette}
        <button
          type="button"
          onClick={serialize}
          className="mt-auto rounded bg-primary px-3 py-2 text-sm text-primary-foreground hover:bg-primary/90"
        >
          Save (log to console)
        </button>
      </aside>
      <div ref={wrapperRef} className="flex-1" onDragOver={onDragOver} onDrop={onDrop}>
        <ReactFlow
          nodes={nodes}
          edges={edges}
          onNodesChange={onNodesChange}
          onEdgesChange={onEdgesChange}
          onConnect={onConnect}
          onNodeClick={onNodeClick}
          fitView
        >
          <Background />
          <Controls />
        </ReactFlow>
      </div>
    </div>
  );
}

export default function DagEditorPlaygroundPage() {
  return (
    <ReactFlowProvider>
      <DagEditorBody />
    </ReactFlowProvider>
  );
}
