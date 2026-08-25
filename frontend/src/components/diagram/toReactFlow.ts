/** Adapts an authored DiagramSpec into the arrays React Flow renders. */

import { MarkerType, type Edge, type Node } from '@xyflow/react'

import type {
  DiagramEdgeSpec,
  DiagramNodeSpec,
  DiagramSpec,
  HandleSide,
  NodeKind,
  StageId,
} from '../../content/architecture.types'

export interface FlowNodeData extends Record<string, unknown> {
  label: string
  caption?: string
  kind: NodeKind
  accent: StageId
  navigateTo?: string
  explainedBy?: string
}

const EDGE_STROKE: Record<string, string> = {
  default: 'var(--rule-strong)',
  conditional: 'var(--ink-dim)',
  fallback: 'var(--stage-ingestion)',
  cached: 'var(--ink-faint)',
}

/** Handles a node lays out on each side, prefixed so a source and a target
 *  handle on the same side keep distinct ids. */
const source = (side: HandleSide) => `s-${side}`
const target = (side: HandleSide) => `t-${side}`

/** Pick sensible handles from the geometry: nodes on one row connect
 *  side to side, nodes in one column connect top to bottom. Explicit
 *  handles on the edge always win. */
function resolveHandles(
  edge: DiagramEdgeSpec,
  nodes: Map<string, DiagramNodeSpec>,
): { sourceHandle: string; targetHandle: string } {
  const from = nodes.get(edge.source)
  const to = nodes.get(edge.target)
  const sameRow = from && to && from.position.y === to.position.y
  const goingLeft = from && to && to.position.x < from.position.x

  const fallbackSource: HandleSide = sameRow ? (goingLeft ? 'left' : 'right') : 'bottom'
  const fallbackTarget: HandleSide = sameRow ? (goingLeft ? 'right' : 'left') : 'top'

  return {
    sourceHandle: source(edge.sourceHandle ?? fallbackSource),
    targetHandle: target(edge.targetHandle ?? fallbackTarget),
  }
}

export function toReactFlow(
  spec: DiagramSpec,
  defaultAccent: StageId,
): { nodes: Node<FlowNodeData>[]; edges: Edge[] } {
  const byId = new Map(spec.nodes.map((node) => [node.id, node]))

  const nodes: Node<FlowNodeData>[] = spec.nodes.map((node) => ({
    id: node.id,
    type: 'flow',
    position: node.position,
    data: {
      label: node.label,
      caption: node.caption,
      kind: node.kind,
      accent: node.accent ?? defaultAccent,
      navigateTo: node.navigateTo,
      explainedBy: node.explainedBy,
    },
    // Every node is reachable by keyboard through the node body itself, so
    // React Flow's own focus handling would only add a second tab stop.
    focusable: false,
    draggable: false,
    connectable: false,
  }))

  const edges: Edge[] = spec.edges.map((edge) => {
    const variant = edge.variant ?? 'default'
    const stroke = EDGE_STROKE[variant]
    return {
      id: edge.id,
      source: edge.source,
      target: edge.target,
      ...resolveHandles(edge, byId),
      label: edge.label,
      type: 'smoothstep',
      style: {
        stroke,
        strokeWidth: 1.5,
        strokeDasharray: variant === 'fallback' || variant === 'cached' ? '5 4' : undefined,
      },
      markerEnd: { type: MarkerType.ArrowClosed, color: stroke, width: 16, height: 16 },
      labelStyle: {
        fill: 'var(--ink-dim)',
        fontFamily: 'var(--font-mono)',
        fontSize: 11,
      },
      labelBgStyle: { fill: 'var(--surface-sunk)' },
      labelBgPadding: [6, 3] as [number, number],
      labelBgBorderRadius: 3,
    }
  })

  return { nodes, edges }
}
