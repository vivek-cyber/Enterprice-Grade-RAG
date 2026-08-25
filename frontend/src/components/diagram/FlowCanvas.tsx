/** The shared React Flow wrapper. Both diagram levels render through it. */

import {
  Background,
  BackgroundVariant,
  Controls,
  ReactFlow,
  type Node,
} from '@xyflow/react'
import { useCallback, useMemo } from 'react'
import { useNavigate } from 'react-router-dom'

import type { DiagramSpec, StageId } from '../../content/architecture.types'
import { NODE_TYPES } from './nodeTypes'
import { toReactFlow, type FlowNodeData } from './toReactFlow'
import styles from './FlowCanvas.module.css'

interface FlowCanvasProps {
  spec: DiagramSpec
  /** Hue for nodes that do not name one of their own. */
  accent: StageId
  height?: number
  /** Called when a node without a route is clicked, so a detail diagram can
   *  scroll to the prose that explains that node. */
  onSelect?: (nodeId: string) => void
  label: string
}

export function FlowCanvas({
  spec,
  accent,
  height,
  onSelect,
  label,
}: FlowCanvasProps) {
  const navigate = useNavigate()
  const { nodes, edges } = useMemo(() => toReactFlow(spec, accent), [spec, accent])

  const onNodeClick = useCallback(
    (_event: React.MouseEvent, node: Node) => {
      const data = node.data as FlowNodeData
      if (data.navigateTo) {
        navigate(data.navigateTo)
        return
      }
      onSelect?.(data.explainedBy ?? node.id)
    },
    [navigate, onSelect],
  )

  return (
    <div
      className={styles.canvas}
      style={height ? ({ '--canvas-height': `${height}px` } as React.CSSProperties) : undefined}
      role="group"
      aria-label={label}
    >
      <ReactFlow
        nodes={nodes}
        edges={edges}
        nodeTypes={NODE_TYPES}
        onNodeClick={onNodeClick}
        fitView
        fitViewOptions={{ padding: 0.18 }}
        minZoom={0.3}
        maxZoom={1.4}
        nodesDraggable={false}
        nodesConnectable={false}
        elementsSelectable={false}
        edgesFocusable={false}
        /* Let the page scroll past the diagram instead of the canvas
         * swallowing the wheel -- the detail pages have prose below. */
        zoomOnScroll={false}
        panOnScroll
        preventScrolling={false}
        proOptions={{ hideAttribution: false }}
      >
        <Background variant={BackgroundVariant.Dots} gap={18} size={1} color="var(--rule-strong)" />
        <Controls showInteractive={false} />
      </ReactFlow>
    </div>
  )
}
