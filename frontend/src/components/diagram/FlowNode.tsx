/** The single node component both diagram levels render.
 *
 * Kind and accent are data, not separate components: one implementation is
 * what keeps the high-level diagram and the four detail diagrams looking
 * like one system.
 */

import { Handle, Position, type NodeProps } from '@xyflow/react'
import { ArrowRight } from 'lucide-react'
import { memo, type CSSProperties, type KeyboardEvent } from 'react'

import { STAGE_ICONS } from '../../content/stageIcons'
import type { FlowNodeData } from './toReactFlow'
import styles from './FlowNode.module.css'

const SIDES = [
  { side: 'top', position: Position.Top },
  { side: 'right', position: Position.Right },
  { side: 'bottom', position: Position.Bottom },
  { side: 'left', position: Position.Left },
] as const

function FlowNode({ data }: NodeProps) {
  const node = data as FlowNodeData
  const clickable = Boolean(node.navigateTo)
  const Icon = node.kind === 'stage' ? STAGE_ICONS[node.accent] : null

  // React Flow owns the click (see FlowCanvas); this only adds the keyboard
  // equivalent, so the two paths cannot drift apart.
  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault()
      event.currentTarget.click()
    }
  }

  return (
    <div
      className={styles.node}
      data-kind={node.kind}
      data-clickable={clickable}
      style={{ '--node-accent': `var(--stage-${node.accent})` } as CSSProperties}
      role={clickable ? 'link' : undefined}
      tabIndex={clickable ? 0 : undefined}
      onKeyDown={clickable ? onKeyDown : undefined}
    >
      {node.kind !== 'note' &&
        SIDES.map(({ side, position }) => (
          <div key={side}>
            <Handle
              type="target"
              id={`t-${side}`}
              position={position}
              className={styles.handle}
              isConnectable={false}
            />
            <Handle
              type="source"
              id={`s-${side}`}
              position={position}
              className={styles.handle}
              isConnectable={false}
            />
          </div>
        ))}

      <div className={styles.head}>
        {Icon ? <Icon size={18} strokeWidth={1.75} className={styles.icon} aria-hidden /> : null}
        <span className={styles.label}>{node.label}</span>
      </div>
      {node.caption ? <span className={styles.caption}>{node.caption}</span> : null}
      {clickable ? (
        <ArrowRight size={16} strokeWidth={2} className={styles.chevron} aria-hidden />
      ) : null}
    </div>
  )
}

export default memo(FlowNode)
