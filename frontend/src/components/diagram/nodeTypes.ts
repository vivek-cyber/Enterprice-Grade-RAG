/** Module-level constant on purpose.
 *
 * Building this map inline in JSX gives React Flow a new object on every
 * render, which makes it re-register the node types and warn about it.
 */

import FlowNode from './FlowNode'

export const NODE_TYPES = { flow: FlowNode }
