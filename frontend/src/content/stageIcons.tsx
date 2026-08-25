/** One icon per pipeline stage, so a stage is never identified by hue alone. */

import { Crosshair, Database, FileStack, GitBranch } from 'lucide-react'
import type { LucideIcon } from 'lucide-react'

import type { StageId } from './architecture.types'

export const STAGE_ICONS: Record<StageId, LucideIcon> = {
  ingestion: FileStack,
  vectorstore: Database,
  retrieval: Crosshair,
  agent: GitBranch,
}
