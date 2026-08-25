/** Routes, plus focus management across them. */

import { useEffect } from 'react'
import { Route, Routes, useLocation } from 'react-router-dom'

import { ArchitecturePage } from './pages/ArchitecturePage'
import { ChatPage } from './pages/ChatPage'
import { HomePage } from './pages/HomePage'
import { NotFoundPage } from './pages/NotFoundPage'
import { StageDetailPage } from './pages/StageDetailPage'

/** A client-side route change replaces the page without moving focus, which
 *  leaves a screen reader reading from wherever the last link was. */
function FocusMain() {
  const { pathname } = useLocation()

  useEffect(() => {
    document.getElementById('main')?.focus()
    window.scrollTo({ top: 0 })
  }, [pathname])

  return null
}

export default function App() {
  return (
    <>
      <FocusMain />
      <Routes>
        <Route path="/" element={<HomePage />} />
        <Route path="/chat" element={<ChatPage />} />
        <Route path="/architecture" element={<ArchitecturePage />} />
        <Route path="/architecture/:stageId" element={<StageDetailPage />} />
        <Route path="*" element={<NotFoundPage />} />
      </Routes>
    </>
  )
}
