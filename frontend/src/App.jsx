import { Route, Routes } from 'react-router-dom'
import AppLayout from './components/layout/AppLayout'
import Dashboard from './pages/Dashboard'
import NewScreening from './pages/NewScreening'
import ScreeningHistory from './pages/ScreeningHistory'
import SelfCareGuide from './pages/SelfCareGuide'
import About from './pages/About'
import NotFound from './pages/NotFound'

export default function App() {
  return (
    <Routes>
      <Route element={<AppLayout />}>
        <Route index element={<Dashboard />} />
        <Route path="screening/new" element={<NewScreening />} />
        <Route path="history" element={<ScreeningHistory />} />
        <Route path="self-care" element={<SelfCareGuide />} />
        <Route path="about" element={<About />} />
        <Route path="*" element={<NotFound />} />
      </Route>
    </Routes>
  )
}
