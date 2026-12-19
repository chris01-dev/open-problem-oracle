import { NavLink, Route, Routes } from 'react-router-dom'
import Explore from './pages/Explore'
import NodePage from './pages/Node'
import Scoreboard from './pages/Scoreboard'
import Search from './pages/Search'
import Status from './pages/Status'
import Systems from './pages/Systems'
import Triage from './pages/Triage'

export default function App() {
  return (
    <div className="page">
      <header className="masthead">
        <NavLink to="/" className="brand">
          Open-problem oracle
        </NavLink>
        <nav>
          <NavLink to="/" end>
            Problems
          </NavLink>
          <NavLink to="/triage">Triage</NavLink>
          <NavLink to="/search">Search</NavLink>
          <NavLink to="/systems">Systems</NavLink>
          <NavLink to="/scoreboard">Accuracy</NavLink>
          <NavLink to="/status">Data</NavLink>
        </nav>
      </header>
      <main>
        <Routes>
          <Route path="/" element={<Explore />} />
          <Route path="/node/*" element={<NodePage />} />
          <Route path="/triage" element={<Triage />} />
          <Route path="/search" element={<Search />} />
          <Route path="/systems" element={<Systems />} />
          <Route path="/scoreboard" element={<Scoreboard />} />
          <Route path="/status" element={<Status />} />
          <Route path="*" element={<p className="muted pad">There is no page at this address.</p>} />
        </Routes>
      </main>
    </div>
  )
}
