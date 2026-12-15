import { useEffect } from 'react';
import { createRoot } from 'react-dom/client';
import { HashRouter, Routes, Route, NavLink, Link, useLocation } from 'react-router-dom';
import Home from './pages/Home';
import { About, Features, How } from './pages/Info';
import Dashboard from './pages/Dashboard';
import './index.css';
const NAV = [['/','Home'],['/about','About'],['/features','Features'],['/how','How it works'],['/start','Get started']];
function Top() { const { pathname } = useLocation(); useEffect(() => { window.scrollTo(0, 0); }, [pathname]); return null; }
createRoot(document.getElementById('root')).render(
  <HashRouter><Top />
    <header className="sticky top-0 z-10 bg-white/95 border-b border-sky">
      <nav className="max-w-6xl mx-auto px-4 py-3 flex flex-wrap items-center gap-x-6 gap-y-2">
        <Link to="/" className="mr-auto text-xl font-extrabold text-navy">✚ Blackbox<span className="text-teal">MD</span></Link>
        {NAV.map(([to, t]) => <NavLink key={to} to={to} className={({ isActive }) => `text-sm font-semibold ${isActive ? 'text-teal underline underline-offset-8' : 'text-navy'}`}>{t}</NavLink>)}
      </nav>
    </header>
    <Routes>
      <Route path="/" element={<Home />} /><Route path="/about" element={<About />} />
      <Route path="/features" element={<Features />} /><Route path="/how" element={<How />} />
      <Route path="/start" element={<Dashboard />} />
    </Routes>
    <footer className="border-t border-sky py-6 px-4 text-center text-sm">BlackboxMD supports doctors and does not replace them. AI output is not a final diagnosis.</footer>
  </HashRouter>
);
