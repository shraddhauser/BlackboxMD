export default function Cards({ items, cols = 'lg:grid-cols-4' }) {
  return <div className={`grid gap-4 sm:grid-cols-2 ${cols}`}>{items.map(([t, d]) => <div key={t} className="card"><h3>{t}</h3><p>{d}</p></div>)}</div>;
}
