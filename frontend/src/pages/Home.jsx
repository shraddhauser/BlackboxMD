import { Link } from 'react-router-dom';
import Cards from '../components/Cards';
const MODS = [['Chest X-Ray','xray.jpg','In development'],['Chest CT','ct.jpg','In development'],['Chest MRI',null,'In development'],['Lung Ultrasound',null,'Upcoming']];
export default function Home() {
  return <main>
    <section className="bg-gradient-to-br from-white to-sky">
      <div className="wrap grid items-center gap-8 md:grid-cols-2">
        <div>
          <h1 className="text-4xl lg:text-5xl font-extrabold leading-tight mb-4">Smarter Medical Imaging. Explainable AI. Better Healthcare.</h1>
          <p className="mb-6">BlackboxMD is an AI-powered clinical decision support system designed for multi-disease, multi-modality medical imaging analysis. It combines specialist AI models, explainable predictions and patient-level analysis to provide understandable insights for clinical review.</p>
          <Link to="/start" className="btn">Get started</Link>
        </div>
        <figure className="relative rounded-3xl overflow-hidden shadow-xl bg-navy">
          <img src="hero.jpg" alt="Chest X-ray" className="w-full" />
          <span className="absolute top-3 right-3 rounded-xl bg-white/95 px-3 py-2 text-sm font-semibold text-navy">Finding + visual evidence</span>
          <span className="absolute left-[60%] top-[35%] h-20 w-20 rounded-full blur-md bg-[radial-gradient(circle,rgba(240,130,90,.7),rgba(250,210,100,.4),transparent_70%)] motion-safe:animate-pulse" />
          <figcaption className="p-2 text-center text-xs text-white">Illustration only, not a model prediction</figcaption>
        </figure>
      </div>
    </section>
    <section className="wrap"><h2>Why choose BlackboxMD?</h2>
      <Cards items={[['Multi-Disease Detection','Detect multiple chest-related conditions.'],['Explainable AI','Understand the reasoning and visual evidence behind AI predictions.'],['Multi-Modality Support','Support different medical imaging modalities.'],['Clinical Decision Support',"Provide useful insights to support doctors' decisions."]]} />
    </section>
    <section className="wrap pt-0"><h2>Supported imaging modalities</h2>
      <div className="grid gap-4 grid-cols-2 lg:grid-cols-4">{MODS.map(([n, img, s]) => <div key={n} className="card text-center">
        {img ? <img src={img} alt={n} className="w-full h-36 object-cover rounded-xl mb-3" /> : <div className="h-36 rounded-xl mb-3 bg-sky grid place-items-center text-sm">Image to be added</div>}
        <h3>{n}</h3><span className="tag">{s}</span></div>)}</div>
    </section>
  </main>;
}
