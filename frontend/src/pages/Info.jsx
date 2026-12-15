import { Link } from 'react-router-dom';
import Cards from '../components/Cards';
const Sec = ({ t, children }) => <section className="mb-10"><h2>{t}</h2>{children}</section>;
const List = ({ items }) => <ul className="card list-disc pl-10 space-y-1">{items.map(i => <li key={i}>{i}</li>)}</ul>;
export const About = () => <main className="wrap">
  <Sec t="The healthcare problem"><List items={['Imaging data keeps increasing in volume.','Analysing several imaging modalities together is difficult.','Traditional AI predictions are hard to interpret.','Clinicians need understandable clinical evidence.','Combining findings from different scans is difficult.']} /></Sec>
  <Sec t="Vision and mission"><Cards cols="" items={[['Vision','Make AI-assisted medical imaging more understandable, accessible and useful for clinical professionals.'],['Mission','Develop an integrated decision-support platform combining specialist AI models, explainability techniques and patient-level information.']]} /></Sec>
  <Sec t="What makes BlackboxMD different?"><List items={['Multi-modality imaging analysis','Multi-disease detection','Multiple specialist AI models, one per scan type','Explainable predictions','Patient-level scan fusion','Confidence and uncertainty assessment','NLP-based report generation']} /></Sec>
  <Sec t="Why explainable AI?"><p className="mb-4">A black-box model gives a score without a reason. In healthcare a doctor cannot safely check such a score, and may ignore it or trust it blindly. Explanations help the doctor see:</p>
    <List items={['What the AI predicted','Which image regions influenced the prediction','Which clinical factors influenced the result','Why the model produced that prediction','How confident the model is']} />
    <p className="mt-3">These explanations describe model behaviour. They do not prove a medical cause.</p></Sec>
  <Sec t="XAI technologies"><Cards cols="lg:grid-cols-3" items={[['Grad-CAM',"Heatmaps highlighting image regions that contributed to an image model's prediction."],['SHAP','Shows how each clinical data feature pushed a prediction up or down.'],['NLP explanations','Helps interpret medical reports and produce understandable report text.']]} /></Sec>
  <Sec t="Clinical decision support"><p className="card font-semibold text-navy">BlackboxMD is designed to support doctors, not replace them. Qualified healthcare professionals should review all predictions, and patient data must be handled securely.</p></Sec>
</main>;
export const Features = () => <main className="wrap">
  <h2>Features</h2>
  <Cards cols="lg:grid-cols-2" items={[['1. Multi-modality imaging','Chest X-ray, chest CT and MRI, with lung ultrasound upcoming.'],['2. Multi-disease detection','Specialist models look for several relevant disease patterns in each image.'],['5. NLP report generation','BioBERT, where applicable, processes medical report text. A separate report generator turns structured findings into readable text.'],['7. Confidence and referral','Uncertain, low-confidence or conflicting results are flagged for clinician review and are never shown as confirmed.']]} />
  <div className="grid gap-4 md:grid-cols-3 mt-4">
    <div className="card"><h3>3. Grad-CAM explanations</h3><div className="relative my-3"><img src="xray.jpg" alt="Sample X-ray" className="w-full rounded-xl" /><span className="absolute left-[60%] top-[30%] w-1/4 aspect-square rounded-full blur-md bg-orange-400/60" /></div><p>Highlights regions that contributed to a prediction. Illustration only.</p></div>
    <div className="card"><h3>4. SHAP clinical explanations</h3>{[['Fever',70],['Cough duration',50],['Age',30],['Normal oxygen level',-40]].map(([f,v]) => <div key={f} className="my-3 text-sm">{f}<div className={`h-3 rounded ${v>0?'bg-teal':'bg-slate-300'}`} style={{width:`${Math.abs(v)}%`}} /></div>)}<p>Teal raises the score, grey lowers it. Example values only.</p></div>
    <div className="card"><h3>6. Patient-level fusion</h3><div className="text-center font-semibold text-navy my-3 space-y-2"><div className="flex gap-2"><span className="flex-1 bg-sky rounded-lg p-3">Scan 1</span><span className="flex-1 bg-sky rounded-lg p-3">Scan 2</span></div><div>↓</div><div className="border-2 border-teal rounded-lg p-3">One patient-level analysis</div></div><p>Findings from the same patient's scans are considered together.</p></div>
  </div>
</main>;
const STEPS = [['Scan upload','The user uploads one or two scans.'],['AI modality routing','The system identifies the modality (from the DICOM tag where present) and picks the specialist model.'],['Specialist model analysis','The trained model produces structured predictions.'],['XAI explanation','Grad-CAM, SHAP or another method suited to the model and input provides evidence.'],['Patient-level fusion','Findings from the same patient are combined where the fusion model supports it.'],['Confidence assessment','Confidence is shown and uncertain or conflicting results are flagged.'],['Report generation','Structured findings become readable report text.'],['Doctor review','The doctor checks scans, predictions, explanations and report before deciding.']];
export const How = () => <main className="wrap">
  <h2>System architecture and workflow</h2>
  <ol className="max-w-2xl mx-auto">{STEPS.map(([t,d],i) => <li key={t}>{i>0 && <div className="text-center text-teal text-2xl" aria-hidden>↓</div>}<div className="card"><h3>{i+1}. {t}</h3><p>{d}</p></div></li>)}</ol>
  <h2 className="mt-10">Guidelines for using the platform</h2>
  <List items={['Use supported medical imaging files that are clear and readable.','Check that scans belong to the correct patient.','Upload a second scan only if it is from the same patient.','Review the original scan alongside Grad-CAM.','Interpret confidence scores carefully; they do not guarantee correctness.','Refer uncertain results for professional review.','Never treat AI output as a final diagnosis.']} />
  <Link to="/start" className="btn mt-6">Get started</Link>
</main>;
