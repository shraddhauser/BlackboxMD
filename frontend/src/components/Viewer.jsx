import { useEffect, useRef, useState } from 'react';
import { init as coreInit, RenderingEngine, Enums } from '@cornerstonejs/core';
import { init as loaderInit, wadouri } from '@cornerstonejs/dicom-image-loader';
import * as T from '@cornerstonejs/tools';
let ready;
const setup = () => (ready ||= (async () => {
  await coreInit(); await loaderInit(); await T.init();
  [T.WindowLevelTool, T.PanTool, T.ZoomTool].forEach(t => T.addTool(t));
})());
function Dicom({ file, id }) {
  const el = useRef(); const [error, setError] = useState('');
  useEffect(() => {
    let engine, dead = false; const gid = `g-${id}`;
    (async () => {
      await setup(); if (dead) return;
      engine = new RenderingEngine(`e-${id}`);
      engine.enableElement({ viewportId: id, type: Enums.ViewportType.STACK, element: el.current });
      const group = T.ToolGroupManager.createToolGroup(gid);
      [[T.WindowLevelTool,'Primary'],[T.PanTool,'Auxiliary'],[T.ZoomTool,'Secondary']].forEach(([tool, button]) => {
        group.addTool(tool.toolName);
        group.setToolActive(tool.toolName, { bindings: [{ mouseButton: T.Enums.MouseBindings[button] }] });
      });
      group.addViewport(id, `e-${id}`);
      const vp = engine.getViewport(id);
      await vp.setStack([wadouri.fileManager.add(file)]); vp.render();
    })().catch(() => setError('This DICOM file could not be displayed.'));
    return () => { dead = true; T.ToolGroupManager.destroyToolGroup(gid); engine?.destroy(); };
  }, [file, id]);
  return <><div ref={el} onContextMenu={e => e.preventDefault()} className="h-64 bg-black rounded-xl" />
    <p className="text-xs mt-1">{error || 'Left drag: window/level. Middle drag: pan. Right drag: zoom.'}</p></>;
}
function Picture({ url }) {
  const [z, setZ] = useState(1);
  return <><div className="h-64 bg-black rounded-xl overflow-auto"><img src={url} alt="Uploaded scan" className="w-full h-full object-contain origin-top-left" style={{ transform: `scale(${z})` }} /></div>
    <label className="text-xs">Zoom <input type="range" min="1" max="3" step="0.1" value={z} onChange={e => setZ(+e.target.value)} /></label></>;
}
function Volume({ file }) {
  return <div className="h-64 bg-black rounded-xl grid place-content-center text-center text-sm text-white p-4">
    <p>NIfTI volume, {(file.size / 1e6).toFixed(1)} MB</p>
    <p className="mt-1 text-white/80">No preview in the browser. The MRI model reads the middle short-axis slice; it appears with the Grad-CAM after analysis.</p>
  </div>;
}
export default function Viewer({ scan }) {
  if (scan.nifti) return <Volume file={scan.file} />;
  return scan.dicom ? <Dicom key={scan.id} id={scan.id} file={scan.file} /> : <Picture key={scan.id} url={scan.url} />;
}
