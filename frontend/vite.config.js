import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { viteCommonjs } from '@originjs/vite-plugin-commonjs';
export default defineConfig({
  plugins: [react(), viteCommonjs()],
  optimizeDeps: { exclude: ['@cornerstonejs/dicom-image-loader'], include: ['dicom-parser'] },
  // Cornerstone loads the optional '@icr/polyseg-wasm' (segmentation only) inside try/catch; leave it out of the
  // bundle so `vite build` works. The viewer does not use segmentation.
  build: { rollupOptions: { external: ['@icr/polyseg-wasm'] } },
  worker: { format: 'es', rollupOptions: { external: ['@icr/polyseg-wasm'] } },
});
