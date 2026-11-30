export default {
  root: '.',
  server: { host: true, port: 5173, proxy: { '/ws': { target: 'ws://localhost:8765', ws: true }, '/assets': 'http://localhost:8765' } },
  build: { outDir: 'dist', emptyOutDir: true },
};
