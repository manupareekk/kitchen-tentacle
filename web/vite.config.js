export default {
  root: '.',
  server: { host: true, port: 5173, proxy: { '/ws': { target: 'ws://127.0.0.1:8765', ws: true }, '/assets': 'http://127.0.0.1:8765' } },
  build: { outDir: 'dist', emptyOutDir: true, assetsDir: 'static' },
};
