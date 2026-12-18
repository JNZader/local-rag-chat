// Compiles src/ to dist/ and marks the CLI entry points executable.
import { spawnSync } from 'node:child_process';
import { chmodSync, existsSync, rmSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const require = createRequire(import.meta.url);
const tsc = require.resolve('typescript/bin/tsc');

rmSync(join(root, 'dist'), { recursive: true, force: true });
const result = spawnSync(process.execPath, [tsc, '-p', 'tsconfig.build.json'], {
  cwd: root,
  stdio: 'inherit',
});
if (result.status !== 0) process.exit(result.status ?? 1);

for (const file of ['dist/cli/bridge.js', 'dist/cli/copy-ort-wasm-bin.js']) {
  const path = join(root, file);
  if (!existsSync(path)) {
    console.error(`build did not produce ${file}`);
    process.exit(1);
  }
  chmodSync(path, 0o755);
}
