#!/usr/bin/env node
import { readFileSync } from 'node:fs';
import { runBridgeAsync } from './commands.js';

const result = await runBridgeAsync(process.argv.slice(2), () => readFileSync(0, 'utf8'));
if (result.stdout) process.stdout.write(result.stdout);
if (result.stderr) process.stderr.write(result.stderr);
process.exitCode = result.exitCode;
