#!/usr/bin/env -S npx --no-install tsx
import { validateAnswer } from "../src/lib/contract";
let input = "";
process.stdin.setEncoding("utf8");
for await (const chunk of process.stdin) input += chunk;
try {
  process.stdout.write(
    JSON.stringify(validateAnswer(JSON.parse(input))) + "\n",
  );
} catch {
  process.stderr.write("Invalid answer contract\n");
  process.exitCode = 1;
}
