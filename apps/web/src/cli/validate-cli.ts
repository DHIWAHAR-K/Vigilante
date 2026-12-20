/**
 * Command-line bundle validator used by the cross-runtime exchange check.
 *
 * Usage: node src/cli/validate-cli.ts <bundle.json>
 *
 * Prints a single JSON line: {"valid": true} or
 * {"valid": false, "code": "...", "path": "..."}. Exit status is 0 for a
 * valid bundle, 1 for an invalid one and 2 for a usage error.
 */
import { readFileSync } from "node:fs";
import { validateDocument } from "../lib/validate.ts";

interface CliOutcome {
  valid: boolean;
  code?: string;
  path?: string;
}

function main(argv: string[]): number {
  if (argv.length !== 1) {
    console.error("usage: node src/cli/validate-cli.ts <bundle.json>");
    return 2;
  }
  let text: string;
  try {
    text = readFileSync(argv[0], "utf8");
  } catch (error) {
    console.error(`cannot read ${argv[0]}: ${error}`);
    return 2;
  }
  const result = validateDocument(text);
  const outcome: CliOutcome = result.valid
    ? { valid: true }
    : { valid: false, code: result.code, path: result.path };
  console.log(JSON.stringify(outcome));
  return result.valid ? 0 : 1;
}

process.exitCode = main(process.argv.slice(2));
