/**
 * Loads the shared JSON Schema draft 2020-12 bundle from contracts/v1 and
 * compiles it with Ajv. Node-only module: the web pages never validate at
 * render time, so this is not part of any browser bundle.
 */
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import Ajv2020, { type AnySchema } from "ajv/dist/2020.js";

const here = dirname(fileURLToPath(import.meta.url));
export const repoRoot = join(here, "..", "..", "..", "..");
export const schemaPath = join(repoRoot, "contracts", "v1", "bundle.schema.json");
export const fixturesRoot = join(repoRoot, "tests", "fixtures");

const schema = JSON.parse(readFileSync(schemaPath, "utf8")) as AnySchema;

export const ajv = new Ajv2020({ allErrors: true });
export const validateAgainstSchema = ajv.compile(schema);
