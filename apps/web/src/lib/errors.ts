/**
 * Stable error codes for Vigilante bundle validation.
 *
 * The codes below are part of the public contract shared with the Python
 * runtime in services/api. They must never be renamed or renumbered; new
 * codes may only be appended in a new schema version.
 */
export const E_PARSE = "E_PARSE";
export const E_VERSION = "E_VERSION";
export const E_SCHEMA = "E_SCHEMA";
export const E_NONFINITE = "E_NONFINITE";
export const E_DUPLICATE_ID = "E_DUPLICATE_ID";
export const E_PASSAGE_ID = "E_PASSAGE_ID";
export const E_SOURCE_MISMATCH = "E_SOURCE_MISMATCH";
export const E_OFFSETS = "E_OFFSETS";
export const E_SLICE = "E_SLICE";
export const E_UNRESOLVED_REF = "E_UNRESOLVED_REF";
export const E_EXTRA_VERDICT = "E_EXTRA_VERDICT";
export const E_DUPLICATE_VERDICT = "E_DUPLICATE_VERDICT";
export const E_MISSING_VERDICT = "E_MISSING_VERDICT";
export const E_STATUS = "E_STATUS";

/** A validation failure carrying a stable error code and a JSON Pointer path. */
export class BundleValidationError extends Error {
  readonly code: string;
  readonly path: string;

  constructor(code: string, path: string) {
    super(`${code} at ${path}`);
    this.name = "BundleValidationError";
    this.code = code;
    this.path = path;
  }
}
