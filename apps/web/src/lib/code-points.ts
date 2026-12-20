/**
 * Unicode code point helpers.
 *
 * JavaScript strings are indexed by UTF-16 code units, but the bundle
 * contract uses zero-based half-open code point offsets. Every offset or
 * length computed on source text must go through these helpers; the emoji
 * fixtures (a non-BMP character before a span) reject naive code unit
 * slicing.
 */
export function codePoints(text: string): string[] {
  return Array.from(text);
}

export function codePointLength(text: string): number {
  return codePoints(text).length;
}

export function codePointSlice(text: string, start: number, end: number): string {
  return codePoints(text).slice(start, end).join("");
}
