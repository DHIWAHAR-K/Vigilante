/**
 * Contract v1 offsets are zero-based Unicode code points with an exclusive end.
 * JavaScript strings index UTF-16 code units, so every span operation must go
 * through code points. A non-BMP character (for example an emoji) before a span
 * shifts naive `substring` indices by one per surrogate pair.
 */

export function toCodePoints(text: string): string[] {
  return Array.from(text);
}

export function codePointLength(text: string): number {
  return toCodePoints(text).length;
}

export function sliceByCodePoints(text: string, start: number, end: number): string {
  return toCodePoints(text).slice(start, end).join("");
}
