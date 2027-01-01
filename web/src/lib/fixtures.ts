export const fixtureIds = [
  "supported",
  "contradicted",
  "unchecked",
  "no-evidence",
] as const;
export type FixtureId = (typeof fixtureIds)[number];
export function isFixtureId(value: string): value is FixtureId {
  return fixtureIds.some((id) => id === value);
}
