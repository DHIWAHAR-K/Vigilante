import { validateBundle } from "./contracts/validate";
import type { FixtureBundle } from "./contracts/v1";

export interface Health {
  status: string;
  api_version: string;
  schema_version: string;
  environment: string;
}

export type ConnectionState = "connecting" | "connected" | "unavailable";

export async function fetchHealth(): Promise<Health | null> {
  try {
    const response = await fetch("/health");
    if (!response.ok) return null;
    return (await response.json()) as Health;
  } catch {
    return null;
  }
}

export async function fetchFixtures(): Promise<FixtureBundle> {
  const response = await fetch("/api/dev/fixtures");
  if (!response.ok) {
    throw new Error(`fixtures request failed with status ${response.status}`);
  }
  // The client revalidates what it displays; malformed bundles never render.
  return validateBundle(await response.json());
}
