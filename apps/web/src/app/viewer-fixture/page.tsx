import type { Metadata } from "next";

import { ViewerFixture } from "@/components/viewer-fixture";

export const metadata: Metadata = {
  title: "Viewer fixture | Vigilante",
  description: "A labeled two-citation test fixture for the Phase 03 evidence viewer.",
};

export default function ViewerFixturePage() {
  return <ViewerFixture />;
}
