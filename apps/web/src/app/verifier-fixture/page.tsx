import type { Metadata } from "next";

import { VerifierFixture } from "@/components/verifier-fixture";

export const metadata: Metadata = {
  title: "Verifier demo (synthetic) | Vigilante",
  description: "A labeled synthetic mixed-claim demo of the claim checking interface.",
};

export default function VerifierFixturePage() {
  return <VerifierFixture />;
}
