import type { Metadata } from "next";
import "./style.css";
export const metadata: Metadata = {
  title: "Vigilante · Fixture inspector",
  description: "Read-only synthetic citation inspector",
};
export default function Layout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
