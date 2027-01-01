import { validateAnswer } from "../../../../lib/contract";
import { isFixtureId } from "../../../../lib/fixtures";
export const dynamic = "force-dynamic";
export async function GET(
  _request: Request,
  context: { params: Promise<{ id: string }> },
): Promise<Response> {
  const { id } = await context.params;
  if (!isFixtureId(id))
    return Response.json({ error: "Unknown fixture" }, { status: 404 });
  try {
    const response = await fetch(`http://127.0.0.1:8000/fixtures/${id}`, {
      cache: "no-store",
      redirect: "error",
      signal: AbortSignal.timeout(5000),
    });
    if (!response.ok) throw new Error("Unavailable");
    return Response.json(validateAnswer(await response.json()), {
      headers: { "Cache-Control": "no-store" },
    });
  } catch {
    return Response.json(
      { error: "Fixture unavailable" },
      { status: 503, headers: { "Cache-Control": "no-store" } },
    );
  }
}
