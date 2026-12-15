import { NextResponse } from "next/server";
import { auth } from "@/lib/auth";
import { db } from "@/lib/db";
import { sampleTexts } from "@/lib/db/schema";
import { asc, eq } from "drizzle-orm";

// Enabled sample texts for the assessment page picker (any signed-in user).
export async function GET() {
  try {
    const session = await auth();
    if (!session?.user?.id) {
      return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
    }

    const rows = await db
      .select({
        id: sampleTexts.id,
        title: sampleTexts.title,
        content: sampleTexts.content,
        level: sampleTexts.level,
      })
      .from(sampleTexts)
      .where(eq(sampleTexts.enabled, true))
      .orderBy(asc(sampleTexts.sortOrder), asc(sampleTexts.createdAt));

    return NextResponse.json({ sampleTexts: rows });
  } catch (error) {
    console.error("Sample texts GET error:", error);
    return NextResponse.json(
      { error: "Failed to fetch sample texts" },
      { status: 500 }
    );
  }
}
