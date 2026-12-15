import { NextRequest, NextResponse } from "next/server";
import { auth } from "@/lib/auth";
import { isAdminEmail } from "@/lib/admin";
import { db } from "@/lib/db";
import { sampleTexts } from "@/lib/db/schema";
import { asc } from "drizzle-orm";
import { z } from "zod";

const createSchema = z.object({
  title: z.string().trim().max(120).optional().nullable(),
  content: z.string().trim().min(1).max(2000),
  level: z.enum(["easy", "medium", "hard"]).default("easy"),
  sortOrder: z.number().int().min(0).max(100000).optional(),
  enabled: z.boolean().default(true),
});

export async function GET() {
  try {
    const session = await auth();
    if (!session?.user?.id || !isAdminEmail(session.user.email)) {
      return NextResponse.json({ error: "Forbidden" }, { status: 403 });
    }

    const rows = await db
      .select()
      .from(sampleTexts)
      .orderBy(asc(sampleTexts.sortOrder), asc(sampleTexts.createdAt));

    return NextResponse.json({ sampleTexts: rows });
  } catch (error) {
    console.error("Admin sample texts GET error:", error);
    return NextResponse.json(
      { error: "Failed to fetch sample texts." },
      { status: 500 }
    );
  }
}

export async function POST(request: NextRequest) {
  try {
    const session = await auth();
    if (!session?.user?.id || !isAdminEmail(session.user.email)) {
      return NextResponse.json({ error: "Forbidden" }, { status: 403 });
    }

    const body: unknown = await request.json();
    const parsed = createSchema.safeParse(body);
    if (!parsed.success) {
      return NextResponse.json(
        { error: "Invalid sample text", details: parsed.error.flatten() },
        { status: 400 }
      );
    }

    const data = parsed.data;
    const [row] = await db
      .insert(sampleTexts)
      .values({
        title: data.title || null,
        content: data.content,
        level: data.level,
        sortOrder: data.sortOrder ?? 0,
        enabled: data.enabled,
      })
      .returning();

    return NextResponse.json({ sampleText: row }, { status: 201 });
  } catch (error) {
    console.error("Admin sample texts POST error:", error);
    return NextResponse.json(
      { error: "Failed to create sample text." },
      { status: 500 }
    );
  }
}
