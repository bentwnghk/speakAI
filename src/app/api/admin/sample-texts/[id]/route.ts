import { NextRequest, NextResponse } from "next/server";
import { auth } from "@/lib/auth";
import { isAdminEmail } from "@/lib/admin";
import { db } from "@/lib/db";
import { sampleTexts } from "@/lib/db/schema";
import { eq } from "drizzle-orm";
import { z } from "zod";

const updateSchema = z.object({
  title: z.string().trim().max(120).nullable().optional(),
  content: z.string().trim().min(1).max(2000).optional(),
  level: z.enum(["easy", "medium", "hard"]).optional(),
  sortOrder: z.number().int().min(0).max(100000).optional(),
  enabled: z.boolean().optional(),
});

export async function PATCH(
  request: NextRequest,
  { params }: { params: Promise<{ id: string }> }
) {
  try {
    const session = await auth();
    if (!session?.user?.id || !isAdminEmail(session.user.email)) {
      return NextResponse.json({ error: "Forbidden" }, { status: 403 });
    }

    const { id } = await params;
    const body: unknown = await request.json();
    const parsed = updateSchema.safeParse(body);
    if (!parsed.success) {
      return NextResponse.json(
        { error: "Invalid sample text", details: parsed.error.flatten() },
        { status: 400 }
      );
    }

    const updates = parsed.data;
    if (Object.keys(updates).length === 0) {
      return NextResponse.json(
        { error: "No fields to update" },
        { status: 400 }
      );
    }

    // An empty title normalizes to NULL (no title set).
    const values = { ...updates };
    if (updates.title !== undefined) {
      values.title = updates.title || null;
    }

    const [row] = await db
      .update(sampleTexts)
      .set(values)
      .where(eq(sampleTexts.id, id))
      .returning();

    if (!row) {
      return NextResponse.json(
        { error: "Sample text not found" },
        { status: 404 }
      );
    }

    return NextResponse.json({ sampleText: row });
  } catch (error) {
    console.error("Admin sample texts PATCH error:", error);
    return NextResponse.json(
      { error: "Failed to update sample text." },
      { status: 500 }
    );
  }
}

export async function DELETE(
  _request: NextRequest,
  { params }: { params: Promise<{ id: string }> }
) {
  try {
    const session = await auth();
    if (!session?.user?.id || !isAdminEmail(session.user.email)) {
      return NextResponse.json({ error: "Forbidden" }, { status: 403 });
    }

    const { id } = await params;
    const [row] = await db
      .delete(sampleTexts)
      .where(eq(sampleTexts.id, id))
      .returning({ id: sampleTexts.id });

    if (!row) {
      return NextResponse.json(
        { error: "Sample text not found" },
        { status: 404 }
      );
    }

    return NextResponse.json({ success: true });
  } catch (error) {
    console.error("Admin sample texts DELETE error:", error);
    return NextResponse.json(
      { error: "Failed to delete sample text." },
      { status: 500 }
    );
  }
}
