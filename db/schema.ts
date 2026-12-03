import { pgTable, serial, text, timestamp, integer, index } from "drizzle-orm/pg-core";

// Không gian chung: mỗi dự án có một mã chia sẻ để cả nhóm cùng mở.
export const projects = pgTable("projects", {
  id: serial().primaryKey(),
  code: text().notNull().unique(),
  name: text().notNull(),
  createdAt: timestamp("created_at").defaultNow().notNull(),
});

// Ghi chú được thêm vào dự án (lời giải, câu hỏi, ghi chú của nhóm).
export const projectNotes = pgTable(
  "project_notes",
  {
    id: serial().primaryKey(),
    projectId: integer("project_id")
      .notNull()
      .references(() => projects.id, { onDelete: "cascade" }),
    text: text().notNull(),
    createdAt: timestamp("created_at").defaultNow().notNull(),
  },
  (t) => [index("project_notes_project_idx").on(t.projectId, t.id)],
);
