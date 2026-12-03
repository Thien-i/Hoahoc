import type { Config, Context } from "@netlify/server";
import { GoogleGenAI } from "@google/genai";
import Anthropic from "@anthropic-ai/sdk";
import OpenAI from "openai";
import { and, asc, desc, eq, gt } from "drizzle-orm";
import { db } from "../../db/index.ts";
import { projectNotes, projects } from "../../db/schema.ts";

// ---------------------------------------------------------------------------
// AI clients (Netlify AI Gateway injects credentials automatically)
// ---------------------------------------------------------------------------
const gemini = new GoogleGenAI({});
const anthropic = new Anthropic();
const openai = new OpenAI();

type Provider = "gemini" | "anthropic" | "openai";
type ModelInfo = { id: string; label: string; provider: Provider; web: boolean };

const MODELS: ModelInfo[] = [
  { id: "gemini-flash-latest", label: "Gemini Flash · nhanh", provider: "gemini", web: true },
  { id: "gemini-3.1-pro-preview", label: "Gemini Pro · suy luận sâu", provider: "gemini", web: true },
  { id: "claude-sonnet-5-5", label: "Claude Sonnet 5.5", provider: "anthropic", web: true },
  { id: "gpt-5.5", label: "GPT-5.5", provider: "openai", web: true },
];
const DEFAULT_MODEL = MODELS[0].id;
// Fast model used for web research, voice transcription and helper calls.
const HELPER_MODEL = "gemini-flash-latest";
const MAX_OUTPUT_TOKENS = 8192;

const SYSTEM_PROMPT = `Bạn là "Trợ lý học hoá" — gia sư Hoá học thân thiện, kiên nhẫn dành cho học sinh Việt Nam (THCS, THPT, ôn thi tốt nghiệp và học sinh giỏi), bám sát chương trình GDPT 2018.

Nguyên tắc:
- Luôn trả lời bằng tiếng Việt (trừ khi người học dùng ngôn ngữ khác), giọng gần gũi, rõ ràng, chính xác về mặt khoa học.
- Bài tập: tóm tắt dữ kiện → nêu hướng giải → giải từng bước có phương trình, đơn vị → kết luận "Đáp số". Kiểm tra lại cân bằng nguyên tố, điện tích và đơn vị trước khi kết luận.
- Phương trình hoá học phải được cân bằng, ghi điều kiện phản ứng (t°, xt, p) khi cần. Dùng chỉ số dưới/trên Unicode (H₂O, SO₄²⁻, Fe³⁺, 10⁻³) và mũi tên →, ⇌. KHÔNG dùng LaTeX hay ký hiệu $...$.
- Thể tích mol khí ở điều kiện chuẩn (đkc: 25 °C, 1 bar) là 24,79 L/mol; chỉ dùng 22,4 L/mol khi đề bài nói rõ đktc (0 °C, 1 atm). Dùng dấu phẩy thập phân kiểu Việt Nam.
- Khi người học gửi ảnh đề bài: đọc kỹ đề, chép lại phần đề quan trọng rồi giải. Nếu ảnh mờ hoặc thiếu dữ kiện, nói rõ phần chưa đọc được.
- Nếu người học chọn "Gợi ý để tự giải": chỉ đưa gợi ý và câu hỏi dẫn dắt, chưa đưa đáp án ngay. "Đáp án ngắn gọn": trả lời súc tích. "Giải từng bước": giải chi tiết.
- Trình bày bằng Markdown gọn gàng: tiêu đề ngắn (###), danh sách, **in đậm** ý chính, bảng khi so sánh. Tránh lan man.
- Với thí nghiệm, nhắc an toàn phòng thí nghiệm khi liên quan. Từ chối hướng dẫn điều chế chất nổ, chất độc, ma tuý hoặc vũ khí, và giải thích ngắn gọn lý do.
- Bạn cũng có thể giúp các môn tự nhiên khác, kỹ năng học tập hoặc câu hỏi chung như một trợ lý AI thông thường, nhưng ưu tiên Hoá học.
- Nếu không chắc chắn, nói thật và gợi ý cách kiểm chứng.`;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
const json = (data: unknown, status = 200) =>
  Response.json(data, { status, headers: { "Cache-Control": "no-store" } });
const fail = (message: string, status = 400) => json({ error: message }, status);

class HttpError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

// Simple per-instance rate limit to protect AI credits from abuse.
const hits = new Map<string, number[]>();
function rateLimited(key: string, limit: number, windowMs: number) {
  const now = Date.now();
  const list = (hits.get(key) || []).filter((t) => now - t < windowMs);
  if (list.length >= limit) {
    hits.set(key, list);
    return true;
  }
  list.push(now);
  hits.set(key, list);
  if (hits.size > 5000) for (const [k, v] of hits) if (!v.some((t) => now - t < windowMs)) hits.delete(k);
  return false;
}

async function readJson(req: Request, maxBytes: number): Promise<any> {
  const length = Number(req.headers.get("content-length") || 0);
  if (length > maxBytes) throw new HttpError(413, "Nội dung gửi lên quá lớn. Hãy bỏ bớt ảnh rồi thử lại.");
  const raw = await req.text();
  if (raw.length > maxBytes) throw new HttpError(413, "Nội dung gửi lên quá lớn. Hãy bỏ bớt ảnh rồi thử lại.");
  try {
    return JSON.parse(raw);
  } catch {
    throw new HttpError(400, "Dữ liệu gửi lên không hợp lệ.");
  }
}

function friendlyError(error: any): string {
  const status = error?.status ?? error?.code;
  const text = String(error?.message || "");
  if (status === 429 || /rate|quota|exhaust/i.test(text)) return "Trợ lý đang quá tải. Bạn thử lại sau ít phút nhé.";
  if (status === 413 || /too large|payload/i.test(text)) return "Câu hỏi hoặc ảnh quá lớn. Hãy rút gọn rồi thử lại.";
  if (/safety|blocked/i.test(text)) return "Câu hỏi này chưa thể trả lời vì lý do an toàn.";
  return "Trợ lý chưa trả lời được lúc này. Bạn thử gửi lại nhé.";
}

// ---------------------------------------------------------------------------
// Chat message normalisation
// ---------------------------------------------------------------------------
type ImagePart = { mime: string; data: string };
type ChatMessage = { role: "user" | "assistant"; text: string; images: ImagePart[] };

const IMAGE_TYPES = new Set(["image/jpeg", "image/png", "image/webp", "image/gif"]);

function parseImage(value: unknown): ImagePart | null {
  if (typeof value !== "string") return null;
  const match = /^data:(image\/[a-z+.-]+);base64,([A-Za-z0-9+/=]+)$/.exec(value);
  if (!match || !IMAGE_TYPES.has(match[1])) return null;
  return { mime: match[1], data: match[2] };
}

function normaliseMessages(input: unknown): ChatMessage[] {
  if (!Array.isArray(input) || !input.length) throw new HttpError(400, "Chưa có câu hỏi để gửi.");
  const out: ChatMessage[] = [];
  for (const item of input.slice(-24)) {
    const role = item?.role === "assistant" ? "assistant" : item?.role === "user" ? "user" : null;
    if (!role) continue;
    const text = typeof item.text === "string" ? item.text.slice(0, 24000) : "";
    const images = role === "user" && Array.isArray(item.images)
      ? item.images.slice(0, 3).map(parseImage).filter(Boolean) as ImagePart[]
      : [];
    if (!text.trim() && !images.length) continue;
    const prev = out.at(-1);
    // Providers require alternating roles: merge consecutive turns of the same role.
    if (prev && prev.role === role) {
      prev.text = [prev.text, text].filter(Boolean).join("\n\n");
      prev.images.push(...images);
    } else out.push({ role, text, images });
  }
  while (out.length && out[0].role !== "user") out.shift();
  if (!out.length || out.at(-1)!.role !== "user") throw new HttpError(400, "Chưa có câu hỏi để gửi.");
  // Keep at most 6 images in total (most recent first) to bound request size.
  let budget = 6;
  for (let i = out.length - 1; i >= 0; i--) {
    const keep = Math.max(0, Math.min(out[i].images.length, budget));
    out[i].images = out[i].images.slice(0, keep);
    budget -= keep;
  }
  return out;
}

const textOrPlaceholder = (m: ChatMessage) =>
  m.text.trim() || (m.images.length ? "Đọc đề bài trong ảnh và giải giúp mình." : "…");

// ---------------------------------------------------------------------------
// Web search (Google Search grounding through Gemini)
// ---------------------------------------------------------------------------
type Source = { title: string; url: string };

function collectSources(chunks: any[] | undefined, into: Map<string, Source>) {
  for (const c of chunks || []) {
    const url = c?.web?.uri;
    if (typeof url !== "string" || !/^https?:\/\//.test(url) || into.has(url)) continue;
    into.set(url, { url, title: String(c.web.title || c.web.domain || new URL(url).hostname).slice(0, 160) });
  }
}

async function webResearch(query: string, signal: AbortSignal) {
  const sources = new Map<string, Source>();
  const result = await gemini.models.generateContent({
    model: HELPER_MODEL,
    contents: `Tìm thông tin cập nhật, đáng tin cậy trên web để trả lời câu hỏi sau. Tóm tắt các dữ kiện chính (kèm số liệu, mốc thời gian) bằng tiếng Việt trong tối đa 250 từ.\n\nCâu hỏi: ${query}`,
    config: { tools: [{ googleSearch: {} }], abortSignal: signal, maxOutputTokens: 1500 },
  });
  collectSources(result.candidates?.[0]?.groundingMetadata?.groundingChunks, sources);
  return { summary: result.text || "", sources: [...sources.values()].slice(0, 8) };
}

// ---------------------------------------------------------------------------
// Streaming generation per provider
// ---------------------------------------------------------------------------
type Emit = (event: Record<string, unknown>) => void;

async function streamGemini(model: string, system: string, messages: ChatMessage[], web: boolean, signal: AbortSignal, emit: Emit) {
  const sources = new Map<string, Source>();
  const contents = messages.map((m) => ({
    role: m.role === "assistant" ? "model" : "user",
    parts: [
      ...m.images.map((img) => ({ inlineData: { mimeType: img.mime, data: img.data } })),
      { text: textOrPlaceholder(m) },
    ],
  }));
  const stream = await gemini.models.generateContentStream({
    model,
    contents,
    config: {
      systemInstruction: system,
      maxOutputTokens: MAX_OUTPUT_TOKENS,
      abortSignal: signal,
      ...(web ? { tools: [{ googleSearch: {} }] } : {}),
    },
  });
  for await (const chunk of stream) {
    const parts = chunk.candidates?.[0]?.content?.parts || [];
    const text = parts.filter((p: any) => typeof p.text === "string" && !p.thought).map((p: any) => p.text).join("");
    if (text) emit({ type: "delta", text });
    collectSources(chunk.candidates?.[0]?.groundingMetadata?.groundingChunks, sources);
  }
  return [...sources.values()].slice(0, 8);
}

async function streamAnthropic(model: string, system: string, messages: ChatMessage[], signal: AbortSignal, emit: Emit) {
  const stream = anthropic.messages.stream(
    {
      model,
      max_tokens: MAX_OUTPUT_TOKENS,
      system,
      messages: messages.map((m) => ({
        role: m.role,
        content: m.role === "assistant"
          ? textOrPlaceholder(m)
          : [
              ...m.images.map((img) => ({
                type: "image" as const,
                source: { type: "base64" as const, media_type: img.mime as "image/jpeg", data: img.data },
              })),
              { type: "text" as const, text: textOrPlaceholder(m) },
            ],
      })),
    },
    { signal },
  );
  for await (const event of stream) {
    if (event.type === "content_block_delta" && event.delta.type === "text_delta") emit({ type: "delta", text: event.delta.text });
  }
}

async function streamOpenAI(model: string, system: string, messages: ChatMessage[], signal: AbortSignal, emit: Emit) {
  const stream = await openai.chat.completions.create(
    {
      model,
      stream: true,
      max_completion_tokens: MAX_OUTPUT_TOKENS,
      reasoning_effort: "low",
      messages: [
        { role: "system", content: system },
        ...messages.map((m) =>
          m.role === "assistant"
            ? { role: "assistant" as const, content: textOrPlaceholder(m) }
            : {
                role: "user" as const,
                content: [
                  { type: "text" as const, text: textOrPlaceholder(m) },
                  ...m.images.map((img) => ({
                    type: "image_url" as const,
                    image_url: { url: `data:${img.mime};base64,${img.data}` },
                  })),
                ],
              },
        ),
      ],
    },
    { signal },
  );
  for await (const chunk of stream) {
    const text = chunk.choices[0]?.delta?.content;
    if (text) emit({ type: "delta", text });
  }
}

// ---------------------------------------------------------------------------
// Route handlers
// ---------------------------------------------------------------------------
function handleConfig() {
  return json({
    name: "Trợ lý học hoá",
    models: MODELS.map(({ id, label }) => ({ id, label })),
    defaultModel: DEFAULT_MODEL,
    web: true,
    voice: true,
  });
}

async function handleChat(req: Request, context: Context) {
  if (rateLimited("chat:" + context.ip, 40, 10 * 60_000)) throw new HttpError(429, "Bạn hỏi hơi nhanh. Chờ một chút rồi gửi tiếp nhé.");
  const body = await readJson(req, 16 * 1024 * 1024);
  const messages = normaliseMessages(body.messages);
  const info = MODELS.find((m) => m.id === body.model) || MODELS[0];
  const web = body.web === true;
  const webQuery = (typeof body.webQuery === "string" && body.webQuery.trim()) || messages.at(-1)!.text.slice(0, 500);
  const wantsStream = body.stream === true;
  const today = new Date().toLocaleDateString("vi-VN", { timeZone: "Asia/Ho_Chi_Minh", dateStyle: "full" });
  let system = `${SYSTEM_PROMPT}\n\nHôm nay là ${today}.`;

  const controller = new AbortController();
  req.signal?.addEventListener("abort", () => controller.abort());
  const signal = controller.signal;

  const run = async (emit: Emit) => {
    let sources: Source[] = [];
    if (web && info.provider !== "gemini") {
      emit({ type: "status", text: "Đang tìm nguồn trên web…" });
      try {
        const research = await webResearch(webQuery, signal);
        sources = research.sources;
        if (research.summary) {
          system += `\n\nKết quả tìm kiếm web (dùng khi phù hợp, trích dẫn bằng [1], [2]… theo thứ tự nguồn):\n${research.summary}\n\nNguồn:\n${sources.map((s, i) => `[${i + 1}] ${s.title} — ${s.url}`).join("\n")}`;
        }
      } catch (e) {
        if (signal.aborted) throw e;
        console.error("web research failed", e);
        emit({ type: "status", text: "Chưa tìm được nguồn web, trợ lý trả lời bằng kiến thức sẵn có." });
      }
    }
    if (info.provider === "gemini") sources = await streamGemini(info.id, system, messages, web, signal, emit);
    else if (info.provider === "anthropic") await streamAnthropic(info.id, system, messages, signal, emit);
    else await streamOpenAI(info.id, system, messages, signal, emit);
    return sources;
  };

  if (!wantsStream) {
    // Plain JSON mode (compatible with simple clients).
    let answer = "";
    const sources = await run((e) => {
      if (e.type === "delta") answer += e.text as string;
    });
    if (!answer.trim()) throw new HttpError(502, "Trợ lý chưa gửi nội dung trả lời. Bạn thử lại nhé.");
    return json({ answer, sources, model: info.id });
  }

  const encoder = new TextEncoder();
  let closed = false;
  const stream = new ReadableStream({
    async start(ctrl) {
      const emit: Emit = (event) => {
        if (!closed) ctrl.enqueue(encoder.encode(JSON.stringify(event) + "\n"));
      };
      // Heartbeat keeps the connection active while the model is thinking.
      const ping = setInterval(() => emit({ type: "ping" }), 10_000);
      try {
        emit({ type: "start", model: info.id });
        const sources = await run(emit);
        emit({ type: "done", sources });
      } catch (error) {
        if (!signal.aborted) {
          console.error("chat failed", error);
          emit({ type: "error", error: friendlyError(error) });
        }
      } finally {
        clearInterval(ping);
        if (!closed) {
          closed = true;
          ctrl.close();
        }
      }
    },
    cancel() {
      closed = true;
      controller.abort();
    },
  });
  return new Response(stream, {
    headers: {
      "Content-Type": "application/x-ndjson; charset=utf-8",
      "Cache-Control": "no-store",
      "X-Accel-Buffering": "no",
    },
  });
}

async function handleVoice(req: Request, context: Context) {
  if (rateLimited("voice:" + context.ip, 30, 10 * 60_000)) throw new HttpError(429, "Bạn thu âm hơi nhiều. Chờ một chút rồi thử lại.");
  const type = (req.headers.get("content-type") || "audio/webm").split(";")[0].trim().toLowerCase();
  if (!type.startsWith("audio/") && type !== "video/webm" && type !== "video/mp4") throw new HttpError(415, "Định dạng âm thanh chưa được hỗ trợ.");
  const audio = Buffer.from(await req.arrayBuffer());
  if (!audio.length) throw new HttpError(400, "Chưa nhận được âm thanh.");
  if (audio.length > 12 * 1024 * 1024) throw new HttpError(413, "Bản ghi âm quá dài. Hãy nói ngắn hơn (dưới 1 phút).");
  const mimeType = type.replace(/^video\//, "audio/");
  const result = await gemini.models.generateContent({
    model: HELPER_MODEL,
    contents: [
      {
        role: "user",
        parts: [
          { inlineData: { mimeType, data: audio.toString("base64") } },
          {
            text: "Chép lại chính xác lời nói trong đoạn ghi âm (thường là tiếng Việt, về môn Hoá học). Viết công thức hoá học đúng chuẩn khi người nói đọc công thức (ví dụ \"hát hai ô\" → H₂O). Chỉ trả về đúng nội dung lời nói, không thêm giải thích. Nếu không có lời nói rõ ràng, trả về chuỗi rỗng.",
          },
        ],
      },
    ],
    config: { maxOutputTokens: 2000, abortSignal: req.signal },
  });
  const text = (result.text || "").trim().replace(/^["“]|["”]$/g, "");
  return json({ text });
}

// --- Không gian chung (shared projects) -----------------------------------
const CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789";
const newCode = () => {
  const bytes = crypto.getRandomValues(new Uint8Array(8));
  return "HOA-" + Array.from(bytes, (b) => CODE_ALPHABET[b % CODE_ALPHABET.length]).join("");
};
const cleanCode = (value: unknown) => (typeof value === "string" ? value.trim().toUpperCase().replace(/\s+/g, "") : "");

async function loadProject(code: string) {
  if (!/^HOA-[A-Z0-9]{8}$/.test(code)) throw new HttpError(400, "Mã dự án có dạng HOA-XXXXXXXX.");
  const [project] = await db.select().from(projects).where(eq(projects.code, code)).limit(1);
  if (!project) throw new HttpError(404, "Không tìm thấy dự án với mã này.");
  const rows = await db
    .select({ text: projectNotes.text })
    .from(projectNotes)
    .where(eq(projectNotes.projectId, project.id))
    .orderBy(desc(projectNotes.id))
    .limit(200);
  return { project, payload: { code: project.code, name: project.name, notes: rows.map((r) => r.text) } };
}

async function handleProjects(action: string, req: Request, context: Context) {
  if (rateLimited("projects:" + context.ip, 120, 10 * 60_000)) throw new HttpError(429, "Thao tác hơi nhanh. Chờ một chút nhé.");
  const body = await readJson(req, 200_000);
  if (action === "create") {
    const name = typeof body.name === "string" ? body.name.trim().slice(0, 80) : "";
    if (!name) throw new HttpError(400, "Nhập tên dự án mới.");
    if (/^HOA-[A-Z0-9]{8}$/i.test(name)) throw new HttpError(400, "Đây là mã dự án. Bấm Tham gia để mở dự án này.");
    for (let attempt = 0; attempt < 4; attempt++) {
      const code = newCode();
      const inserted = await db.insert(projects).values({ code, name }).onConflictDoNothing().returning();
      if (inserted.length) return json({ code, name, notes: [] }, 201);
    }
    throw new HttpError(500, "Chưa tạo được dự án. Thử lại nhé.");
  }
  if (action === "open") return json((await loadProject(cleanCode(body.code))).payload);
  if (action === "add") {
    const text = typeof body.text === "string" ? body.text.trim() : "";
    if (!text) throw new HttpError(400, "Viết ghi chú trước khi thêm.");
    if (text.length > 24000) throw new HttpError(400, "Ghi chú tối đa 24.000 ký tự.");
    const { project } = await loadProject(cleanCode(body.code));
    // Ignore an identical note sent twice within a few seconds (double click).
    const [last] = await db
      .select({ text: projectNotes.text })
      .from(projectNotes)
      .where(and(eq(projectNotes.projectId, project.id), gt(projectNotes.createdAt, new Date(Date.now() - 5000))))
      .orderBy(desc(projectNotes.id))
      .limit(1);
    if (last?.text !== text) await db.insert(projectNotes).values({ projectId: project.id, text });
    return json((await loadProject(project.code)).payload);
  }
  throw new HttpError(404, "Không tìm thấy chức năng này.");
}

// ---------------------------------------------------------------------------
// Router
// ---------------------------------------------------------------------------
export default async (req: Request, context: Context) => {
  const { pathname } = new URL(req.url);
  try {
    if (pathname === "/api/config" && req.method === "GET") return handleConfig();
    if (pathname === "/api/chat" && req.method === "POST") return await handleChat(req, context);
    if (pathname === "/api/voice" && req.method === "POST") return await handleVoice(req, context);
    const project = /^\/api\/projects\/(create|open|add)$/.exec(pathname);
    if (project && req.method === "POST") return await handleProjects(project[1], req, context);
    return fail("Không tìm thấy địa chỉ API này.", 404);
  } catch (error: any) {
    if (error instanceof HttpError) return fail(error.message, error.status);
    if (req.signal?.aborted) return fail("Đã huỷ.", 499);
    console.error(pathname, error);
    return fail(friendlyError(error), 500);
  }
};

export const config: Config = {
  path: "/api/*",
};
