import { Fragment, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import type { TFunction } from "i18next";
import { apiBase } from "../auth/apiAuth";
import { getStoredAccessToken } from "../auth/session";
import { translatePlanStep } from "../i18n";
import type { TokenUsageInfo } from "../services/api";
import ChatChart, { tryParseChartJson, type ChartSpec } from "./ChatChart";

export interface Message {
  id: string;
  role: "user" | "assistant" | "error";
  content: string;
  mode?: string;
  plan?: Array<{ step: string; status: string }>;
  currentPlan?: string;
  timestamp: Date;
  model?: string;
  stackId?: string;
  modelLabel?: string;
  tokenUsage?: TokenUsageInfo;
}

interface ChatMessageProps {
  message: Message;
  /** Max width of message bubbles as a viewport percentage (default 75). */
  bubbleMaxWidth?: number;
}

const API_BASE = apiBase();

/**
 * Separate prose from stray citations when the LLM glued them ("...selection.- foo.pdf").
 * Normalize broken Sources headers so block layout and markdown render correctly.
 */
/** Match 📚 Sources headers — including canonical `📚 **Sources:**` (colon before closing **). */
const SOURCES_HDR_CORE = /📚\s*(?:\*\*)?\s*sources?\s*(?:\*\*)?\s*:+\s*(?:\*\*)?\s*/i;
const SOURCES_HDR = new RegExp(`^\\s*${SOURCES_HDR_CORE.source}$`, SOURCES_HDR_CORE.flags);
const SOURCE_FILE_LINE =
  /^(\s*)(\d+)[.)]\s+(.+?\.(?:pdf|docx?|png|jpe?g|webp))(?:\s*\(Page\s+(\d+)\))?\s*$/i;

/** Make concatenated basenames human-readable for display while keeping href unchanged. */
function prettySourceFilename(filename: string): string {
  const m = filename.match(/^(.*?)(\.(?:pdf|docx?|png|jpe?g|webp))$/i);
  if (!m) return filename;
  const stem = (m[1] || "").trim();
  const ext = m[2] || "";
  const prettyStem = stem
    .replace(/[_-]+/g, " ")
    .replace(/([a-z])([A-Z])/g, "$1 $2")
    .replace(/([A-Za-z])(\d)/g, "$1 $2")
    .replace(/(\d)([A-Za-z])/g, "$1 $2")
    .replace(/\s+/g, " ")
    .trim();
  return `${prettyStem}${ext}`;
}

/** Turn plain `1. file.pdf (Page N)` rows under 📚 Sources into markdown download links. */
function linkifySourcesBlockInText(raw: string, t: TFunction): string {
  const lines = raw.split("\n");
  let inSources = false;
  const out: string[] = [];
  for (const line of lines) {
    const trimmed = line.trim();
    if (SOURCES_HDR.test(trimmed)) {
      inSources = true;
      out.push(`📚 **${t("message.sources")}**`);
      continue;
    }
    if (inSources) {
      if (trimmed === "") {
        out.push(line);
        continue;
      }
      if (trimmed.startsWith("🖼️")) {
        inSources = false;
        out.push(line);
        continue;
      }
      const m = line.match(SOURCE_FILE_LINE);
      if (m && !/\/source-file\?/i.test(m[3])) {
        const fn = m[3].trim();
        const pretty = prettySourceFilename(fn);
        const label = m[4] ? `${pretty} ${t("message.page", { n: m[4] })}` : pretty;
        const path = `/source-file?name=${encodeURIComponent(fn)}`;
        out.push(`${m[1]}${m[2]}. [${label}](${path})`);
        continue;
      }
      const catalogM = line.match(/^(\s*)(\d+)[.)]\s+(.+?)(?:\s*\(Page\s+(\d+)\))?\s*$/i);
      if (catalogM && !/\/source-file\?/i.test(catalogM[3])) {
        const catalogLabel = catalogM[3].trim();
        if (catalogLabel && !SOURCE_EXT.test(catalogLabel)) {
          const visible = catalogM[4]
            ? `${catalogLabel} ${t("message.page", { n: catalogM[4] })}`
            : catalogLabel;
          const path = `/source-file?name=${encodeURIComponent(catalogLabel)}`;
          out.push(`${catalogM[1]}${catalogM[2]}. [${visible}](${path})`);
          continue;
        }
      }
      if (!/^\d+[.)]\s+/.test(trimmed)) {
        inSources = false;
      }
    }
    out.push(line);
  }
  return out.join("\n");
}

function normalizeAssistantMarkdownForDisplay(raw: string, t: TFunction): string {
  if (!raw.trim()) return raw;
  const sourcesHeader = `📚 **${t("message.sources")}**`;
  let out = raw;
  // Glue: period + hyphen + citation filename (same line as prose ending)
  out = out.replace(
    /\.-\s*([^\s\n/A\\]+\.(?:pdf|docx?|png|jpe?g|webp))\b/gi,
    ".\n\n**$1**",
  );
  // Prose fused with Sources block start
  out = out.replace(/([^\n])(\s*)(📚\s+)/g, (_, a: string, _sp: string, book: string) =>
    /\s$/.test(a) ? `${a}${book}` : `${a}\n\n${book}`,
  );
  out = linkifySourcesBlockInText(out, t);
  // Fix broken Sources header lines (LLM often omits closing **)
  out = out.replace(/^\s*📚\s+\*\*\s*sources\s*:\s*$/gim, sourcesHeader);
  out = out.replace(/^\s*📚\s+sources\s*:\s*$/gim, sourcesHeader);
  out = out.replace(/^\s*📚\s+\*\*Sources:\s*$/gim, sourcesHeader);
  // Split single-line "📚 **Sources:** 1. file.pdf" into header + list row.
  out = out.replace(
    new RegExp(`^(\\s*${SOURCES_HDR_CORE.source})\\s+(\\d+[.)]\\s+)`, "gim"),
    "$1\n$2",
  );
  out = out.replace(/^(\s*📚\s+\*\*\s*sources)\s*:\s+(?=\d)/i, "$1:** ");
  out = out.replace(/\n{4,}/g, "\n\n\n");
  return out;
}

function normalizeAssetUrl(url: string): string {
  if (!url) return url;
  if (url.startsWith("http://") || url.startsWith("https://")) return url;
  if (url.startsWith("/publication-assets/") || url.startsWith("/flyer-assets/"))
    return `${API_BASE}${url}`;
  if (url.startsWith("/source-file")) return withSourceAccessToken(`${API_BASE}${url}`);
  return url;
}

function withSourceAccessToken(url: string): string {
  const token = getStoredAccessToken();
  if (!token || /[?&]access_token=/.test(url)) return url;
  const sep = url.includes("?") ? "&" : "?";
  return `${url}${sep}access_token=${encodeURIComponent(token)}`;
}

function buildSourceDownloadUrl(filename: string): string {
  return withSourceAccessToken(`${API_BASE}/source-file?name=${encodeURIComponent(filename)}`);
}

function downloadFileTitle(t: TFunction, filename: string): string {
  return t("message.downloadFile", { filename });
}

/** Catalog display label without a file extension (e.g. journal / flyer source name). */
function extractCatalogLabelFromSourceText(text: string): string | null {
  const tail = stripSourcesHeader(text) || text.trim();
  if (!tail || tail.includes(",")) return null;
  const m = tail.match(/^\s*(?:\d+\.\s*)?(.+?)(?:\s*\(Page\s+\d+\))?\s*$/i);
  if (!m) return null;
  const label = m[1].trim().replace(/^["'`*]+|["'`*]+$/g, "").trim();
  if (!label || SOURCE_EXT.test(label) || label.includes("/") || label.includes("\\")) return null;
  if (!(/^\d+\./.test(tail) || /\(Page\s+\d+\)/i.test(tail))) return null;
  if (label.split(/\s+/).length > 40) return null;
  return label;
}

function looksLikeCatalogSourceLine(body: string): boolean {
  if (hasMarkdownSourceFileLink(body)) return false;
  if (SOURCE_FILE_LINE.test(`1. ${body}`)) return true;
  return extractCatalogLabelFromSourceText(body) !== null;
}

/** Strip leading "📚 **Sources:**" so we match real basenames, not markdown junk. */
function stripSourcesHeader(text: string): string {
  return text.replace(new RegExp(`^\\s*${SOURCES_HDR_CORE.source}`, "i"), "").trim();
}

const SOURCE_EXT = /\.(?:pdf|docx?|png|jpe?g|webp)$/i;

/** One token from a comma-separated Sources line → safe basename for /source-file. */
function cleanSourceFilenameToken(raw: string): string | null {
  let t = raw.trim().replace(/^[\s*"'`]+|[\s*"'`]+$/g, "").trim();
  t = t.replace(/^[•\-*]\s+/, "").replace(/^\d+\.\s*/, "").replace(/[.,;:]+$/, "").trim();
  t = t.replace(/\s*\(Page\s+\d+\)\s*$/i, "").trim();
  t = t.replace(/^\*\*|\*\*$/g, "").trim();
  if (!SOURCE_EXT.test(t)) return null;
  if (t.includes("/") || t.includes("\\")) return null;
  const base = t.split(/[/\\]/).pop() || t;
  return base.trim() || null;
}

function extractFilenameFromSourceText(text: string): string | null {
  const tail = stripSourcesHeader(text) || text.trim();
  if (!tail) return null;
  // Single filename on the rest of the line (no comma-separated list).
  if (!tail.includes(",")) {
    // Backend _format_sources / chroma_corpus_search appendix: `1. **file.pdf** (Page 7)` — must allow
    // optional closing ** and trailing `(Page N)` or links never render.
    const boldPage = tail.match(
      /^\s*(?:\d+\.\s*)?\*\*(.+?\.(?:pdf|docx?|png|jpe?g|webp))\*\*(?:\s*\(Page\s+\d+\))?\s*$/i,
    );
    if (boldPage) {
      const fn = boldPage[1].trim();
      if (fn && !fn.includes("/") && !fn.includes("\\")) return fn;
    }
    const plainPage = tail.match(
      /^\s*(?:\d+\.\s*)?(.+?\.(?:pdf|docx?|png|jpe?g|webp))(?:\s*\(Page\s+\d+\))?\s*$/i,
    );
    if (plainPage && (/^\d+\./.test(tail) || /\(Page\s+\d+\)/i.test(tail))) {
      let filename = plainPage[1].trim();
      filename = filename
        .replace(/^\s*(?:source:)?\s*/i, "")
        .replace(/^\s*[-:]\s*/, "")
        .replace(/^["'`*]+|["'`*]+$/g, "")
        .trim();
      if (filename.includes("/") || filename.includes("\\")) return null;
      if (filename.split(/\s+/).length > 40) return null;
      return filename || null;
    }
    const m = tail.match(/^\s*(.+?\.(?:pdf|docx?|png|jpe?g|webp))\s*$/i);
    if (!m) return null;
    let filename = m[1].trim();
    filename = filename
      .replace(/^\s*(?:source:)?\s*/i, "")
      .replace(/^\s*[-:]\s*/, "")
      .replace(/^\s*\d+\.\s*/, "")
      .replace(/^["'`*]+|["'`*]+$/g, "")
      .trim();
    if (filename.includes("/") || filename.includes("\\")) return null;
    return filename || null;
  }
  return null;
}

/** LLM often emits "📚 **Sources:** a.pdf, b.pdf, ..." — link each file separately. */
function renderCommaSeparatedSourcesLine(t: TFunction, fullLine: string, key: number) {
  const m = fullLine.match(new RegExp(`^(\\s*${SOURCES_HDR_CORE.source})(.*)$`, "i"));
  if (!m) return renderInlineWithSourceLink(t, fullLine);
  const header = m[1];
  const body = (m[2] || "").trim();
  if (!body.includes(",") || !SOURCE_EXT.test(body)) {
    return (
      <span key={key}>
        {renderInline(header)}
        {renderInlineWithSourceLink(t, body)}
      </span>
    );
  }
  const parts = body.split(/,\s*/);
  return (
    <span key={key} style={{ display: "block", margin: "0.25em 0", lineHeight: 1.45 }}>
      {renderInline(header)}
      {parts.map((raw, j) => {
        const fn = cleanSourceFilenameToken(raw);
        if (!fn) {
          return (
            <span key={`${key}-${j}`}>
              {j > 0 ? ", " : null}
              {renderInline(raw)}
            </span>
          );
        }
        return (
          <span key={`${key}-src-${j}`}>
            {j > 0 ? <span>, </span> : null}
            <a href={buildSourceDownloadUrl(fn)} target="_blank" rel="noreferrer" className="source-download-link" style={styles.sourceLink} title={downloadFileTitle(t, fn)}>
              {fn}
            </a>
          </span>
        );
      })}
    </span>
  );
}

/**
 * Optional markdown: `[label](/source-file?...)` — catalog lists use document_id=; others use name=.
 */
const MD_SOURCE_LINK = /\[([^\]]*)\]\((\/source-file\?[^)]+)\)/g;

function hasMarkdownSourceFileLink(text: string): boolean {
  return /\[[^\]]*\]\(\/source-file\?[^)]+\)/.test(text);
}

function renderMarkdownSourceFileLinks(t: TFunction, text: string): ReactNode {
  const parts: ReactNode[] = [];
  let last = 0;
  let m: RegExpExecArray | null;
  let k = 0;
  const re = new RegExp(MD_SOURCE_LINK.source, "g");
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) {
      parts.push(
        <Fragment key={`pre-${k++}`}>{linkBareFilenameOnlySegment(t, text.slice(last, m.index))}</Fragment>,
      );
    }
    const label = m[1];
    const pathQuery = m[2];
    const href = normalizeAssetUrl(pathQuery);
    parts.push(
      <a
        key={`md-${k++}`}
        href={href}
        target="_blank"
        rel="noreferrer"
        className="source-download-link"
        style={styles.sourceLink}
        title={t("message.download")}
      >
        {renderInline(label)}
      </a>,
    );
    last = m.index + m[0].length;
  }
  if (last < text.length) {
    parts.push(
      <Fragment key={`post-${k++}`}>{linkBareFilenameOnlySegment(t, text.slice(last))}</Fragment>,
    );
  }
  if (parts.length === 0) {
    return linkBareFilenameOnlySegment(t, text);
  }
  return parts.length === 1 ? parts[0] : <>{parts}</>;
}

/** Legacy: link a trailing `file.pdf` token; inner segments for markdown split. */
function linkBareFilenameOnlySegment(t: TFunction, text: string): ReactNode {
  const filename = extractFilenameFromSourceText(text);
  if (!filename) {
    return renderInline(text);
  }
  const start = text.toLowerCase().indexOf(filename.toLowerCase());
  if (start < 0) return renderInline(text);
  const end = start + filename.length;
  const before = text.slice(0, start);
  const after = text.slice(end);
  const href = buildSourceDownloadUrl(filename);
  return (
    <>
      {before ? renderInline(before) : null}
      <a href={href} target="_blank" rel="noreferrer" className="source-download-link" style={styles.sourceLink} title={downloadFileTitle(t, filename)}>
        {filename}
      </a>
      {after ? renderInline(after) : null}
    </>
  );
}

/** Link `**file.pdf**` tokens in prose (agent citations outside the Sources block). */
function linkBoldSourceFilenames(t: TFunction, text: string): ReactNode {
  const re = /\*\*([^*]+\.(?:pdf|docx?|png|jpe?g|webp))\*\*/gi;
  const parts: ReactNode[] = [];
  let last = 0;
  let m: RegExpExecArray | null;
  let k = 0;
  while ((m = re.exec(text)) !== null) {
    const fn = m[1].trim();
    if (m.index > last) {
      parts.push(<Fragment key={`t-${k++}`}>{renderInline(text.slice(last, m.index))}</Fragment>);
    }
    if (!fn.includes("/") && !fn.includes("\\")) {
      parts.push(
        <a
          key={`b-${k++}`}
          href={buildSourceDownloadUrl(fn)}
          target="_blank"
          rel="noreferrer"
          className="source-download-link"
          style={styles.sourceLink}
          title={downloadFileTitle(t, fn)}
        >
          {fn}
        </a>,
      );
    } else {
      parts.push(<Fragment key={`b-${k++}`}>{renderInline(m[0])}</Fragment>);
    }
    last = m.index + m[0].length;
  }
  if (parts.length === 0) return null;
  if (last < text.length) {
    parts.push(<Fragment key={`t-${k++}`}>{renderInline(text.slice(last))}</Fragment>);
  }
  return parts.length === 1 ? parts[0] : <>{parts}</>;
}

function renderInlineWithSourceLink(t: TFunction, text: string): ReactNode {
  if (hasMarkdownSourceFileLink(text)) {
    return renderMarkdownSourceFileLinks(t, text);
  }
  const boldLinked = linkBoldSourceFilenames(t, text);
  if (boldLinked) return boldLinked;
  return linkBareFilenameOnlySegment(t, text);
}

/** Render inline markdown: **bold**, _italic_, and `code` */
function renderInline(text: string) {
  const parts = text.split(/(\*\*[^*]+\*\*|_[^_]+_|`[^`]+`)/g);
  return parts.map((part, i) => {
    if (part.startsWith("**") && part.endsWith("**")) {
      return <strong key={i}>{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith("_") && part.endsWith("_") && part.length > 2) {
      return <em key={i} style={{ opacity: 0.7, fontSize: "0.85em" }}>{part.slice(1, -1)}</em>;
    }
    if (part.startsWith("`") && part.endsWith("`")) {
      return (
        <code key={i} style={{ backgroundColor: "oklch(94% 0.01 264)", padding: "1px 5px", borderRadius: "4px", fontSize: "0.85em", color: "var(--ib-text)" }}>
          {part.slice(1, -1)}
        </code>
      );
    }
    return <span key={i}>{part}</span>;
  });
}

function isSourcesHeaderLine(line: string): boolean {
  return SOURCES_HDR.test(line.trim());
}

function renderSourcesHeaderLine(t: TFunction, _line: string, key: number) {
  return (
    <div key={key} style={{ margin: "0.6em 0 0.25em", fontWeight: 600 }}>
      📚 <strong>{t("message.sources")}</strong>
    </div>
  );
}

/** Numbered line inside 📚 Sources block: `1. file.pdf (Page 2)` or markdown link from backend. */
function renderSourcesListLine(t: TFunction, line: string, key: number): ReactNode {
  const ol = line.match(/^\s*(\d+)[.)]\s+(.*)$/);
  if (!ol) return <span key={key}>{renderInlineWithSourceLink(t, line)}</span>;
  const num = ol[1];
  const body = ol[2].trim();
  if (hasMarkdownSourceFileLink(body)) {
    return (
      <div key={key} style={{ paddingLeft: "1.2em", margin: "0.15em 0" }}>
        {num}. {renderMarkdownSourceFileLinks(t, body)}
      </div>
    );
  }
  const fn = extractFilenameFromSourceText(body) || extractFilenameFromSourceText(`${num}. ${body}`);
  if (fn) {
    const pageM = body.match(/\(Page\s+(\d+)\)/i);
    const label = pageM ? `${fn} ${t("message.page", { n: pageM[1] })}` : fn;
    return (
      <div key={key} style={{ paddingLeft: "1.2em", margin: "0.15em 0" }}>
        {num}.{" "}
        <a href={buildSourceDownloadUrl(fn)} target="_blank" rel="noreferrer" className="source-download-link" style={styles.sourceLink} title={downloadFileTitle(t, fn)}>
          {label}
        </a>
      </div>
    );
  }
  const catalogLabel = extractCatalogLabelFromSourceText(body) || extractCatalogLabelFromSourceText(`${num}. ${body}`);
  if (catalogLabel) {
    const pageM = body.match(/\(Page\s+(\d+)\)/i);
    const visible = pageM ? `${catalogLabel} ${t("message.page", { n: pageM[1] })}` : catalogLabel;
    return (
      <div key={key} style={{ paddingLeft: "1.2em", margin: "0.15em 0" }}>
        {num}.{" "}
        <a
          href={buildSourceDownloadUrl(catalogLabel)}
          target="_blank"
          rel="noreferrer"
          className="source-download-link"
          style={styles.sourceLink}
          title={downloadFileTitle(t, catalogLabel)}
        >
          {visible}
        </a>
      </div>
    );
  }
  return (
    <div key={key} style={{ paddingLeft: "1.2em", margin: "0.15em 0" }}>
      {num}. {renderInlineWithSourceLink(t, body)}
    </div>
  );
}

/** Hide legacy publication figure / image URL blocks from older answers. */
function isStructuredPosterLine(line: string): boolean {
  const t = line.trim();
  if (!t) return false;
  if (t.startsWith("🖼️")) return true;
  if (/^🖼️\s*\*\*Image URLs:\*\*/i.test(t)) return true;
  return (
    /^\d+\.\s*image_?file:/i.test(t) ||
    /^caption_?guess:/i.test(t) ||
    /^image_?url:/i.test(t) ||
    /^(https?:\/\/\S+|\/(?:publication-assets|flyer-assets|resource-assets)\/\S+\.(?:png|jpe?g|gif|webp))$/i.test(
      t.replace(/^[-*]\s+/, ""),
    )
  );
}

function isMarkdownTableRow(line: string): boolean {
  const t = line.trim();
  if (!t.includes("|")) return false;
  return t.startsWith("|") || t.endsWith("|") || t.split("|").length >= 2;
}

function isMarkdownTableSeparator(line: string): boolean {
  const cells = parseMarkdownTableRow(line);
  return cells.length > 0 && cells.every((cell) => /^:?-{3,}:?$/.test(cell));
}

function parseMarkdownTableRow(line: string): string[] {
  let t = line.trim();
  if (t.startsWith("|")) t = t.slice(1);
  if (t.endsWith("|")) t = t.slice(0, -1);
  return t.split("|").map((cell) => cell.trim());
}

type ContentBlock =
  | { kind: "text"; lines: string[] }
  | { kind: "table"; header: string[]; rows: string[][] }
  | { kind: "chart"; spec: ChartSpec };

function splitContentIntoBlocks(lines: string[]): ContentBlock[] {
  const blocks: ContentBlock[] = [];
  let textBuffer: string[] = [];
  let i = 0;

  const flushText = () => {
    if (textBuffer.length > 0) {
      blocks.push({ kind: "text", lines: [...textBuffer] });
      textBuffer = [];
    }
  };

  while (i < lines.length) {
    const line = lines[i];
    const fenceOpen = line.trim().match(/^```chart\s*$/i);
    if (fenceOpen) {
      const jsonLines: string[] = [];
      let j = i + 1;
      while (j < lines.length && !/^```/.test(lines[j].trim())) {
        jsonLines.push(lines[j]);
        j += 1;
      }
      // Also stop if a markdown table starts (model omitted closing fence)
      const joined = jsonLines.join("\n");
      // Trim trailing non-JSON lines like "Week | Active Users"
      let jsonText = joined;
      const braceEnd = joined.lastIndexOf("}");
      if (braceEnd >= 0) {
        jsonText = joined.slice(0, braceEnd + 1);
      }
      const spec = tryParseChartJson(jsonText);
      if (spec) {
        flushText();
        blocks.push({ kind: "chart", spec });
        // Skip closing ``` if present
        if (j < lines.length && /^```/.test(lines[j].trim())) {
          i = j + 1;
        } else {
          i = j;
        }
        continue;
      }
      // Unparseable fence: keep as text including fences
      textBuffer.push(line);
      i += 1;
      continue;
    }

    if (!isMarkdownTableRow(line)) {
      textBuffer.push(line);
      i += 1;
      continue;
    }

    const tableLines: string[] = [line];
    let j = i + 1;
    while (j < lines.length && isMarkdownTableRow(lines[j])) {
      tableLines.push(lines[j]);
      j += 1;
    }

    if (tableLines.length >= 2) {
      flushText();
      const header = parseMarkdownTableRow(tableLines[0]);
      let dataStart = 1;
      if (tableLines.length > 1 && isMarkdownTableSeparator(tableLines[1])) {
        dataStart = 2;
      }
      const rows = tableLines.slice(dataStart).map(parseMarkdownTableRow);
      blocks.push({ kind: "table", header, rows });
      i = j;
      continue;
    }

    textBuffer.push(line);
    i += 1;
  }

  flushText();
  return blocks;
}

function renderMarkdownTable(t: TFunction, header: string[], rows: string[][], key: number): ReactNode {
  const colCount = Math.max(header.length, ...rows.map((row) => row.length), 1);
  const normalizedHeader = Array.from({ length: colCount }, (_, ci) => header[ci] ?? "");
  const normalizedRows = rows.map((row) =>
    Array.from({ length: colCount }, (_, ci) => row[ci] ?? ""),
  );

  return (
    <div key={key} className="chat-table-wrap" title={t("message.tableResize")}>
      <table className="chat-table">
        <thead>
          <tr>
            {normalizedHeader.map((cell, ci) => (
              <th key={ci}>{renderInline(cell)}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {normalizedRows.map((row, ri) => (
            <tr key={ri}>
              {row.map((cell, ci) => (
                <td key={ci}>{renderInlineWithSourceLink(t, cell)}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function lineNeedsBreak(line: string, trimmedLine: string, inSources: boolean): boolean {
  const isBlock =
    /^(#{1,6}\s|>\s?|[-*•]\s|\d+\.\s|---|___|\*\*\*)/.test(trimmedLine) ||
    /^📚\s/i.test(trimmedLine) ||
    isSourcesHeaderLine(line) ||
    (inSources && /^\d+[.)]\s+/.test(trimmedLine)) ||
    /^\*\*[^\s/\\]+\.(?:pdf|docx?|png|jpe?g|webp)\*\*\s*$/i.test(trimmedLine) ||
    /^[^\s/\\]+\.(?:pdf|docx?|png|jpe?g|webp)\s*$/i.test(trimmedLine);
  return !isBlock;
}

function renderTextLines(t: TFunction, lines: string[], keyPrefix: string): ReactNode {
  let inSources = false;
  return lines.map((line, i, arr) => {
    const trimmedLine = line.trimStart();
    if (isSourcesHeaderLine(line)) {
      inSources = true;
    } else if (inSources) {
      if (trimmedLine === "") {
        // keep inSources across blank lines
      } else if (/^\d+[.)]\s+/.test(trimmedLine)) {
        // numbered source row
      } else if (!/^🖼️/.test(trimmedLine)) {
        inSources = false;
      }
    }
    const el =
      isSourcesHeaderLine(line)
        ? renderSourcesHeaderLine(t, line, i)
        : inSources && /^\s*\d+[.)]\s+/.test(trimmedLine)
          ? renderSourcesListLine(t, line, i)
          : renderLine(t, line, i);
    const needsBr = lineNeedsBreak(line, trimmedLine, inSources) && i < arr.length - 1;
    return (
      <Fragment key={`${keyPrefix}-${i}`}>
        {el}
        {needsBr && <br />}
      </Fragment>
    );
  });
}

function renderContentBlocks(t: TFunction, blocks: ContentBlock[]): ReactNode {
  return blocks.map((block, bi) => {
    if (block.kind === "table") {
      return renderMarkdownTable(t, block.header, block.rows, bi);
    }
    if (block.kind === "chart") {
      return <ChatChart key={bi} spec={block.spec} />;
    }
    return renderTextLines(t, block.lines, `text-${bi}`);
  });
}

/** Render a single line with heading / list / paragraph support */
function renderLine(t: TFunction, line: string, key: number): ReactNode {
  const trimmed = line.trimStart();

  const heading = trimmed.match(/^(#{1,6})\s+(.*)/);
  if (heading) {
    const level = heading[1].length;
    const text = heading[2];
    const headingStyle: React.CSSProperties =
      level === 1
        ? { margin: "0.8em 0 0.3em", fontSize: "1.2em", fontWeight: 700 }
        : level === 2
          ? { margin: "0.75em 0 0.28em", fontSize: "1.1em", fontWeight: 600 }
          : level === 3
            ? { margin: "0.65em 0 0.22em", fontSize: "1.05em", fontWeight: 600 }
            : level === 4
              ? { margin: "0.55em 0 0.18em", fontSize: "1em", fontWeight: 600, color: "var(--ib-text)" }
              : { margin: "0.5em 0 0.15em", fontSize: "0.95em", fontWeight: 600, opacity: 0.95 };
    return (
      <div key={key} style={headingStyle}>
        {renderInline(text)}
      </div>
    );
  }

  const blockquote = trimmed.match(/^>\s?(.*)/);
  if (blockquote) {
    return (
      <div
        key={key}
        style={{
          margin: "0.35em 0",
          paddingLeft: "0.75em",
          borderLeft: "3px solid var(--ib-accent)",
          opacity: 0.92,
        }}
      >
        {renderInlineWithSourceLink(t, blockquote[1])}
      </div>
    );
  }

  // Unordered list: - item
  const ul = line.match(/^\s*[-*•]\s+(.*)/);
  if (ul) return <div key={key} style={{ paddingLeft: "1.2em", margin: "0.15em 0" }}>• {renderInlineWithSourceLink(t, ul[1])}</div>;

  // Ordered list: 1. item
  const ol = line.match(/^\s*(\d+)\.\s+(.*)/);
  if (ol) {
    const body = ol[2].trim();
    if (looksLikeCatalogSourceLine(body)) {
      return renderSourcesListLine(t, line, key);
    }
    return <div key={key} style={{ paddingLeft: "1.2em", margin: "0.15em 0" }}>{ol[1]}. {renderInlineWithSourceLink(t, ol[2])}</div>;
  }

  // Horizontal rule: --- or ***
  if (/^(---|\*\*\*|___)$/.test(line.trim())) return <hr key={key} style={{ border: "none", borderTop: "1px solid var(--ib-border)", margin: "0.5em 0" }} />;

  // Plain section titles (models often omit # markdown)
  if (/^(Key Insights|Executive Summary|Main Findings|Overview|Summary|Conclusion|Recommendations)\b/i.test(line.trim())) {
    return (
      <div key={key} style={{ marginTop: "1rem", marginBottom: "0.35rem", fontWeight: 700, fontSize: "1.02em", color: "var(--ib-text)" }}>
        {line.trim()}
      </div>
    );
  }

  if (isSourcesHeaderLine(line)) {
    return renderSourcesHeaderLine(t, line, key);
  }

  // Comma-separated Sources (LLM format) — each PDF gets its own /source-file link
  if (/📚\s*(?:\*\*)?\s*sources?\b/i.test(line)) {
    return renderCommaSeparatedSourcesLine(t, line, key);
  }

  // Normal paragraph line
  return <span key={key}>{renderInlineWithSourceLink(t, line)}</span>;
}

export default function ChatMessage({ message, bubbleMaxWidth = 75 }: ChatMessageProps) {
  const { t } = useTranslation();
  const isUser = message.role === "user";
  const isError = message.role === "error";
  const bubbleWidth = `${bubbleMaxWidth}%`;
  const contentLines = normalizeAssistantMarkdownForDisplay(message.content, t)
    .split("\n")
    .filter((line) => !isStructuredPosterLine(line));

  return (
    <div
      style={{
        ...styles.row,
        justifyContent: isUser ? "flex-end" : "flex-start",
        ...(isUser ? {} : { width: "100%", boxSizing: "border-box" as const }),
      }}
    >
      {/* Avatar */}
      {!isUser && (
        <div style={{ ...styles.avatar, backgroundColor: isError ? "var(--ib-danger)" : "var(--ib-accent)" }}>
          {isError ? "!" : "🤖"}
        </div>
      )}

      {/* Bubble */}
      <div
        style={{
          ...styles.bubble,
          maxWidth: bubbleWidth,
          ...(isUser
            ? {}
            : {
                width: bubbleWidth,
                boxSizing: "border-box" as const,
              }),
          ...(isUser
            ? styles.userBubble
            : isError
              ? styles.errorBubble
              : styles.aiBubble),
        }}
      >
        {/* Content with markdown rendering */}
        <div className="chat-message-content" style={styles.content}>
          {renderContentBlocks(t, splitContentIntoBlocks(contentLines))}
        </div>

        {!isUser && !isError && message.plan && message.plan.length > 0 && (
          <div style={styles.planBox}>
            <div style={styles.planTitle}>{t("message.plan")}</div>
            {message.plan.map((p, idx) => {
              const done = (p.status || "").toLowerCase() === "completed";
              const inProgress = message.currentPlan === p.step || (p.status || "").toLowerCase() === "in_progress";
              return (
                <div key={`${p.step}-${idx}`} style={styles.planRow}>
                  <span style={styles.planIcon}>{done ? "✓" : inProgress ? "→" : "•"}</span>
                  <span style={{ ...styles.planStep, opacity: done ? 0.85 : 1 }}>
                    {translatePlanStep(p.step)}
                  </span>
                </div>
              );
            })}
          </div>
        )}

        {/* Timestamp + model + token usage */}
        <div style={{ ...styles.time, ...(isUser ? styles.userTime : {}) }}>
          {message.timestamp.toLocaleTimeString([], {
            hour: "2-digit",
            minute: "2-digit",
          })}
          {!isUser && (message.modelLabel || message.model) && (
            <span style={styles.modelLabel}>
              {" · "}
              {message.modelLabel || message.model}
            </span>
          )}
          {!isUser && message.tokenUsage && (
            <span style={styles.tokenUsage}>
              {" · "}
              {message.tokenUsage.total_tokens > 0
                ? t("message.tokens", { count: message.tokenUsage.total_tokens.toLocaleString() })
                : t("message.tokensEst", {
                    count: message.tokenUsage.query_tokens + message.tokenUsage.answer_tokens,
                  })}
              {message.tokenUsage.llm_calls > 0 &&
                ` · ${t("message.llmCalls", { count: message.tokenUsage.llm_calls })}`}
            </span>
          )}
        </div>
      </div>

      {/* User avatar — omitted to match compact query bubble */}
    </div>
  );
}

const styles: Record<string, React.CSSProperties> = {
  row: {
    display: "flex",
    alignItems: "flex-end",
    gap: "0.5rem",
    marginBottom: "1rem",
    padding: "0 0.5rem",
  },
  avatar: {
    width: "32px",
    height: "32px",
    borderRadius: "50%",
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    fontSize: "0.75rem",
    fontWeight: 700,
    color: "#fff",
    flexShrink: 0,
  },
  bubble: {
    maxWidth: "75%",
    minWidth: 0,
    padding: "0.75rem 1rem",
    borderRadius: "14px",
    lineHeight: 1.45,
    fontSize: "0.92rem",
    position: "relative" as const,
    wordBreak: "break-word" as const,
  },
  userBubble: {
    backgroundColor: "var(--ib-query)",
    color: "#fff",
    borderRadius: "14px",
    borderBottomRightRadius: "4px",
  },
  aiBubble: {
    backgroundColor: "var(--ib-surface)",
    color: "var(--ib-text)",
    border: "1px solid var(--ib-border)",
    borderBottomLeftRadius: "4px",
    boxShadow: "0 1px 2px oklch(20% 0.02 264 / 0.06)",
  },
  errorBubble: {
    backgroundColor: "var(--ib-danger-soft)",
    color: "var(--ib-danger)",
    border: "1px solid oklch(80% 0.08 25)",
    borderBottomLeftRadius: "4px",
  },
  content: {
    whiteSpace: "pre-wrap" as const,
    minWidth: 0,
    width: "100%",
    maxWidth: "100%",
    overflowX: "hidden" as const,
  },
  gallery: {
    marginTop: "0.75rem",
    display: "grid",
    gridTemplateColumns: "repeat(auto-fill, minmax(120px, 1fr))",
    gap: "0.5rem",
  },
  thumbLink: {
    display: "block",
    borderRadius: "10px",
    overflow: "hidden",
    border: "1px solid var(--ib-border)",
    background: "var(--ib-surface-muted)",
  },
  thumbImg: {
    width: "100%",
    height: "100px",
    objectFit: "cover" as const,
    display: "block",
  },
  posterFigureList: {
    marginTop: "0.75rem",
    display: "grid",
    gridTemplateColumns: "repeat(3, minmax(0, 1fr))",
    gap: "0.6rem",
  },
  posterFigureCard: {
    border: "1px solid var(--ib-border)",
    borderRadius: "10px",
    padding: "0.55rem",
    background: "var(--ib-surface-muted)",
  },
  posterFigureTitle: {
    fontSize: "0.75rem",
    fontWeight: 700,
    marginBottom: "0.3rem",
    wordBreak: "break-all" as const,
    color: "var(--ib-text)",
  },
  posterFigureCaption: {
    fontSize: "0.72rem",
    color: "var(--ib-text-secondary)",
    marginBottom: "0.45rem",
  },
  pdfFigureLink: {
    display: "inline-block",
    marginTop: "0.25rem",
    padding: "0.45rem 0.65rem",
    borderRadius: "8px",
    backgroundColor: "var(--ib-accent-soft)",
    border: "1px solid var(--ib-border)",
    color: "var(--ib-accent-strong)",
    fontSize: "0.78rem",
    fontWeight: 600,
    textDecoration: "none",
  },
  time: {
    fontSize: "0.65rem",
    color: "var(--ib-text-muted)",
    marginTop: "0.4rem",
    textAlign: "right" as const,
  },
  userTime: {
    color: "rgba(255, 255, 255, 0.82)",
  },
  modelLabel: {
    color: "var(--ib-text-muted)",
  },
  tokenUsage: {
    color: "var(--ib-text-secondary)",
  },
  sourceLink: {
    color: "var(--ib-accent)",
    textDecoration: "none",
  },
  planBox: {
    marginTop: "0.7rem",
    border: "1px solid var(--ib-border)",
    borderRadius: "10px",
    padding: "0.5rem 0.6rem",
    backgroundColor: "var(--ib-surface-muted)",
  },
  planTitle: {
    fontSize: "0.72rem",
    color: "var(--ib-text-muted)",
    marginBottom: "0.35rem",
    textTransform: "uppercase" as const,
    letterSpacing: "0.4px",
  },
  planRow: {
    display: "flex",
    alignItems: "center",
    gap: "0.4rem",
    fontSize: "0.8rem",
    margin: "0.15rem 0",
    color: "var(--ib-text)",
  },
  planIcon: {
    width: "14px",
    textAlign: "center" as const,
    color: "var(--ib-text-secondary)",
  },
  planStep: {
    flex: 1,
  },
};
