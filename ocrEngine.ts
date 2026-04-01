// ── ocrEngine.ts ─────────────────────────────────────────────────────
// Tesseract.js worker lifecycle, image preprocessing, and address
// extraction for shipping-label OCR. Pure TypeScript — no React.
// ─────────────────────────────────────────────────────────────────────

import { createWorker, Worker } from "tesseract.js";

// ── Singleton worker ────────────────────────────────────────────────
// The WASM binary + eng.traineddata (~4 MB) only loads once per session.
// Every subsequent `recognize` call reuses the warm worker.

let _worker: Worker | null = null;
let _initializing: Promise<Worker> | null = null;

export async function getWorker(): Promise<Worker> {
  if (_worker) return _worker;
  if (_initializing) return _initializing;

  _initializing = (async () => {
    const w = await createWorker("eng");
    _worker = w;
    _initializing = null;
    return w;
  })();

  return _initializing;
}

export async function terminateWorker(): Promise<void> {
  if (_worker) {
    await _worker.terminate();
    _worker = null;
  }
}

// ── Canvas preprocessing ────────────────────────────────────────────
// Shipping labels: typically black text on white, but camera photos add
// glare, angle distortion, plastic wrap reflections, and mixed font
// sizes. This pipeline normalizes the image before Tesseract sees it.
//
// Steps:  scale → grayscale → contrast boost → binarize (threshold)

const OCR_MAX_WIDTH = 1400;
const BINARIZE_THRESHOLD = 145;

export type SourceCropRect = {
  x: number;
  y: number;
  width: number;
  height: number;
};

export function preprocessImageData(canvas: HTMLCanvasElement): HTMLCanvasElement {
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) return canvas;

  // 1. Grayscale + contrast via CSS filter redraw
  //    (works in all modern browsers, GPU-accelerated)
  ctx.filter = "grayscale(100%) contrast(200%)";
  ctx.drawImage(canvas, 0, 0);
  ctx.filter = "none";

  // 2. Binarize — hard black/white threshold
  const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const px = imageData.data;
  for (let i = 0; i < px.length; i += 4) {
    const gray = 0.299 * px[i] + 0.587 * px[i + 1] + 0.114 * px[i + 2];
    const val = gray >= BINARIZE_THRESHOLD ? 255 : 0;
    px[i] = val;
    px[i + 1] = val;
    px[i + 2] = val;
    // alpha untouched
  }
  ctx.putImageData(imageData, 0, 0);

  return canvas;
}

/**
 * Take a video frame (from getUserMedia), scale it, preprocess it,
 * and return the canvas ready for Tesseract.
 */
export function captureAndPreprocess(
  video: HTMLVideoElement,
  cropRect?: SourceCropRect
): HTMLCanvasElement {
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  const safeCrop = normalizeCropRect(cropRect, vw, vh);
  const sourceWidth = safeCrop?.width ?? vw;
  const sourceHeight = safeCrop?.height ?? vh;
  const scale = sourceWidth > OCR_MAX_WIDTH ? OCR_MAX_WIDTH / sourceWidth : 1;

  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(sourceWidth * scale));
  canvas.height = Math.max(1, Math.round(sourceHeight * scale));

  const ctx = canvas.getContext("2d", { willReadFrequently: true })!;
  if (safeCrop) {
    ctx.drawImage(
      video,
      safeCrop.x,
      safeCrop.y,
      safeCrop.width,
      safeCrop.height,
      0,
      0,
      canvas.width,
      canvas.height
    );
  } else {
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  }

  return preprocessImageData(canvas);
}

function normalizeCropRect(
  cropRect: SourceCropRect | undefined,
  maxWidth: number,
  maxHeight: number
): SourceCropRect | null {
  if (!cropRect) return null;

  const x = clamp(Math.round(cropRect.x), 0, maxWidth - 1);
  const y = clamp(Math.round(cropRect.y), 0, maxHeight - 1);
  const width = clamp(Math.round(cropRect.width), 1, maxWidth - x);
  const height = clamp(Math.round(cropRect.height), 1, maxHeight - y);

  return { x, y, width, height };
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(Math.max(value, min), max);
}

// ── OCR recognition ─────────────────────────────────────────────────

export type OcrResult = {
  raw: string;
  confidence: number;
  address: string | null;
};

export async function recognizeFromCanvas(canvas: HTMLCanvasElement): Promise<OcrResult> {
  const worker = await getWorker();
  const { data } = await worker.recognize(canvas);
  const address = extractAddress(data.text);
  return {
    raw: data.text,
    confidence: Math.round(data.confidence),
    address,
  };
}

// ── Address extraction ──────────────────────────────────────────────
// Shipping labels contain a lot of noise: tracking numbers, carrier
// names, weight, service class, barcodes-as-text, etc. We want to
// pull out just the *recipient* delivery address.
//
// Strategy:
//   1. Find a "SHIP TO" / "DELIVER TO" anchor (skips sender block)
//   2. From that anchor, look for a street line (starts with digits)
//   3. Collect lines until we hit a state + zip pattern
//   4. Fallback: scan entire text for street + state/zip combo

// Noise lines to skip
const NOISE_RE =
  /^(tracking|trk|usps|ups|fedex|dhl|amazon|priority|first.class|parcel|media|weight|lbs|oz|pkg|ref|po\s*box|return\s+to|from:|origin|ship\s*date|service|class|postage|delivery\s+confirm|dc\s*#|expected)/i;

const SHIP_TO_RE = /ship\s*to|deliver\s*to|recipient|dest(ination)?/i;
const STREET_RE = /^\d+\s+[A-Za-z]/;
const STATE_ZIP_RE = /\b[A-Z]{2}\s+\d{5}(-\d{4})?\s*$/;
const INLINE_ADDR_RE = /\d+\s+[A-Za-z].*\b[A-Z]{2}\s+\d{5}/;

function extractAddress(ocrText: string): string | null {
  const lines = ocrText
    .split(/\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 2);

  // ── Pass 1: anchored extraction (after SHIP TO) ───────────────
  const anchorIdx = lines.findIndex((l) => SHIP_TO_RE.test(l));
  if (anchorIdx >= 0) {
    const result = scanForAddress(lines, anchorIdx + 1);
    if (result) return result;
  }

  // ── Pass 2: unanchored — scan entire text ─────────────────────
  const result = scanForAddress(lines, 0);
  if (result) return result;

  // ── Pass 3: look for a single line containing a full address ──
  for (const line of lines) {
    if (INLINE_ADDR_RE.test(line) && !NOISE_RE.test(line)) {
      return cleanExtracted(line);
    }
  }

  return null;
}

function scanForAddress(lines: string[], startIdx: number): string | null {
  for (let i = startIdx; i < lines.length; i++) {
    const line = lines[i];
    if (NOISE_RE.test(line)) continue;
    if (!STREET_RE.test(line)) continue;

    // Found a street line — collect until state+zip
    const parts: string[] = [line];
    for (let j = i + 1; j < Math.min(i + 5, lines.length); j++) {
      if (NOISE_RE.test(lines[j])) continue;
      parts.push(lines[j]);
      if (STATE_ZIP_RE.test(lines[j])) {
        return cleanExtracted(parts.join(", "));
      }
    }

    // Maybe street + city/state/zip were on fewer lines
    const joined = parts.join(", ");
    if (STATE_ZIP_RE.test(joined)) {
      return cleanExtracted(joined);
    }
  }
  return null;
}

function cleanExtracted(raw: string): string {
  return raw
    .replace(/\s{2,}/g, " ")
    .replace(/,\s*,/g, ",")
    .replace(/^[,\s]+|[,\s]+$/g, "")
    .trim();
}
