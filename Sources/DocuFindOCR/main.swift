// docufind-ocr: high-throughput native macOS media helper using Vision, ImageIO, and PDFKit.
// Processes requests concurrently across CPU cores (preserving request "id" when supplied):
//   {"id": "1", "kind": "image", "path": "…"}                       -> {"id": "1", "text": "…"}
//   {"id": "2", "kind": "image_prepare", "path": "…", "maxSide": 768}
//       -> hardware-subsampled ImageIO decode + Vision OCR in one pass:
//          {"id": "2", "origWidth": W, "origHeight": H, "width": w, "height": h, "rgb": "<base64>", "text": "…"}
//   {"id": "3", "kind": "pdf", "path": "…", "page": 3}              -> {"id": "3", "text": "…"}
//   {"id": "4", "kind": "pdf_extract", "path": "…"}                 -> {"id": "4", "pages": ["…", …]}
import CoreGraphics
import Foundation
import ImageIO
import PDFKit
import Vision

/// Longest side for Vision text recognition.
let ocrMaxSide: CGFloat = 2048

struct Failure: Error {
    let message: String
    init(_ message: String) { self.message = message }
}

func recognize(_ image: CGImage, fast: Bool = false) throws -> String {
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = fast ? .fast : .accurate
    request.usesLanguageCorrection = !fast
    if #available(macOS 13.0, *) { request.automaticallyDetectsLanguage = true }
    try VNImageRequestHandler(cgImage: image, options: [:]).perform([request])
    let lines = (request.results ?? []).compactMap { observation -> (CGRect, String)? in
        guard let candidate = observation.topCandidates(1).first, candidate.confidence >= 0.3 else { return nil }
        return (observation.boundingBox, candidate.string)
    }
    guard !lines.isEmpty else { return "" }
    return lines.sorted { a, b in
        abs(a.0.midY - b.0.midY) > 0.01 ? a.0.midY > b.0.midY : a.0.minX < b.0.minX
    }.map(\.1).joined(separator: "\n")
}

/// Fast-first Vision OCR for general photos: runs lightweight .fast pass first, and only runs
/// .accurate when text is actually present (skips full accurate OCR on text-free nature/portrait photos!).
func recognizeSmart(_ image: CGImage) throws -> String {
    let quick = try recognize(image, fast: true)
    if quick.trimmingCharacters(in: .whitespacesAndNewlines).count < 2 {
        return ""
    }
    return try recognize(image, fast: false)
}

func originalDimensions(_ source: CGImageSource) -> (Int, Int) {
    guard let props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any] else {
        return (0, 0)
    }
    var w = props[kCGImagePropertyPixelWidth] as? Int ?? 0
    var h = props[kCGImagePropertyPixelHeight] as? Int ?? 0
    // EXIF orientations 5–8 swap width and height
    if let orientation = props[kCGImagePropertyOrientation] as? Int, orientation >= 5 && orientation <= 8 {
        swap(&w, &h)
    }
    return (w, h)
}

func imageText(_ url: URL) throws -> String {
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else {
        throw Failure("This picture can't be opened.")
    }
    let options: [CFString: Any] = [
        kCGImageSourceCreateThumbnailFromImageAlways: true,
        kCGImageSourceCreateThumbnailWithTransform: true,
        kCGImageSourceThumbnailMaxPixelSize: ocrMaxSide,
    ]
    guard let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) else {
        throw Failure("This picture can't be decoded.")
    }
    guard image.width >= 48, image.height >= 24 else { return "" }
    return try recognizeSmart(image)
}

/// Decodes any image format (including HEIC/HEIF/RAW/JPEG/PNG/WebP/TIFF) via hardware ImageIO
/// directly into an RGB byte buffer at model size, plus fast-screened Vision OCR.
func imagePrepare(_ url: URL, targetWidth: Int?, targetHeight: Int?, maxSide: CGFloat, doOCR: Bool) throws -> [String: Any] {
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else {
        throw Failure("This picture can't be opened.")
    }
    let (origW, origH) = originalDimensions(source)
    // Decode once at OCR resolution if OCR requested, otherwise directly at model thumbnail size
    let decodeMax = doOCR ? max(maxSide, 1600) : maxSide
    let thumbOpts: [CFString: Any] = [
        kCGImageSourceCreateThumbnailFromImageAlways: true,
        kCGImageSourceCreateThumbnailWithTransform: true,
        kCGImageSourceThumbnailMaxPixelSize: decodeMax,
    ]
    guard let decoded = CGImageSourceCreateThumbnailAtIndex(source, 0, thumbOpts as CFDictionary) else {
        throw Failure("This picture can't be decoded.")
    }
    let actualOrigW = origW > 0 ? origW : decoded.width
    let actualOrigH = origH > 0 ? origH : decoded.height

    // Render to exact target RGB dimensions in CoreGraphics
    let dstW: Int
    let dstH: Int
    if let tw = targetWidth, let th = targetHeight, tw > 0, th > 0 {
        dstW = tw
        dstH = th
    } else {
        let scale = min(1.0, maxSide / CGFloat(max(decoded.width, decoded.height, 1)))
        dstW = max(1, Int((CGFloat(decoded.width) * scale).rounded()))
        dstH = max(1, Int((CGFloat(decoded.height) * scale).rounded()))
    }

    let bytesPerRow = dstW * 4
    var rgba = Data(count: bytesPerRow * dstH)
    let ok: Bool = rgba.withUnsafeMutableBytes { rawBuf in
        guard let base = rawBuf.baseAddress,
              let ctx = CGContext(
                  data: base,
                  width: dstW,
                  height: dstH,
                  bitsPerComponent: 8,
                  bytesPerRow: bytesPerRow,
                  space: CGColorSpaceCreateDeviceRGB(),
                  bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
              ) else { return false }
        ctx.interpolationQuality = .high
        ctx.draw(decoded, in: CGRect(x: 0, y: 0, width: dstW, height: dstH))
        return true
    }
    guard ok else { throw Failure("This picture can't be resized.") }

    // Pack RGBA -> tightly packed RGB (3 bytes/pixel)
    let pixelCount = dstW * dstH
    var rgb = Data(count: pixelCount * 3)
    rgba.withUnsafeBytes { srcRaw in
        rgb.withUnsafeMutableBytes { dstRaw in
            let s = srcRaw.bindMemory(to: UInt8.self)
            let d = dstRaw.bindMemory(to: UInt8.self)
            var si = 0
            var di = 0
            for _ in 0..<pixelCount {
                d[di] = s[si]
                d[di + 1] = s[si + 1]
                d[di + 2] = s[si + 2]
                si += 4
                di += 3
            }
        }
    }

    let text: String
    if doOCR && decoded.width >= 48 && decoded.height >= 24 {
        text = (try? recognizeSmart(decoded)) ?? ""
    } else {
        text = ""
    }

    return [
        "origWidth": actualOrigW,
        "origHeight": actualOrigH,
        "width": dstW,
        "height": dstH,
        "rgb": rgb.base64EncodedString(),
        "text": text,
    ]
}

func renderPDFPage(_ page: PDFPage) throws -> CGImage {
    let bounds = page.bounds(for: .mediaBox)
    let scale = min(4, ocrMaxSide / max(bounds.width, bounds.height, 1))
    let width = Int(bounds.width * scale)
    let height = Int(bounds.height * scale)
    guard width > 0, height > 0,
          let context = CGContext(
              data: nil,
              width: width,
              height: height,
              bitsPerComponent: 8,
              bytesPerRow: 0,
              space: CGColorSpaceCreateDeviceRGB(),
              bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
          ) else {
        throw Failure("This page can't be drawn.")
    }
    context.setFillColor(CGColor(gray: 1, alpha: 1))
    context.fill(CGRect(x: 0, y: 0, width: width, height: height))
    context.scaleBy(x: scale, y: scale)
    context.translateBy(x: -bounds.minX, y: -bounds.minY)
    page.draw(with: .mediaBox, to: context)
    guard let image = context.makeImage() else { throw Failure("This page can't be drawn.") }
    return image
}

func pdfPageText(_ url: URL, page number: Int) throws -> String {
    guard let document = PDFDocument(url: url) else { throw Failure("This PDF can't be opened.") }
    guard document.isLocked == false else { throw Failure("This PDF is locked with a password.") }
    guard number >= 1, number <= document.pageCount, let page = document.page(at: number - 1) else {
        throw Failure("This page doesn't exist.")
    }
    let image = try renderPDFPage(page)
    return try recognize(image, fast: false)
}

/// Extracts text for every page of a PDF natively via PDFKit (10–20x faster than pypdf),
/// falling back to Vision OCR for scanned pages (< 20 non-whitespace chars).
func pdfExtractAll(_ url: URL) throws -> [String] {
    guard let document = PDFDocument(url: url) else { throw Failure("This PDF can't be opened.") }
    guard document.isLocked == false else { throw Failure("Password-protected PDF; unlock it before indexing.") }
    let count = document.pageCount
    if count == 0 { return [] }
    var results = Array(repeating: "", count: count)
    var scannedIndices: [Int] = []
    for i in 0..<count {
        let text = document.page(at: i)?.string ?? ""
        if text.trimmingCharacters(in: .whitespacesAndNewlines).count < 20 {
            scannedIndices.append(i)
            results[i] = text
        } else {
            results[i] = text
        }
    }
    // Render scanned pages on the owning thread (PDFKit isn't thread-safe across pages),
    // then run Vision OCR concurrently across cores.
    if !scannedIndices.isEmpty {
        var rendered: [(Int, CGImage)] = []
        rendered.reserveCapacity(scannedIndices.count)
        for idx in scannedIndices {
            if let page = document.page(at: idx), let img = try? renderPDFPage(page) {
                rendered.append((idx, img))
            }
        }
        let lock = NSLock()
        DispatchQueue.concurrentPerform(iterations: rendered.count) { k in
            autoreleasepool {
                let (pageIdx, img) = rendered[k]
                if let ocr = try? recognize(img, fast: false), !ocr.isEmpty {
                    lock.lock()
                    results[pageIdx] = ocr
                    lock.unlock()
                }
            }
        }
    }
    return results
}

let outputLock = NSLock()

func reply(_ object: [String: Any]) {
    guard var data = try? JSONSerialization.data(withJSONObject: object) else { return }
    data.append(10)
    outputLock.lock()
    FileHandle.standardOutput.write(data)
    outputLock.unlock()
}

if CommandLine.arguments.contains("--capabilities") {
    reply(["caps": ["image_prepare", "pdf_extract"]])
    exit(0)
}

let maxConcurrent = max(2, min(ProcessInfo.processInfo.activeProcessorCount, 8))
let workerQueue = DispatchQueue(label: "docufind.ocr.workers", qos: .userInitiated, attributes: .concurrent)
let semaphore = DispatchSemaphore(value: maxConcurrent)
let group = DispatchGroup()

while let line = readLine(strippingNewline: true) {
    if line.isEmpty { continue }
    semaphore.wait()
    group.enter()
    workerQueue.async {
        defer {
            semaphore.signal()
            group.leave()
        }
        autoreleasepool {
            guard let data = line.data(using: .utf8),
                  let request = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let path = request["path"] as? String else {
                reply(["text": "", "error": "Each request needs a path."])
                return
            }
            let reqId = request["id"]
            var response: [String: Any] = [:]
            if let reqId { response["id"] = reqId }
            let url = URL(fileURLWithPath: path)
            do {
                switch request["kind"] as? String {
                case "pdf":
                    response["text"] = try pdfPageText(url, page: request["page"] as? Int ?? 1)
                case "pdf_extract":
                    response["pages"] = try pdfExtractAll(url)
                case "image_prepare":
                    let maxSide = CGFloat((request["maxSide"] as? NSNumber)?.doubleValue ?? 768.0)
                    let tw = request["width"] as? Int
                    let th = request["height"] as? Int
                    let doOCR = (request["ocr"] as? Bool) ?? true
                    let prepared = try imagePrepare(url, targetWidth: tw, targetHeight: th, maxSide: maxSide, doOCR: doOCR)
                    for (k, v) in prepared { response[k] = v }
                default:
                    response["text"] = try imageText(url)
                }
            } catch let failure as Failure {
                response["text"] = ""
                response["error"] = failure.message
            } catch {
                response["text"] = ""
                response["error"] = error.localizedDescription
            }
            reply(response)
        }
    }
}

group.wait()
