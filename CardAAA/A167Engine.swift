import Foundation
import CoreML
import CoreVideo
import CoreImage
import UIKit

// MARK: - QJP1 解包器（格式来自 tools/unpack_qjp.py 的逆向）
// QJP1 文件格式：
//   magic        4 bytes  "QJP1"
//   header length 4 bytes 小端 uint32
//   header        JSON（UTF-8），内容为 {"files":[{name,offset,length},...]}
//   数据区        按 offset 顺序排列的文件内容

struct QJPHeader: Codable {
    struct Entry: Codable {
        let path: String
        let off: Int
        let len: Int
    }
    let files: [Entry]
}

enum QJPError: Error {
    case badMagic
    case badHeader
    case outOfRange(String)
}

enum QJPUnpacker {
    /// 解包 QJP1 容器到目标目录，返回目标目录。
    @discardableResult
    static func unpack(packURL: URL, into directory: URL) throws -> URL {
        let data = try Data(contentsOf: packURL)
        guard data.count >= 8 else { throw QJPError.badHeader }
        guard data.prefix(4) == "QJP1".data(using: .ascii) else { throw QJPError.badMagic }

        let headerLen = Int(data.subdata(in: 4..<8).withUnsafeBytes { $0.load(as: UInt32.self) }.littleEndian)
        guard headerLen > 0, 8 + headerLen <= data.count else { throw QJPError.badHeader }

        let headerData = data.subdata(in: 8..<(8 + headerLen))
        let header = try JSONDecoder().decode(QJPHeader.self, from: headerData)

        let fm = FileManager.default
        try fm.createDirectory(at: directory, withIntermediateDirectories: true, attributes: nil)
        let base = 8 + headerLen
        let payloadCount = data.count - base

        for entry in header.files {
            guard !entry.path.hasPrefix("/"), !entry.path.contains("\\") else {
                throw QJPError.outOfRange(entry.path)
            }
            let parts = entry.path.split(separator: "/", omittingEmptySubsequences: false)
            guard parts.allSatisfy({ !$0.isEmpty && $0 != ".." }) else {
                throw QJPError.outOfRange(entry.path)
            }
            let start = entry.off
            let end = start + entry.len
            guard start >= 0, entry.len >= 0, end <= payloadCount else {
                throw QJPError.outOfRange(entry.path)
            }
            let dst = directory.appendingPathComponent(entry.path)
            try fm.createDirectory(at: dst.deletingLastPathComponent(), withIntermediateDirectories: true, attributes: nil)
            try data.subdata(in: (base + start)..<(base + end)).write(to: dst, options: .atomic)
        }
        return directory
    }
}

// MARK: - A167Engine（对应原 CardShuffler 的 A167Engine）

final class A167Engine {

    static let shared = A167Engine()

    /// 一次检测命中。字段顺序/含义来自对 CardShuffler 的 A167Engine.recognize 反汇编：
    /// Hit 大小 32 字节 = score(Float) + classIndex(Int) + cx,cy,w,h(各 Float)。
    /// 坐标已归一化（0..1）：cx = (sigmoid(tx) + gridX) / gridSize，w = anchorW * sigmoid(tw) / 160。
    struct Hit {
        var score: Float
        var classIndex: Int
        var cx: Float
        var cy: Float
        var w: Float
        var h: Float

        /// 左上角与右下角（归一化）。
        var rect: CGRect {
            CGRect(x: CGFloat(cx - w / 2), y: CGFloat(cy - h / 2), width: CGFloat(w), height: CGFloat(h))
        }
    }

    /// 三个输出头（p_1/p_2/p_4）各自 3 个锚框，数值来自 A167Engine.init 的常量表。
    /// 键为网格边长（p_1=20×20，p_4=10×10，p_2=5×5）。
    static let anchorsByGrid: [Int: [(w: Float, h: Float)]] = [
        5: [(178.1, 345.9), (236.6, 255.7), (270.5, 370.9)],
        10: [(182.5, 332.7), (238.8, 281.2), (198.5, 241.6)],
        20: [(153.8, 248.0), (188.6, 275.3), (199.3, 241.5)]
    ]

    /// 反汇编中的阈值常数：objectness 0.05、confidence 0.08、NMS IoU 0.45、最多保留 8 个。
    static let objectnessThreshold: Float = 0.05
    static let confidenceThreshold: Float = 0.08
    static let nmsThreshold: Float = 0.45
    static let maxHits = 8
    /// 模型输入边长（x_3 为 160×160）。
    static let inputSize: Float = 160.0
    /// 每个锚框通道数：4 框 + 1 objectness + 80 类。
    static let channelsPerAnchor = 85
    static let classCount = 80
    static let anchorCount = 3

    /// 80 类标签表（还原自 CardShuffler 的 A167Engine.slotNames 静态初始化）：
    /// 4 个花色（S 黑桃 / H 红桃 / C 梅花 / D 方块）× 13 个点数（A,2..10,J,Q,K）= 52 项，
    /// 后接 4 个特殊槽位 XW/DW/GG/TY，共 56 项；数组容量 80，其余为占位。
    static let classNames: [String] = {
        let ranks = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]
        let suits = ["S", "H", "C", "D"]
        var names: [String] = []
        names.reserveCapacity(80)
        for s in suits {
            for r in ranks { names.append(s + r) }
        }
        names.append(contentsOf: ["XW", "DW", "GG", "TY"])
        return names
    }()

    /// 把模型输出的类别下标映射为牌名（如 "S"+"A" → "SA"）；越界返回原始下标文本。
    static func className(for index: Int) -> String {
        if index >= 0 && index < classNames.count { return classNames[index] }
        return "#\(index)"
    }

    private var model: MLModel?
    private let ciContext = CIContext()
    private let lock = NSLock()
    private var loaded = false

    private init() {}

    /// 解包目录（Caches/A167M.mlmodelc 形态）。
    private func unpackedModelDir() -> URL? {
        let fm = FileManager.default
        let caches = try? fm.url(for: .cachesDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
        guard let base = caches else { return nil }
        let dir = base.appendingPathComponent("A167M.mlmodelc")
        let marker = base.appendingPathComponent("A167M.mlmodelc.ok")
        if fm.fileExists(atPath: marker.path) && fm.fileExists(atPath: dir.appendingPathComponent("coremldata.bin").path) {
            return dir
        }
        // 从 qj_a167m.pack 解包（Xcode 把 Data 作为 folder reference 塞进 bundle，文件在 Data/ 下）
        let pack = Bundle.main.url(forResource: "qj_a167m", withExtension: "pack")
            ?? Bundle.main.url(forResource: "qj_a167m", withExtension: "pack", subdirectory: "Data")
        guard let packURL = pack,
              (try? QJPUnpacker.unpack(packURL: packURL, into: dir)) != nil else {
            return nil
        }
        try? "ok".data(using: .utf8)?.write(to: marker)
        return dir
    }

    /// 找 A167M 模型目录：优先 bundle 里的 A167M.mlmodelc（可能在 Models/ 子目录），否则解包 pack。
    private func modelDir() -> URL? {
        let fm = FileManager.default
        let candidates = [
            Bundle.main.bundleURL.appendingPathComponent("A167M.mlmodelc"),
            Bundle.main.bundleURL.appendingPathComponent("Models/A167M.mlmodelc")
        ]
        for bundleDir in candidates {
            if fm.fileExists(atPath: bundleDir.appendingPathComponent("coremldata.bin").path) {
                return bundleDir
            }
        }
        return unpackedModelDir()
    }

    /// 加载模型。返回 nil 表示成功，否则返回错误描述。
    @discardableResult
    func load() -> String? {
        lock.lock()
        defer { lock.unlock() }
        if loaded { return nil }
        guard let dir = modelDir() else {
            return "找不到 A167M 模型（bundle 无 A167M.mlmodelc，且 qj_a167m.pack 解包失败）"
        }
        do {
            let config = MLModelConfiguration()
            if #available(iOS 12.0, *) {
                config.computeUnits = .all
            }
            let m = try MLModel(contentsOf: dir, configuration: config)
            model = m
            loaded = true
            return nil
        } catch {
            return "模型加载失败: \(error)"
        }
    }

    /// 把任意 CVPixelBuffer 缩放到 160×160 的 RGB pixel buffer（输入特征 x_3 要求 160×160 RGB）。
    func make160(from buffer: CVPixelBuffer) -> CVPixelBuffer? {
        let ci = CIImage(cvPixelBuffer: buffer)
        let w = ci.extent.width
        let h = ci.extent.height
        guard w > 0, h > 0 else { return nil }
        let scale = min(160.0 / w, 160.0 / h)
        let nw = w * scale
        let nh = h * scale
        let translated = ci.transformed(by: CGAffineTransform(translationX: (160.0 - nw) / 2, y: (160.0 - nh) / 2))
        let scaled = translated.transformed(by: CGAffineTransform(scaleX: scale, y: scale))

        var out: CVPixelBuffer?
        let attrs: [CFString: Any] = [
            kCVPixelBufferPixelFormatTypeKey: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey: 160,
            kCVPixelBufferHeightKey: 160,
            kCVPixelBufferIOSurfacePropertiesKey: [:] as [String: Any]
        ]
        CVPixelBufferCreate(kCFAllocatorDefault, 160, 160, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &out)
        guard let dst = out else { return nil }
        ciContext.render(scaled, to: dst, bounds: CGRect(x: 0, y: 0, width: 160, height: 160), colorSpace: CGColorSpaceCreateDeviceRGB())
        return dst
    }

    /// 识别：输入一帧，返回命中的牌。
    func predict(outputs: inout [String: MLMultiArray], buffer: CVPixelBuffer) -> String? {
        if let err = load() { return err }
        guard let model = model, let input = make160(from: buffer) else { return "预处理失败" }
        do {
            let featureValue = MLFeatureValue(pixelBuffer: input)
            let provider = try MLDictionaryFeatureProvider(dictionary: ["x_3": featureValue])
            let pred = try model.prediction(from: provider)
            for name in ["p_2", "p_4", "p_1"] {
                if let v = pred.featureValue(for: name)?.multiArrayValue {
                    outputs[name] = v
                }
            }
            return nil
        } catch {
            return "推理失败: \(error)"
        }
    }

    /// 面向上层的最小识别入口（输入一帧，输出各张牌的检测命中）。
    func recognize(buffer: CVPixelBuffer) -> [Hit] {
        var outs: [String: MLMultiArray] = [:]
        if let err = predict(outputs: &outs, buffer: buffer) {
            print("[A167Engine] 识别失败: \(err)")
            return []
        }
        return decode(outputs: outs)
    }

    /// 带 face 二次确认的识别：每个命中框裁剪出来后用 face 模型（96×144）分类，
    /// 若 face 结果通过阈值（0.55）则用 face 牌名覆盖 classIndex 对应的标签。
    func recognizeWithFace(buffer: CVPixelBuffer) -> [(className: String, score: Float, hit: Hit)] {
        let hits = recognize(buffer: buffer)
        if hits.isEmpty { return [] }
        let w = Double(CVPixelBufferGetWidth(buffer))
        let h = Double(CVPixelBufferGetHeight(buffer))
        var out: [(String, Float, Hit)] = []
        for hit in hits {
            let rect = CGRect(x: Double(hit.rect.minX) * w, y: Double(hit.rect.minY) * h,
                              width: Double(hit.rect.width) * w, height: Double(hit.rect.height) * h)
            var name = A167Engine.className(for: hit.classIndex)
            if let face = AuxModelRunner.shared.faceClassify(buffer: buffer, rect: rect) {
                name = face.name
            }
            out.append((name, hit.score, hit))
        }
        return out
    }

    /// 把三个输出头解码成 Hit 列表。
    /// 结构对应 A167Engine.recognize() 的反汇编：
    ///   - p_1: [1, 255, 20, 20]，p_4: [1, 255, 10, 10]，p_2: [1, 255, 5, 5]
    ///   - 255 = 3 锚框 × 85 通道（4 框 + 1 objectness + 80 类）
    ///   - 对每个网格、每个锚框：objectness = sigmoid(t0)；conf = objectness * sigmoid(classScore)；
    ///     先按 objectness 0.05 过滤，再对 80 类取最大，若 conf > 0.08 则成为一个候选；
    ///     框中心 = (sigmoid(tx) + gx) / grid，宽高 = anchorW * sigmoid(tw) / 160（归一化）；
    ///   - 按 conf 降序、按类别做 IoU 0.45 的 NMS，最多保留 8 个命中。
    func decode(outputs: [String: MLMultiArray]) -> [Hit] {
        var candidates: [Hit] = []
        // 三个输出头与各自网格大小的对应关系（网格越大、锚框越小）。
        let heads: [(name: String, grid: Int)] = [("p_1", 20), ("p_4", 10), ("p_2", 5)]
        for head in heads {
            guard let arr = outputs[head.name] else { continue }
            let grid = head.grid
            guard let anchors = A167Engine.anchorsByGrid[grid] else { continue }
            let shape = arr.shape.map { $0.intValue }
            let strides = arr.strides.map { $0.intValue }
            // CoreML 的输出可能是 [1,255,grid,grid] 或 [255,grid,grid]；统一成 (channel, y, x) 的步长。
            let channelStride: Int
            let yStride: Int
            let xStride: Int
            if shape.count == 4 && shape[0] == 1 && shape[1] == A167Engine.anchorCount * A167Engine.channelsPerAnchor {
                channelStride = strides[1]; yStride = strides[2]; xStride = strides[3]
            } else if shape.count == 3 && shape[0] == A167Engine.anchorCount * A167Engine.channelsPerAnchor {
                channelStride = strides[0]; yStride = strides[1]; xStride = strides[2]
            } else {
                continue
            }
            guard shape.last == grid else { continue }
            let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: arr.count)

            for a in 0..<A167Engine.anchorCount {
                let anchorBase = a * A167Engine.channelsPerAnchor
                let (aw, ah) = anchors[a]
                for gy in 0..<grid {
                    for gx in 0..<grid {
                        let base = anchorBase * channelStride + gy * yStride + gx * xStride
                        let objectness = sigmoid(ptr[base + 4 * channelStride])
                        if objectness < A167Engine.objectnessThreshold { continue }

                        // 在 80 个类别里取最大分数。
                        var bestClass = 0
                        var bestScore = -Float.greatestFiniteMagnitude
                        for c in 0..<A167Engine.classCount {
                            let raw = ptr[base + (5 + c) * channelStride]
                            if raw > bestScore {
                                bestScore = raw
                                bestClass = c
                            }
                        }
                        let clsProb = sigmoid(bestScore)
                        let conf = objectness * clsProb
                        if conf < A167Engine.confidenceThreshold { continue }

                        let tx = ptr[base + 0 * channelStride]
                        let ty = ptr[base + 1 * channelStride]
                        let tw = ptr[base + 2 * channelStride]
                        let th = ptr[base + 3 * channelStride]

                        let cx = (sigmoid(tx) + Float(gx)) / Float(grid)
                        let cy = (sigmoid(ty) + Float(gy)) / Float(grid)
                        let w = aw * sigmoid(tw) / A167Engine.inputSize
                        let h = ah * sigmoid(th) / A167Engine.inputSize
                        candidates.append(Hit(score: conf, classIndex: bestClass, cx: cx, cy: cy, w: w, h: h))
                    }
                }
            }
        }

        // 按置信度降序。
        candidates.sort { $0.score > $1.score }

        // 同类 NMS（IoU 阈值 0.45），最多保留 8 个。
        var kept: [Hit] = []
        for cand in candidates {
            if kept.count >= A167Engine.maxHits { break }
            var overlaps = false
            for k in kept {
                if k.classIndex == cand.classIndex && iou(k, cand) > A167Engine.nmsThreshold {
                    overlaps = true
                    break
                }
            }
            if !overlaps { kept.append(cand) }
        }
        return kept
    }

    private func sigmoid(_ x: Float) -> Float {
        1.0 / (1.0 + expf(-x))
    }

    private func iou(_ a: Hit, _ b: Hit) -> Float {
        let ax1 = a.cx - a.w / 2, ay1 = a.cy - a.h / 2
        let ax2 = a.cx + a.w / 2, ay2 = a.cy + a.h / 2
        let bx1 = b.cx - b.w / 2, by1 = b.cy - b.h / 2
        let bx2 = b.cx + b.w / 2, by2 = b.cy + b.h / 2
        let ix = max(0, min(ax2, bx2) - max(ax1, bx1))
        let iy = max(0, min(ay2, by2) - max(ay1, by1))
        let inter = ix * iy
        let union = a.w * a.h + b.w * b.h - inter
        return union > 0 ? inter / union : 0
    }

    /// 自检：加载模型（并尝试 9 个 AAAA 模型），报告结果。用于模拟器/真机验证。
    func selfTest() -> [String] {
        var lines: [String] = []
        if let err = load() {
            lines.append(err)
        } else {
            lines.append("A167M 模型加载成功")
        }
        // 额外 9 个 AAAA 模型（ExtraModelRunner）与 4 个 CardShuffler 原生辅助模型（AuxModelRunner）
        let extra = ExtraModelRunner.shared.loadAll()
        lines.append(extra ?? "9 个 AAAA 模型全部加载成功")
        let aux = AuxModelRunner.shared.selfTest()
        lines.append(contentsOf: aux)
        if let model = model {
            let ins = model.modelDescription.inputDescriptionsByName.keys.sorted()
            let outs = model.modelDescription.outputDescriptionsByName.keys.sorted()
            lines.append("输入: \(ins.joined(separator: ", "))")
            lines.append("输出: \(outs.joined(separator: ", "))")
            // 用一张灰色 160x160 缓冲试跑
            var pb: CVPixelBuffer?
            CVPixelBufferCreate(kCFAllocatorDefault, 160, 160, kCVPixelFormatType_32BGRA, nil, &pb)
            if let pb = pb, let err = {
                var o: [String: MLMultiArray] = [:]
                return predict(outputs: &o, buffer: pb)
            }() {
                lines.append("试跑报错: \(err)")
            } else {
                lines.append("试跑完成（无错误）")
                lines.append("解码自检: \(decodeSelfTest())")
            }
        }
        return lines
    }

    /// 用构造的输出验证 decode()：在 p_1 的网格(3,4)、锚框 0、类别 7 上放一个高分候选。
    private func decodeSelfTest() -> String {
        do {
            // 构造 p_1 形状 [1,255,20,20] 的 MLMultiArray，全部填低分。
            let desc = try MLMultiArray(shape: [1, 255, 20, 20], dataType: .float32)
            let count = desc.count
            let p = desc.dataPointer.bindMemory(to: Float.self, capacity: count)
            for i in 0..<count { p[i] = -10 }
            // 锚框 0 的通道 4（objectness）= 5.0；通道 5+7（类别 7）= 6.0；tx/ty/tw/th = 0。
            let strides = desc.strides.map { $0.intValue }
            func idx(_ c: Int, _ y: Int, _ x: Int) -> Int { c * strides[1] + y * strides[2] + x * strides[3] }
            p[idx(4, 3, 4)] = 5.0
            p[idx(5 + 7, 3, 4)] = 6.0
            let hits = decode(outputs: ["p_1": desc])
            guard let h = hits.first else { return "decode 无输出（失败）" }
            let cxOK = abs(h.cx - (0.5 + 4.0) / 20.0) < 0.001
            let cyOK = abs(h.cy - (0.5 + 3.0) / 20.0) < 0.001
            return "命中 \(hits.count) 个, 类别=\(A167Engine.className(for: h.classIndex))(\(h.classIndex)), conf=\(String(format: "%.2f", h.score)), 坐标\(cxOK && cyOK ? "正确" : "异常")"
        } catch {
            return "构造失败: \(error)"
        }
    }
}
