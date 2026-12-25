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

    struct Hit {
        var index: Int
        var score: Float
        var cell: Int?   // 槽位编号（p_4 中给出）
        var rect: CGRect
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

    /// 识别：输入一帧，返回命中的牌。原始实现细节未完全还原，这里返回三个输出的原始信息。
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

    /// 面向上层的最小识别入口（输入一帧，输出各张牌的点/花色字符串）。
    func recognize(buffer: CVPixelBuffer) -> [String] {
        var outs: [String: MLMultiArray] = [:]
        if let err = predict(outputs: &outs, buffer: buffer) {
            return ["错误: \(err)"]
        }
        return outs.map { key, array in
            "\(key): shape=\(array.shape.map { $0.intValue }) count=\(array.count) first=\(array[0].floatValue)"
        }
    }

    /// 自检：加载模型（并尝试 9 个 AAAA 模型），报告结果。用于模拟器/真机验证。
    func selfTest() -> [String] {
        var lines: [String] = []
        if let err = load() {
            lines.append(err)
        } else {
            lines.append("A167M 模型加载成功")
        }
        // 额外 9 个 AAAA 模型（ExtraModelRunner）
        let extra = ExtraModelRunner.shared.loadAll()
        lines.append(extra ?? "9 个 AAAA 模型全部加载成功")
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
            }
        }
        return lines
    }
}
