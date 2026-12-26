import Foundation
import CoreML
import CoreVideo
import CoreImage

/// CardShuffler 原生的 4 个辅助模型的加载与推理：
///   fan          Color 640×640 → [1,5,8400] Float16  （牌面/牌框检测，YOLO 头）
///   face         Color 96×144  → [1,52] Float16       （52 类牌面分类）
///   corner_rank  Float32 [1,1,64,64] glyph → [1,14]   （角标点数，14 类含 neg）
///   special      Color 96×128  → [1,5] Float32        （特殊牌面 5 类）
/// 这些模型在 AAAA 提取包里也有同名副本，字段与 A167M 一致。
final class AuxModelRunner {

    static let shared = AuxModelRunner()

    struct ModelSpec {
        let name: String
        let inputName: String
        let width: Int
        let height: Int
        let inputKind: Kind
        enum Kind { case image, glyph }
        let outputNames: [String]
    }

    static let specs: [ModelSpec] = [
        ModelSpec(name: "fan", inputName: "image", width: 640, height: 640, inputKind: .image, outputNames: ["var_1180"]),
        ModelSpec(name: "face", inputName: "image", width: 96, height: 144, inputKind: .image, outputNames: ["var_79"]),
        ModelSpec(name: "corner_rank", inputName: "glyph", width: 64, height: 64, inputKind: .glyph, outputNames: ["var_56"]),
        ModelSpec(name: "special", inputName: "image", width: 96, height: 128, inputKind: .image, outputNames: ["var_56"])
    ]

    private var models: [String: MLModel] = [:]
    private let lock = NSLock()
    private let ciContext = CIContext()

    private init() {}

    private func modelURL(_ name: String) -> URL? {
        let bundle = Bundle.main
        if let u = bundle.url(forResource: name, withExtension: "mlmodelc") { return u }
        if let u = bundle.url(forResource: name, withExtension: "mlmodelc", subdirectory: "Models") { return u }
        let p = bundle.bundleURL.appendingPathComponent("Models/" + name + ".mlmodelc")
        if FileManager.default.fileExists(atPath: p.path) { return p }
        return nil
    }

    @discardableResult
    func loadAll() -> String? {
        var missing: [String] = []
        for s in AuxModelRunner.specs { if !load(s.name) { missing.append(s.name) } }
        return missing.isEmpty ? nil : "以下辅助模型未能加载：" + missing.joined(separator: ", ")
    }

    @discardableResult
    func load(_ name: String) -> Bool {
        lock.lock(); defer { lock.unlock() }
        if models[name] != nil { return true }
        guard let url = modelURL(name) else { return false }
        do {
            let cfg = MLModelConfiguration()
            if #available(iOS 12.0, *) { cfg.computeUnits = .all }
            models[name] = try MLModel(contentsOf: url, configuration: cfg)
            return true
        } catch {
            print("[AuxModelRunner] 加载 \(name) 失败：\(error)")
            return false
        }
    }

    /// 把任意 pixel buffer 缩放到指定尺寸（居中留白 letterbox，与 CameraModel 的 letterbox 一致）。
    func resize(_ buffer: CVPixelBuffer, width: Int, height: Int) -> CVPixelBuffer? {
        let ci = CIImage(cvPixelBuffer: buffer)
        let w = ci.extent.width, h = ci.extent.height
        guard w > 0, h > 0 else { return nil }
        let scale = min(CGFloat(width) / w, CGFloat(height) / h)
        let nw = w * scale, nh = h * scale
        let ox = (CGFloat(width) - nw) / 2, oy = (CGFloat(height) - nh) / 2
        let scaled = ci.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
            .transformed(by: CGAffineTransform(translationX: ox, y: oy))
        var out: CVPixelBuffer?
        let attrs: [CFString: Any] = [
            kCVPixelBufferPixelFormatTypeKey: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey: width,
            kCVPixelBufferHeightKey: height,
            kCVPixelBufferIOSurfacePropertiesKey: [:] as [String: Any]
        ]
        CVPixelBufferCreate(kCFAllocatorDefault, width, height, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &out)
        guard let dst = out else { return nil }
        ciContext.render(scaled, to: dst, bounds: CGRect(x: 0, y: 0, width: width, height: height), colorSpace: CGColorSpaceCreateDeviceRGB())
        return dst
    }

    /// 对 fan/face/special 这类 image 输入模型跑一次推理，返回 MLMultiArray 输出字典。
    func predictImage(_ name: String, pixelBuffer: CVPixelBuffer) -> [String: MLMultiArray]? {
        guard let spec = AuxModelRunner.specs.first(where: { $0.name == name }) else { return nil }
        if models[name] == nil && !load(name) { return nil }
        guard let model = models[name] else { return nil }
        guard let resized = resize(pixelBuffer, width: spec.width, height: spec.height) else { return nil }
        do {
            let provider = try MLDictionaryFeatureProvider(dictionary: [spec.inputName: MLFeatureValue(pixelBuffer: resized)])
            lock.lock()
            let pred: MLFeatureProvider
            do { pred = try model.prediction(from: provider) } catch { lock.unlock(); print("[AuxModelRunner] \(name) 推理失败：\(error)"); return nil }
            lock.unlock()
            var out: [String: MLMultiArray] = [:]
            for on in spec.outputNames { if let v = pred.featureValue(for: on)?.multiArrayValue { out[on] = v } }
            return out.isEmpty ? nil : out
        } catch { print("[AuxModelRunner] \(name) 输入失败：\(error)"); return nil }
    }

    /// corner_rank：输入为 Float32 [1,1,64,64] 灰度 glyph。
    func predictGlyph(_ glyph: [Float]) -> [String: MLMultiArray]? {
        guard glyph.count == 64 * 64 else { return nil }
        if models["corner_rank"] == nil && !load("corner_rank") { return nil }
        guard let model = models["corner_rank"] else { return nil }
        do {
            let arr = try MLMultiArray(shape: [1, 1, 64, 64], dataType: .float32)
            let p = arr.dataPointer.bindMemory(to: Float.self, capacity: arr.count)
            for i in 0..<glyph.count { p[i] = glyph[i] }
            let provider = try MLDictionaryFeatureProvider(dictionary: ["glyph": MLFeatureValue(multiArray: arr)])
            lock.lock()
            let pred: MLFeatureProvider
            do { pred = try model.prediction(from: provider) } catch { lock.unlock(); return nil }
            lock.unlock()
            var out: [String: MLMultiArray] = [:]
            if let v = pred.featureValue(for: "var_56")?.multiArrayValue { out["var_56"] = v }
            return out.isEmpty ? nil : out
        } catch { return nil }
    }

    /// face 分类阈值（反汇编常量 0.55）；argmax 的 raw 值需 ≥ 此值才返回结果。
    static let faceConfidenceThreshold = 0.55

    /// 52 类牌名（还原自 CameraModel.faceNames：4 花色 S/H/C/D × 13 点数 A..K，拼接顺序 花色+点数）。
    static let faceNames: [String] = {
        let suits = ["S", "H", "C", "D"]
        let ranks = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]
        var out: [String] = []
        for s in suits { for r in ranks { out.append(s + r) } }
        return out
    }()

    /// 对一块裁剪后的图像做 face 分类，返回 (牌名, 置信度)；低于 0.55 返回 nil。
    func faceClassify(pixelBuffer: CVPixelBuffer) -> (name: String, confidence: Double)? {
        guard let outs = predictImage("face", pixelBuffer: pixelBuffer),
              let arr = outs["var_79"], arr.count == 52 else { return nil }
        var best = -Double.greatestFiniteMagnitude
        var bestIdx = 0
        for i in 0..<52 {
            let v = arr[i].doubleValue
            if v > best { best = v; bestIdx = i }
        }
        guard best >= AuxModelRunner.faceConfidenceThreshold else { return nil }
        guard bestIdx < AuxModelRunner.faceNames.count else { return nil }
        return (AuxModelRunner.faceNames[bestIdx], best)
    }

    /// 按 rect 裁剪后做 face 分类（对应原 CameraModel.faceClassify 的 (pb, rect)）。
    /// rect 使用像素坐标（左上原点）；面积过小（< 20×20）直接返回 nil，与原代码一致。
    func faceClassify(buffer: CVPixelBuffer, rect: CGRect) -> (name: String, confidence: Double)? {
        guard rect.width >= 20, rect.height >= 20 else { return nil }
        let ci = CIImage(cvPixelBuffer: buffer)
        let cropped = ci.cropped(to: rect).transformed(by: CGAffineTransform(translationX: -rect.origin.x, y: -rect.origin.y))
        var out: CVPixelBuffer?
        let w = 96, h = 144
        let attrs: [CFString: Any] = [
            kCVPixelBufferPixelFormatTypeKey: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey: w, kCVPixelBufferHeightKey: h,
            kCVPixelBufferIOSurfacePropertiesKey: [:] as [String: Any]
        ]
        CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &out)
        guard let dst = out else { return nil }
        // 把裁剪区域拉伸到 96×144（face 模型输入尺寸）。
        let sx = CGFloat(w) / rect.width, sy = CGFloat(h) / rect.height
        let scaled = cropped.transformed(by: CGAffineTransform(scaleX: sx, y: sy))
        ciContext.render(scaled, to: dst, bounds: CGRect(x: 0, y: 0, width: w, height: h), colorSpace: CGColorSpaceCreateDeviceRGB())
        return faceClassify(pixelBuffer: dst)
    }

    /// fan 检测：返回相对于原图的归一化框（已 NMS，按置信度降序）。
    func detectFan(pixelBuffer: CVPixelBuffer) -> [FanBox] {
        guard let outs = predictImage("fan", pixelBuffer: pixelBuffer),
              let arr = outs["var_1180"] ?? outs.values.first else { return [] }
        let w = CVPixelBufferGetWidth(pixelBuffer)
        let h = CVPixelBufferGetHeight(pixelBuffer)
        guard w > 0, h > 0 else { return [] }
        let scale = min(640.0 / Double(w), 640.0 / Double(h))
        let padX = (640.0 - Double(w) * scale) * 0.5
        let padY = (640.0 - Double(h) * scale) * 0.5
        return FanDetector.decode(output: arr, originalWidth: w, originalHeight: h,
                                  scale: scale, padX: padX, padY: padY)
    }

    /// fan 检出框 → 按框裁剪 → face 分类，得到 (牌名, 置信度, 归一化矩形)。
    /// face 未过阈值时名字回退为 "F\(classIndex)"。
    func classifyFanBoxes(pixelBuffer: CVPixelBuffer) -> [(name: String, score: Double, rect: CGRect)] {
        let boxes = detectFan(pixelBuffer: pixelBuffer)
        let w = CGFloat(CVPixelBufferGetWidth(pixelBuffer))
        let h = CGFloat(CVPixelBufferGetHeight(pixelBuffer))
        var out: [(String, Double, CGRect)] = []
        for b in boxes {
            let r = b.rectNormalized
            let rect = CGRect(x: r.minX * w, y: r.minY * h, width: r.width * w, height: r.height * h)
            var name = "F\(b.classIndex)"
            if let face = faceClassify(buffer: pixelBuffer, rect: rect) { name = face.name }
            out.append((name, b.score, r))
        }
        return out
    }

    /// 自检：加载 4 个辅助模型并报告结果。
    func selfTest() -> [String] {
        var lines: [String] = []
        for s in AuxModelRunner.specs {
            lines.append(load(s.name) ? "\(s.name) 模型加载成功（\(s.width)×\(s.height) → \(s.outputNames.joined(separator: ","))）" : "\(s.name) 加载失败")
        }
        return lines
    }
}
