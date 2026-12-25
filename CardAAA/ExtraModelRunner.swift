import Foundation
import CoreML
import CoreVideo

/// 额外接入的 9 个 AAAA 辅助模型（A167M 已由 A167Engine 使用，不在此列）。
enum ExtraAAAAModel: String, CaseIterable {
    case ALLM
    case ALLBigM
    case Animal1M
    case Animal2M
    case PlantsM
    case FPM
    case Q192M
    case DWWM
    case DWHM

    /// metadata.json 里声明的输入特征名。
    var inputFeatureName: String { "x_3" }

    /// metadata.json 里声明的输出特征名（这 9 个都有 p_2 与 p_1）。
    var outputFeatureNames: [String] { ["p_2", "p_1"] }

    /// 输入图像要求的尺寸（来自 metadata.json 的 formattedType）。
    var expectedImageSize: (width: Int, height: Int) {
        switch self {
        case .ALLBigM: return (512, 512)
        case .DWWM: return (960, 544)
        case .DWHM: return (544, 960)
        default: return (192, 192)
        }
    }
}

typealias ExtraModelOutputs = [String: MLMultiArray]

final class ExtraModelRunner {

    static let shared = ExtraModelRunner()

    private var models: [ExtraAAAAModel: MLModel] = [:]
    private let lock = NSLock()

    private init() {}

    private func modelURL(for name: ExtraAAAAModel) -> URL? {
        let bundle = Bundle.main
        let raw = name.rawValue
        if let url = bundle.url(forResource: raw, withExtension: "mlmodelc") { return url }
        if let url = bundle.url(forResource: raw + ".mlmodelc", withExtension: nil) { return url }
        if let url = bundle.url(forResource: raw, withExtension: "mlmodelc", subdirectory: "Models") { return url }
        let direct = bundle.bundleURL.appendingPathComponent("Models/" + raw + ".mlmodelc")
        if FileManager.default.fileExists(atPath: direct.path) { return direct }
        let rootDirect = bundle.bundleURL.appendingPathComponent(raw + ".mlmodelc")
        if FileManager.default.fileExists(atPath: rootDirect.path) { return rootDirect }
        return nil
    }

    @discardableResult
    func loadAll() -> String? {
        var missing: [String] = []
        for model in ExtraAAAAModel.allCases {
            if !load(model) { missing.append(model.rawValue) }
        }
        return missing.isEmpty ? nil : "以下 AAAA 模型未能加载：" + missing.joined(separator: ", ")
    }

    @discardableResult
    func load(_ name: ExtraAAAAModel) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        if models[name] != nil { return true }
        guard let url = modelURL(for: name) else { return false }
        do {
            let configuration = MLModelConfiguration()
            if #available(iOS 12.0, *) {
                configuration.computeUnits = .all
            }
            models[name] = try MLModel(contentsOf: url, configuration: configuration)
            return true
        } catch {
            print("[ExtraModelRunner] 加载 \(name.rawValue) 失败：\(error)")
            return false
        }
    }

    func predict(_ name: ExtraAAAAModel, pixelBuffer: CVPixelBuffer) -> ExtraModelOutputs? {
        if models[name] == nil && !load(name) { return nil }
        guard let model = models[name] else { return nil }
        do {
            let inputValue = MLFeatureValue(pixelBuffer: pixelBuffer)
            let provider = try MLDictionaryFeatureProvider(dictionary: [name.inputFeatureName: inputValue])
            lock.lock()
            let prediction: MLFeatureProvider
            do {
                prediction = try model.prediction(from: provider)
            } catch {
                lock.unlock()
                print("[ExtraModelRunner] \(name.rawValue) 推理失败：\(error)")
                return nil
            }
            lock.unlock()
            var outputs: ExtraModelOutputs = [:]
            for featureName in name.outputFeatureNames {
                if let value = prediction.featureValue(for: featureName),
                   let array = value.multiArrayValue {
                    outputs[featureName] = array
                }
            }
            return outputs.isEmpty ? nil : outputs
        } catch {
            print("[ExtraModelRunner] \(name.rawValue) 构造输入失败：\(error)")
            return nil
        }
    }
}
