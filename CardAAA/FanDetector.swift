import Foundation
import CoreML
import CoreVideo

/// fan 模型（YOLOv5 风格单类检测头）的输出解码。
/// 还原自 CardShuffler 的 `CameraModel.infer`（0x100011c30–0x100012580）：
///   - 输出 var_1180 形状 [1, 5, 8400]：N=8400 个锚点，每个锚点 5 个通道
///     ch0 = cx(letterbox 640 空间像素)，ch1 = cy，ch2 = w，ch3 = h，ch4 = 置信度（已过 sigmoid）
///   - 置信度阈值 0.07（常量 0x3d8f5c29），多类别时逐通道取 argmax
///   - letterbox 返回 (padX, padY, scale)：ch0..ch3 在 640×640 中，需减 padding、除 scale、除原图宽高归一化
///   - 中心 = ((raw0 - raw2/2 - padX)/scale/W + w/2, 1 - ((raw1 - raw3/2 - padY)/scale/H + h/2))
///     （存储的 y 做了 1-centerY 翻转，符合原 DetBox 布局）
///   - NMS：按置信度降序；同类别 IoU > 0.45 抑制；中心差 |dx| < 0.06 且 |dy| < 0.06 抑制
struct FanBox {
    /// 归一化中心 x（0..1，左上原点）
    let cx: Double
    /// 归一化中心 y（已做 1-centerY 翻转，与原始 DetBox 存储一致）
    let cyFlipped: Double
    /// 归一化宽、高
    let w: Double
    let h: Double
    /// 置信度
    let score: Double
    /// 类别下标（0..<通道数-4）
    let classIndex: Int

    /// 左上原点、未翻转的矩形（像素坐标需要乘原图宽高）
    var rectNormalized: CGRect {
        let cy = 1.0 - cyFlipped
        return CGRect(x: cx - w / 2, y: cy - h / 2, width: w, height: h)
    }
}

enum FanDetector {

    static let channelCount = 5
    static let anchorCount = 8400
    /// 默认置信度阈值 0.07（0x3d8f5c29）
    static let defaultConfidence: Double = 0.07
    /// 同类别 IoU 抑制阈值 0.45
    static let iouThreshold: Double = 0.45
    /// 中心距离抑制阈值 0.06（|dx|<0.06 且 |dy|<0.06 即抑制）
    static let centerDistanceThreshold: Double = 0.06

    /// 解码 fan 输出。`scale`/`padX`/`padY` 为 letterbox 到 640×640 的缩放与边距。
    static func decode(output: MLMultiArray,
                       originalWidth: Int,
                       originalHeight: Int,
                       scale: Double,
                       padX: Double,
                       padY: Double,
                       confidenceThreshold: Double = defaultConfidence) -> [FanBox] {
        let shape = output.shape.map { $0.intValue }
        let channels: Int
        let anchors: Int
        if shape.count == 3 && shape[0] == 1 {
            channels = shape[1]; anchors = shape[2]
        } else if shape.count == 2 {
            channels = shape[0]; anchors = shape[1]
        } else {
            return []
        }
        guard channels >= 5, anchors > 0, scale > 0, originalWidth > 0, originalHeight > 0 else { return [] }
        let classCount = channels - 4
        let W = Double(originalWidth)
        let H = Double(originalHeight)

        // 直接按一维下标读取（兼容 Float16 / Float32 输出）。
        func value(_ flat: Int) -> Double {
            return output[flat].doubleValue
        }

        var boxes: [FanBox] = []
        boxes.reserveCapacity(256)
        for i in 0..<anchors {
            // 第 4 通道起是类别置信度，取最大者（fan 只有 1 类）。
            var best = -Double.greatestFiniteMagnitude
            var bestClass = 0
            for c in 0..<classCount {
                let v = value((4 + c) * anchors + i)
                if v > best { best = v; bestClass = c }
            }
            // 原代码：fcmp s14, s15; b.pl skip → 仅当 best > threshold 才保留。
            guard best > confidenceThreshold else { continue }

            let raw0 = value(0 * anchors + i)
            let raw1 = value(1 * anchors + i)
            let raw2 = value(2 * anchors + i)
            let raw3 = value(3 * anchors + i)

            let w = (raw2 / scale) / W
            let h = (raw3 / scale) / H
            let left = (raw0 - raw2 * 0.5 - padX) / scale / W
            let top = (raw1 - raw3 * 0.5 - padY) / scale / H
            let cx = left + w * 0.5
            let centerY = top + h * 0.5
            let cyFlipped = 1.0 - centerY
            boxes.append(FanBox(cx: cx, cyFlipped: cyFlipped, w: w, h: h, score: best, classIndex: bestClass))
        }

        // 按置信度降序（原代码调用 stableSort）。
        boxes.sort { $0.score > $1.score }

        // NMS：同类别 IoU > 0.45 抑制；否则（以及同类别 IoU<=0.45 时继续判断）
        // |dx| < 0.06 且 |dy| < 0.06 也抑制。
        var kept: [FanBox] = []
        for cand in boxes {
            var suppressed = false
            for k in kept {
                if cand.classIndex == k.classIndex && iou(cand, k) > iouThreshold {
                    suppressed = true; break
                }
                if abs(cand.cx - k.cx) < centerDistanceThreshold &&
                   abs(cand.cyFlipped - k.cyFlipped) < centerDistanceThreshold {
                    suppressed = true; break
                }
            }
            if !suppressed { kept.append(cand) }
        }
        return kept
    }

    static func iou(_ a: FanBox, _ b: FanBox) -> Double {
        let ax1 = a.cx - a.w / 2, ay1 = a.cyFlipped - a.h / 2
        let ax2 = a.cx + a.w / 2, ay2 = a.cyFlipped + a.h / 2
        let bx1 = b.cx - b.w / 2, by1 = b.cyFlipped - b.h / 2
        let bx2 = b.cx + b.w / 2, by2 = b.cyFlipped + b.h / 2
        let ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
        let iy = max(0.0, min(ay2, by2) - max(ay1, by1))
        let inter = ix * iy
        let union = a.w * a.h + b.w * b.h - inter
        return union > 0 ? inter / (union + 1e-9) : 0
    }
}
