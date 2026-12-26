import AVFoundation
import CoreVideo
import SwiftUI

/// 相机预览层（AVCaptureVideoPreviewLayer 的 UIView 包装）。
final class PreviewView: UIView {
    override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
    var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
}

/// 识别会话：把 AVCaptureSession 的输出帧交给 A167Engine.recognize()。
final class CameraSession: NSObject, ObservableObject, AVCaptureVideoDataOutputSampleBufferDelegate {

    @Published var hits: [DetectedCard] = []
    @Published var status: String = "未开始"
    @Published var running = false

    struct DetectedCard: Identifiable {
        let id = UUID()
        let name: String
        let score: Float
        let cx: Float
        let cy: Float
        let w: Float
        let h: Float
    }

    let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "cardaaa.camera.queue")
    private var busy = false
    private var lastRun = Date.distantPast

    /// 每帧最多每 0.4s 识别一次，避免实时相机帧压满推理队列。
    private let minInterval: TimeInterval = 0.4

    func start() {
        guard !running else { return }
        AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
            guard let self = self else { return }
            DispatchQueue.main.async {
                if granted {
                    self.configureAndStart()
                } else {
                    self.status = "没有相机权限（请在系统设置中允许 CardAAA 使用相机）"
                }
            }
        }
    }

    private func configureAndStart() {
        queue.async { [weak self] in
            guard let self = self else { return }
            self.session.beginConfiguration()
            self.session.sessionPreset = .high
            if let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
               let input = try? AVCaptureDeviceInput(device: device),
               self.session.canAddInput(input) {
                self.session.addInput(input)
            }
            let output = AVCaptureVideoDataOutput()
            output.alwaysDiscardsLateVideoFrames = true
            output.setSampleBufferDelegate(self, queue: self.queue)
            if self.session.canAddOutput(output) {
                self.session.addOutput(output)
            }
            self.session.commitConfiguration()
            self.session.startRunning()
            DispatchQueue.main.async {
                self.running = true
                self.status = "识别中…"
            }
        }
    }

    func stop() {
        queue.async { [weak self] in
            guard let self = self else { return }
            self.session.stopRunning()
            DispatchQueue.main.async {
                self.running = false
                self.status = "已停止"
            }
        }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        let now = Date()
        if busy || now.timeIntervalSince(lastRun) < minInterval { return }
        busy = true
        lastRun = now
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else {
            busy = false
            return
        }
        var cards = A167Engine.shared.recognizeWithFace(buffer: pixelBuffer).map {
            DetectedCard(name: $0.className, score: $0.score, cx: $0.hit.cx, cy: $0.hit.cy, w: $0.hit.w, h: $0.hit.h)
        }
        // A167M 没检出时，回退到 CardShuffler 原生链路：fan 检测 → 裁剪 → face 分类。
        if cards.isEmpty {
            let fan = AuxModelRunner.shared.classifyFanBoxes(pixelBuffer: pixelBuffer)
            cards = fan.map { item in
                DetectedCard(name: item.name, score: Float(item.score),
                             cx: Float(item.rect.midX), cy: Float(item.rect.midY),
                             w: Float(item.rect.width), h: Float(item.rect.height))
            }
        }
        busy = false
        DispatchQueue.main.async {
            self.hits = cards
            self.status = cards.isEmpty ? "未识别到牌" : "识别到 \(cards.count) 个目标"
        }
    }
}

struct RecognizeView: View {
    @StateObject private var camera = CameraSession()

    var body: some View {
        ZStack {
            CameraPreview(session: camera.session)
                .ignoresSafeArea()

            VStack {
                Spacer()
                VStack(alignment: .leading, spacing: 8) {
                    Text(camera.status)
                        .font(.headline)
                    ForEach(camera.hits) { hit in
                        Text("\(hit.name)  conf \(String(format: "%.2f", hit.score))  (\(String(format: "%.2f", hit.cx)), \(String(format: "%.2f", hit.cy)))  \(String(format: "%.2f", hit.w))×\(String(format: "%.2f", hit.h))")
                            .font(.system(.footnote, design: .monospaced))
                    }
                }
                .padding()
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(.ultraThinMaterial)
                .cornerRadius(12)
                .padding()

                HStack {
                    Button(camera.running ? "停止" : "开始识别") {
                        camera.running ? camera.stop() : camera.start()
                    }
                    .buttonStyle(.borderedProminent)
                }
                .padding(.bottom, 20)
            }
        }
        .onAppear { camera.start() }
        .onDisappear { camera.stop() }
    }
}

/// 相机预览 UIView 的 SwiftUI 包装。
struct CameraPreview: UIViewRepresentable {
    let session: AVCaptureSession

    func makeUIView(context: Context) -> PreviewView {
        let v = PreviewView()
        v.previewLayer.session = session
        v.previewLayer.videoGravity = .resizeAspectFill
        return v
    }

    func updateUIView(_ uiView: PreviewView, context: Context) {}
}
