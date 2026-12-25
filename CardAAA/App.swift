import UIKit
import CoreMedia
import CoreVideo
import CoreML
import Vision
import SwiftUI

@main
struct CardAAAApp: App {
    var body: some Scene {
        WindowGroup {
            TabView {
                RecognizeView()
                    .tabItem { Label("识别", systemImage: "camera.viewfinder") }
                ContentView()
                    .tabItem { Label("自检", systemImage: "cpu") }
            }
        }
    }
}

struct ContentView: View {
    @State private var status = "启动中…"
    @State private var results: [String] = []
    @State private var running = false

    var body: some View {
        NavigationStack {
            VStack(spacing: 16) {
                Image(systemName: "suit.spade.fill")
                    .font(.system(size: 64))
                    .foregroundColor(.blue)

                Text("AAAA 识别")
                    .font(.largeTitle.bold())

                Text(status)
                    .font(.footnote)
                    .foregroundColor(.secondary)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal)

                if !results.isEmpty {
                    ScrollView {
                        VStack(alignment: .leading, spacing: 6) {
                            ForEach(Array(results.enumerated()), id: \.offset) { _, line in
                                Text(line).font(.system(.body, design: .monospaced))
                            }
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding()
                        .background(Color(.secondarySystemBackground))
                        .cornerRadius(12)
                        .padding(.horizontal)
                    }
                }

                Spacer()

                Button(action: runSelfTest) {
                    HStack {
                        Image(systemName: "cpu")
                        Text(running ? "运行中…" : "加载模型并自检")
                    }
                    .frame(maxWidth: .infinity)
                    .padding()
                    .background(Color.blue)
                    .foregroundColor(.white)
                    .cornerRadius(12)
                }
                .disabled(running)
                .padding(.horizontal)
            }
            .padding(.top, 30)
        }
    }

    private func runSelfTest() {
        running = true
        results = []
        DispatchQueue.global(qos: .userInitiated).async {
            var lines = A167Engine.shared.selfTest()
            let rules = RuleLibrary.reportRules()
            lines.append("规则库: reportRules \(rules.count) 条, game_rules \(RuleLibrary.allGameRuleNumbers().count) 个")
            DispatchQueue.main.async {
                results = lines
                status = lines.first ?? ""
                running = false
            }
        }
    }
}
