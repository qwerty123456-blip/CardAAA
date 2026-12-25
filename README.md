# CardAAA

一个 **AAAA 同款思路** 的 iOS 识牌 App 的最小可编译工程（SwiftUI + CoreML），基于从
`AAAA_card_engine.zip` / `幸运星_含AAAA模型_iOS15.6.1.ipa` 提取出来的 AAAA 模型与规则数据重建。
它不是原版 AAAA 的完整源代码还原，而是**能编译、能装、能验证模型加载与推理的最小版本**。

## 包含什么

| 路径 | 内容 |
|---|---|
| `CardAAA/App.swift` | SwiftUI 入口 + 界面（点按钮加载模型并自检） |
| `CardAAA/A167Engine.swift` | 从 CardShuffler 反汇编还原的 `A167Engine`：QJP1 解包、`MLModel` 加载、160×160 预处理、`x_3 → p_2/p_4/p_1` 推理 |
| `CardAAA/ExtraModelRunner.swift` | 额外加载另外 9 个 AAAA 模型（ALLM / ALLBigM / Animal1M / Animal2M / PlantsM / FPM / Q192M / DWWM / DWHM） |
| `CardAAA/RuleLibrary.swift` | 读取规则数据（153 条报牌规则、38 个 game_rules） |
| `CardAAA/Models/` | 10 个 AAAA CoreML 模型（`A167M` + 9 个辅助模型） |
| `CardAAA/Data/` | `qj_a167m.pack`（QJP1 容器）、`qj_reportlib.json`、`qj_playlib.json`、`qj_variants.json`、`game_rules/*.json`、`dase_rules.txt`、`templates.json` 等 |
| `CardAAA/Info.plist` | 应用配置（显示名 CardAAA，需 iOS 16+，arm64） |
| `CardAAA.xcodeproj/` | Xcode 工程（含 Shared Scheme：`xcshareddata/xcschemes/CardAAA.xcscheme`） |
| `.github/workflows/ios.yml` | GitHub Actions macOS 构建：无签名模拟器构建 + 上传编译日志 |

## 本地快速验证（Windows，仅语法）

已用 Swift 5.10.1 的 `swift-frontend -parse` 检查四个 Swift 文件，全部通过。没有 iOS SDK 时无法完整类型检查。

## 云端构建（GitHub Actions）

1. 建一个公开仓库（免费 macOS runner），或把本目录推到私有仓库改用 Codemagic。
2. 推送 `main` 分支，Actions 会自动跑 `Build (unsigned simulator)`，日志里能看到 `xcodebuild` 输出。
3. 或在仓库 Actions 页面手动触发 `workflow_dispatch`。

```bash
gh repo create CardAAA --public --source=. --push
# 或
git remote add origin https://github.com/<you>/CardAAA.git
git push -u origin main
```

## 要装到 iPhone / 上 TestFlight

模拟器构建成功后，再在 macOS 上用开发者证书签名：

```bash
xcodebuild -project CardAAA.xcodeproj -scheme CardAAA -configuration Release \
  -destination 'generic/platform=iOS' -archivePath build/CardAAA.xcarchive archive
xcodebuild -exportArchive -archivePath build/CardAAA.xcarchive \
  -exportOptionsPlist ExportOptions.plist -exportPath build/ipa
```

或者用爱思助手「IPA 签名」给导出的未签名 IPA 重签名（需 Apple ID 生成描述文件）。

## 已知限制（如实说明）

- **不是原版 AAAA 的完整还原**：原 AAAA 有账号/付费/播放器/腾讯音视频 SDK 等，这里都没有。
- **`p_1/p_2/p_4` 的后处理语义未还原**：`A167Engine.predict()` 能拿到三个 `MLMultiArray`，但把它们翻译成“哪张牌/点数花色”的映射来自原 `recognize()` 的后处理，尚未完成；`recognize()` 目前只是输出张量摘要。
- 9 个辅助模型的输出语义同样未解码；`ExtraModelRunner` 只提供加载与原始输出。
- 本机是 Windows，**没有实际跑过 `xcodebuild`**；`Info.plist` 引用的不是一个单独的 `Info.plist` 资源，工程配置已在本地做了引用完整性校验，但未在 Xcode 中打开验证。
- 模型与数据来自原始提取包，版权归原权利人。
