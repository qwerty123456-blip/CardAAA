import Foundation

/// 规则库：读取 AAAA 提取包里的 reportRules / game_rules 数据，供界面展示与后续接入。
/// 注意：工程把 Data 作为 folder reference 打进 bundle，因此文件位于 bundle 的 Data/ 子目录。
enum RuleLibrary {

    struct ReportRule: Codable {
        let id: Int
        let rule: String
    }

    struct ReportLib: Codable {
        let reportRules: [ReportRule]
    }

    struct GameRule: Codable {
        let name: String?
        let play_number: String?
        let intro: String?
        let peopleNum: Int?
    }

    /// 在 bundle（含 Data 子目录）里定位 json 资源。
    private static func resourceURL(_ name: String, subdirectory: String? = nil) -> URL? {
        if let url = Bundle.main.url(forResource: name, withExtension: "json", subdirectory: subdirectory) {
            return url
        }
        if subdirectory == nil, let url = Bundle.main.url(forResource: name, withExtension: "json", subdirectory: "Data") {
            return url
        }
        return nil
    }

    /// 读取 qj_reportlib.json 的 reportRules（应得到 153 条）。
    static func reportRules() -> [ReportRule] {
        guard let url = resourceURL("qj_reportlib"),
              let data = try? Data(contentsOf: url),
              let lib = try? JSONDecoder().decode(ReportLib.self, from: data) else {
            return []
        }
        return lib.reportRules
    }

    /// 读取某个 game_rules_<num>.json。
    static func gameRule(number: Int) -> GameRule? {
        let name = "game_rules_\(number)"
        guard let url = resourceURL(name, subdirectory: "Data/game_rules"),
              let data = try? Data(contentsOf: url),
              let rule = try? JSONDecoder().decode(GameRule.self, from: data) else {
            return nil
        }
        return rule
    }

    /// 列出 bundle 里所有 game_rules_*.json 的编号（应得到 38 个）。
    static func allGameRuleNumbers() -> [Int] {
        var urls: [URL] = []
        if let found = Bundle.main.urls(forResourcesWithExtension: "json", subdirectory: "Data/game_rules") {
            urls = found
        }
        if urls.isEmpty, let dataURL = Bundle.main.url(forResource: "Data", withExtension: nil) {
            let dir = dataURL.appendingPathComponent("game_rules")
            urls = (try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)) ?? []
        }
        return urls.compactMap { url in
            let base = url.deletingPathExtension().lastPathComponent
            guard base.hasPrefix("game_rules_") else { return nil }
            return Int(base.replacingOccurrences(of: "game_rules_", with: ""))
        }.sorted()
    }
}
