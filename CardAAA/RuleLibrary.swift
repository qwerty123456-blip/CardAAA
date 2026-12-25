import Foundation

/// 规则库：加载 AAAA 提取包里的 reportRules / game_rules 数据，用于展示与简单校验。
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
        let category: String?
    }

    /// 读取 qj_reportlib.json 的 reportRules（153 条）。
    static func reportRules() -> [ReportRule] {
        guard let url = Bundle.main.url(forResource: "qj_reportlib", withExtension: "json"),
              let data = try? Data(contentsOf: url),
              let lib = try? JSONDecoder().decode(ReportLib.self, from: data) else {
            return []
        }
        return lib.reportRules
    }

    /// 读取某个 game_rules_<num>.json。
    static func gameRule(number: Int) -> GameRule? {
        let name = "game_rules_\(number)"
        guard let url = Bundle.main.url(forResource: name, withExtension: "json"),
              let data = try? Data(contentsOf: url),
              let rule = try? JSONDecoder().decode(GameRule.self, from: data) else {
            return nil
        }
        return rule
    }

    /// 列出 bundle 里所有 game_rules_*.json 的编号。
    static func allGameRuleNumbers() -> [Int] {
        guard let urls = Bundle.main.urls(forResourcesWithExtension: "json", subdirectory: "game_rules") else {
            return []
        }
        return urls.compactMap { url in
            let base = url.deletingPathExtension().lastPathComponent
            guard base.hasPrefix("game_rules_") else { return nil }
            return Int(base.replacingOccurrences(of: "game_rules_", with: ""))
        }.sorted()
    }
}
