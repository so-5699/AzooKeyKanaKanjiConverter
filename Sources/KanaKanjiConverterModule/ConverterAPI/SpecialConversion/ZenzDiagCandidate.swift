import Foundation
import SwiftUtils

extension KanaKanjiConverter {
    /// 一時診断 (revert前提): 入力が「しんだん」のとき、キーボード拡張プロセス内に
    /// 記録された変換診断ログを候補として返す。App Group経由の読み取りが成立しない
    /// 環境でも、候補を選べばログ本文がそのまま入力されるため、共有経路に依存せず
    /// 実機の記録を回収できる。
    func toZenzDiagCandidate(_ inputData: ComposingText) -> [Candidate] {
        guard inputData.convertTarget.toKatakana() == "シンダン" else {
            return []
        }
        let log = UserDefaults.standard.string(forKey: "zenzFullRescueDebugLocal") ?? ""
        let text: String
        if log.isEmpty {
            text = "ZENZDIAG: NO LOG"
        } else if log.count <= 1200 {
            text = log
        } else {
            text = String(log.prefix(600)) + "\n…(中略)…\n" + String(log.suffix(600))
        }
        return [Candidate(
            text: text,
            value: -30,
            composingCount: .inputCount(inputData.input.count),
            lastMid: MIDData.一般.mid,
            data: [DicdataElement(word: text, ruby: inputData.convertTarget.toKatakana(), cid: CIDData.固有名詞.cid, mid: MIDData.一般.mid, value: -30)],
            isLearningTarget: false
        )]
    }
}
