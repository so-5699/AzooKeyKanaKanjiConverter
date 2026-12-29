#if ZenzInfer
import Foundation
import SwiftUtils
import ZenzInfer

/// ZenzInferバックエンドによる候補評価。
///
/// ZenzInferの公開APIは `convert` (読み→変換文の全文生成) と `score` (候補群のlog確率)
/// のみで、llama経路の `ZenzCandidateEvaluator` が必要とする
/// 「トークン単位のlogits・語彙全体のargmax・KVキャッシュのシーケンス操作」は提供されない。
/// そのためこのバックエンドは評価方式そのものを置き換える:
///
/// 1. 辞書ラティスの最良候補と、`convert` の全文生成結果を比較する
/// 2. 一致すれば `.pass`、異なれば生成結果を `.wholeResult` 制約として返し、
///    既存の `all_zenzai` ループにラティス再構築を委ねる
///
/// 制限 (llama経路との差分):
/// - rich候補 (alternativeConstraints) は生成しない
/// - personalizationMode (EfficientNGramによるlogit補正) は適用されない
/// - prefixConstraint は convert 側に渡せないため、制約付き再評価でも全文生成からやり直す
///   (同じ制約が2回続けば all_zenzai 側のガードで打ち切られる)
/// - 入力予測 (predictNextInputText) と typo候補生成は llama経路専用のまま
extension Zenz {
    func evaluateWithZenzInfer(
        convertTarget: String,
        candidates: [Candidate],
        versionDependentConfig: ConvertRequestOptions.ZenzaiVersionDependentMode
    ) -> CandidateEvaluationResult {
        guard let candidate = candidates.first,
              let engine = self.zenzInferEngineIfAvailable() else {
            return .error
        }
        // ZenzInfer側の型はAZKKC側の `ZenzContext` と同名のため、モジュール名で修飾する
        let context: ZenzInfer.ZenzContext
        switch versionDependentConfig {
        case .v3(let config):
            context = ZenzInfer.ZenzContext(
                before: config.leftSideContext,
                after: config.rightSideContext,
                profile: config.profile,
                topic: config.topic,
                style: config.style,
                preference: config.preference
            )
        case .v2(let config):
            context = ZenzInfer.ZenzContext(
                before: config.leftSideContext,
                profile: config.profile
            )
        }
        do {
            // ZenzInferのREADME/テストは読みをひらがなで渡す形式。
            // AZKKC内部の入力はカタカナ化されているため、ひらがなへ戻して渡す。
            let reading = convertTarget.toKatakana().toHiragana()
            let converted = try engine.convert(reading: reading, context: context)
            if converted.isEmpty {
                return .error
            }
            if converted == candidate.text {
                return .pass(score: 0, alternativeConstraints: [])
            }
            return .wholeResult(converted)
        } catch {
            debug("Zenz: ZenzInfer convert failed: \(error)")
            return .error
        }
    }
}
#endif
