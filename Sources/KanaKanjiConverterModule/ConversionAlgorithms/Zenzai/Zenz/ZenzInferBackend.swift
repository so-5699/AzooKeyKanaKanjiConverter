#if ZenzInfer
import Foundation
import SwiftUtils
import ZenzInfer

/// ZenzInferバックエンドによる候補評価。
///
/// リリース版 (llama経路) の `ZenzCandidateEvaluator` は、ラティス探索の各ノードで
/// トークン単位のlogitsを読みながら候補を審査する方式だが、ZenzInferの公開APIに
/// その形の組み込み手段はない。そのためこのバックエンドは、ZenzInferの `score`
/// (候補群のlog確率を一括で返すAPI) を使った候補の再採点で評価を置き換える:
///
/// 1. 辞書ラティスの候補の上位 (重複を除いて最大10件) を `score` で採点する
/// 2. 最高スコアの候補が辞書の最良候補と一致すれば `.pass`、異なれば勝者を
///    `.wholeResult` 制約として返し、既存の `all_zenzai` ループにラティス再構築を委ねる
///
/// 勝者は必ず辞書候補の中から選ばれるため、生成方式 (旧実装の `convert`) と違い、
/// 辞書にない文字列が結果になることはない。
///
/// 制限 (llama経路との差分):
/// - 探索の途中での採点は行わず、最終候補の並び替えのみを行う
/// - rich候補 (alternativeConstraints) は生成しない
/// - personalizationMode (EfficientNGramによるlogit補正) は適用されない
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
            var seen = Set<String>()
            let candidateTexts = Array(candidates.compactMap { (c: Candidate) -> String? in
                seen.insert(c.text).inserted ? c.text : nil
            }.prefix(10))
            if candidateTexts.count <= 1 {
                return .pass(score: 0, alternativeConstraints: [])
            }
            let scores = try engine.score(reading: reading, candidates: candidateTexts, context: context)
            guard scores.count == candidateTexts.count,
                  let bestIndex = scores.indices.max(by: { scores[$0].logProbability < scores[$1].logProbability }) else {
                return .error
            }
            let winner = candidateTexts[bestIndex]
            if winner == candidate.text {
                return .pass(score: 0, alternativeConstraints: [])
            }
            return .wholeResult(winner)
        } catch {
            debug("Zenz: ZenzInfer score failed: \(error)")
            return .error
        }
    }
}
#endif
