#if ZenzInfer
import EfficientNGram
import Foundation
import SwiftUtils
import ZenzInfer

/// ZenzInfer版の候補評価器。llama経路の `ZenzCandidateEvaluator` と同じ判断手続きを、
/// ZenzInferの低レベルAPI (tokenize / piece / evaluate) で再現する。
///
/// プロンプトのトークン列は、ZenzInfer内部のプロンプト構築 (buildPrompt) と一致する
/// ように組み立てる: マーカーはマーカー文字列のtokenize、文脈は.textモード相当、
/// 読みは.kanaモード相当 (ひらがな→カタカナ) の文字単位tokenize。
/// この構成で再現した候補のlog確率が score() の返すlog確率と一致することは
/// ローカルのCハーネスで検証済み。
///
/// llama経路との意図的な違い:
/// - プロンプト先頭のBOSは付けない (ZenzInfer内部の慣例に合わせる)
/// - addressed prefixのlogits再利用は行わない。代わりに evaluate() の
///   内部KVキャッシュが接頭辞を再利用する。判断結果は変わらない
/// - パーソナライゼーション (n-gramによるlogit調整) は未対応。
///   呼び出し側は personalizationMode != nil の場合にscore方式へフォールバックする
struct ZenzInferCandidateEvaluator {
    static func evaluate(
        engine: ZenzEngine,
        input: String,
        inputCursorPosition: Int? = nil,
        candidate: Candidate,
        requestRichCandidates: Bool,
        prefixConstraint: Kana2Kanji.PrefixConstraint,
        versionDependentConfig: ConvertRequestOptions.ZenzaiVersionDependentMode,
        memoizationCache: ZenzaiMemoizationCache,
        previousEvaluationPrompt: inout String?
    ) -> CandidateEvaluationResult {
        // 固定された部分の扱いはllama経路と同一。
        guard let fixedPrefix = prefixConstraint.fixedPrefix,
              candidate.text.utf8.count >= fixedPrefix.byteCount,
              input.count >= fixedPrefix.rubyCount else {
            return self.evaluateAsIs(
                engine: engine,
                input: input,
                inputCursorPosition: inputCursorPosition,
                candidate: candidate,
                requestRichCandidates: requestRichCandidates,
                prefixConstraint: prefixConstraint,
                versionDependentConfig: versionDependentConfig,
                memoizationCache: memoizationCache,
                previousEvaluationPrompt: &previousEvaluationPrompt
            )
        }
        let fixed = Array(prefixConstraint.constraint.prefix(fixedPrefix.byteCount))
        var remainingCandidate = candidate
        remainingCandidate.text = String(decoding: candidate.text.utf8.dropFirst(fixedPrefix.byteCount), as: UTF8.self)
        remainingCandidate.data = ZenzCandidateEvaluator.droppingFixedData(candidate.data, byteCount: fixedPrefix.byteCount)
        var remainingConstraint = prefixConstraint
        remainingConstraint.constraint = Array(prefixConstraint.constraint.dropFirst(fixedPrefix.byteCount))
        remainingConstraint.fixedPrefix = nil
        let result = self.evaluateAsIs(
            engine: engine,
            input: String(input.dropFirst(fixedPrefix.rubyCount)),
            inputCursorPosition: inputCursorPosition.map { $0 - fixedPrefix.rubyCount },
            candidate: remainingCandidate,
            requestRichCandidates: requestRichCandidates,
            prefixConstraint: remainingConstraint,
            versionDependentConfig: self.appendingLeftSideContext(String(decoding: fixed, as: UTF8.self), to: versionDependentConfig),
            memoizationCache: memoizationCache,
            previousEvaluationPrompt: &previousEvaluationPrompt
        )
        return self.prepending(fixed, to: result)
    }

    private static func evaluateAsIs(
        engine: ZenzEngine,
        input: String,
        inputCursorPosition: Int? = nil,
        candidate: Candidate,
        requestRichCandidates: Bool,
        prefixConstraint: Kana2Kanji.PrefixConstraint,
        versionDependentConfig: ConvertRequestOptions.ZenzaiVersionDependentMode,
        memoizationCache: ZenzaiMemoizationCache,
        previousEvaluationPrompt: inout String?
    ) -> CandidateEvaluationResult {
        debug("Evaluate (ZenzInfer)", candidate)
        var userDictionaryPrompt = ""
        for item in candidate.data where item.metadata.contains(.isFromUserDictionary) {
            userDictionaryPrompt += "\(item.word)(\(item.ruby.toHiragana()))"
        }
        let prompt = ZenzPromptBuilder.candidateEvaluationPrompt(
            input: input,
            inputCursorPosition: inputCursorPosition,
            userDictionaryPrompt: userDictionaryPrompt,
            versionDependentConfig: versionDependentConfig
        )
        let candidateTextForEvaluation = ZenzCandidateEvaluator.candidateTextForEvaluation(
            candidateText: candidate.text,
            input: input,
            inputCursorPosition: inputCursorPosition,
            versionDependentConfig: versionDependentConfig
        )
        // llama経路の normalizeForModel と同じ前処理。previousEvaluationPrompt と
        // キャッシュキーの同一性判定にだけ使う (トークン化はZenzInfer側の規則で行う)。
        let normalizedPrompt = self.normalizeForModel(prompt)
        let reusesAddressedPrefix = previousEvaluationPrompt == normalizedPrompt && !requestRichCandidates
        defer {
            previousEvaluationPrompt = normalizedPrompt
        }
        let cacheKey = ZenzEvaluationCacheKey(
            prompt: prompt,
            candidateTextForEvaluation: candidateTextForEvaluation,
            originalCandidateText: candidate.text,
            prefixConstraint: prefixConstraint,
            requestRichCandidates: requestRichCandidates,
            reusesAddressedPrefix: reusesAddressedPrefix,
            candidateSegments: candidate.data.map {
                .init(
                    word: $0.word,
                    ruby: $0.ruby,
                    isLearned: $0.metadata.contains(.isLearned),
                    isFromUserDictionary: $0.metadata.contains(.isFromUserDictionary)
                )
            }
        )
        if let cached = memoizationCache.cachedEvaluation(for: cacheKey) {
            return cached
        }
        func finish(_ result: CandidateEvaluationResult) -> CandidateEvaluationResult {
            if result != .error {
                memoizationCache.cacheEvaluation(result, for: cacheKey)
            }
            return result
        }

        guard let promptTokens = self.promptTokens(engine: engine, prompt: prompt),
              let candidateTokens = self.textTokens(engine: engine, candidateTextForEvaluation, kana: false) else {
            debug("ZenzInfer evaluate: tokenization failed")
            return .error
        }
        guard let eosToken = self.eosToken(engine: engine) else {
            return .error
        }

        // 前回の評価とプロンプトが同じ場合、前方一致する制約済み接頭辞は再判定しない
        let addressedTokens: [UInt16]
        if reusesAddressedPrefix {
            var prefix = ""
            for character in candidate.text {
                let newPrefix = prefix + String(character)
                if prefixConstraint.constraint.hasPrefix(newPrefix.utf8) {
                    prefix = newPrefix
                } else {
                    break
                }
            }
            addressedTokens = self.textTokens(engine: engine, prefix, kana: false) ?? []
        } else {
            addressedTokens = []
        }

        // 学習・ユーザ辞書の単語は先頭のtokenで採否を判断し、以降のtokenは表記のまま残す
        let tokenByteCounts = candidateTokens.map { (try? engine.piece($0))?.count ?? 0 }
        let userWordContinuations: [Bool]? = if candidate.data.contains(where: { !$0.metadata.isDisjoint(with: Self.userWordMetadata) }) {
            ZenzCandidateEvaluator.userWordContinuations(
                data: candidate.data,
                text: candidate.text,
                tokenByteCounts: tokenByteCounts,
                normalize: self.normalizeForModel
            )
        } else {
            nil
        }
        let learnedTokenPriorities: [Float]?
        if candidate.data.contains(where: { !$0.metadata.isDisjoint(with: Self.userWordMetadata) }) {
            let candidateLearnedTokens = candidate.data.flatMap { element -> [Float] in
                let count = self.textTokens(engine: engine, element.word, kana: false)?.count ?? 0
                return Array(
                    repeating: !element.metadata.isDisjoint(with: Self.userWordMetadata) ? logf(self.learningPriority(data: element)) : 0,
                    count: count
                )
            }
            if candidateLearnedTokens.count >= candidateTokens.count {
                learnedTokenPriorities = Array(candidateLearnedTokens.prefix(candidateTokens.count))
            } else {
                learnedTokenPriorities = candidateLearnedTokens + Array(
                    repeating: 0,
                    count: candidateTokens.count - candidateLearnedTokens.count
                )
            }
        } else {
            learnedTokenPriorities = nil
        }

        var score: Float = 0
        var alternatives: [(probabilityRatio: Float, constraint: [UInt8])] = []

        for index in addressedTokens.count ..< candidateTokens.count {
            let logits: [Float]
            do {
                logits = try engine.evaluate(tokens: promptTokens + candidateTokens[..<index])
            } catch {
                debug("ZenzInfer evaluate: evaluation failed: \(error)")
                return .error
            }
            guard logits.count == engine.vocabSize, !logits.isEmpty else {
                return .error
            }
            // 上位3件 (最大 + 代替候補2件) を取る
            var top: [(token: UInt16, logit: Float)] = []
            for (token, logit) in logits.enumerated() where logit.isFinite {
                let item = (token: UInt16(token), logit: logit)
                if let last = top.last, top.count >= 3, item.logit <= last.logit {
                    continue
                }
                top.append(item)
                top.sort { $0.logit > $1.logit }
                if top.count > 3 {
                    top.removeLast()
                }
            }
            guard let maxItem = top.first else {
                return .error
            }
            let tokenID = candidateTokens[index]
            let continuesUserWord = userWordContinuations.map {
                index < $0.count && $0[index]
            } ?? false
            if maxItem.token != tokenID, !continuesUserWord {
                if maxItem.token == eosToken {
                    let prefixBytes = candidateTokens[..<index].flatMap { (try? engine.piece($0)) ?? [] }
                    return finish(.wholeResult(String(decoding: prefixBytes, as: UTF8.self)))
                }
                let learnedPriority = learnedTokenPriorities.map {
                    index < $0.count ? $0[index] : 0
                } ?? 0
                // softmaxの正規化項は両辺で相殺されるため、logitのまま比較できる。
                let preferLearnedToken = learnedPriority > 0
                    && logits[Int(tokenID)] + learnedPriority > maxItem.logit
                if !preferLearnedToken {
                    let prefixBytes = candidateTokens[..<index].flatMap { (try? engine.piece($0)) ?? [] }
                    let maxPiece = (try? engine.piece(maxItem.token)) ?? []
                    return finish(.fixRequired(prefixConstraint: prefixBytes + maxPiece))
                }
            } else if !continuesUserWord, requestRichCandidates {
                let prefixBytes = candidateTokens[..<index].flatMap { (try? engine.piece($0)) ?? [] }
                for item in top.dropFirst() {
                    let piece = (try? engine.piece(item.token)) ?? []
                    alternatives.append((
                        probabilityRatio: expf(item.logit - maxItem.logit),
                        constraint: prefixBytes + piece
                    ))
                }
            }
            // この値は順位付けには使われない。正規化項の全語彙走査を避けるため、
            // 等価な順位を持つ未正規化logitを蓄積する。
            score += maxItem.logit
        }
        let alternativeConstraints = alternatives
            .sorted { $0.probabilityRatio > $1.probabilityRatio }
            .prefix(5)
            .map {
                CandidateEvaluationResult.AlternativeConstraint(
                    probabilityRatio: $0.probabilityRatio,
                    prefixConstraint: $0.constraint
                )
            }
        return finish(.pass(score: score, alternativeConstraints: alternativeConstraints))
    }

    // MARK: - トークン化

    /// プロンプト文字列をZenzInfer内部のプロンプト構築と一致するトークン列にする。
    /// マーカー (U+EE00...U+EE08) はマーカー文字列のtokenize、EE00の直後の読みは
    /// .kanaモード相当、それ以外のテキストは.textモード相当で処理する。
    private static func promptTokens(engine: ZenzEngine, prompt: String) -> [UInt16]? {
        var tokens: [UInt16] = []
        var run = ""
        var kanaMode = false
        func flush() -> Bool {
            guard !run.isEmpty else {
                return true
            }
            guard let runTokens = self.textTokens(engine: engine, run, kana: kanaMode) else {
                return false
            }
            tokens += runTokens
            run = ""
            return true
        }
        for character in prompt {
            if let scalar = character.unicodeScalars.first,
               character.unicodeScalars.count == 1,
               (0xEE00 ... 0xEE08).contains(scalar.value) {
                guard flush() else {
                    return nil
                }
                guard let markerTokens = try? engine.tokenize(String(character)) else {
                    return nil
                }
                tokens += markerTokens
                switch scalar.value {
                case 0xEE00:
                    kanaMode = true
                case 0xEE01:
                    kanaMode = false
                case 0xEE08:
                    break // アライメント区切りは読みの途中に挿入されるためモードを維持する
                default:
                    kanaMode = false
                }
            } else {
                run.append(character)
            }
        }
        guard flush() else {
            return nil
        }
        return tokens
    }

    /// .text / .kanaモード相当の文字単位トークン化。
    /// 改行は捨て、半角空白は全角空白にし、全角英数は半角にし、
    /// kanaモードではひらがなをカタカナにする (ZenzInferのencodeの規則)。
    private static func textTokens(engine: ZenzEngine, _ text: String, kana: Bool) -> [UInt16]? {
        var tokens: [UInt16] = []
        for character in text {
            if character == "\n" || character == "\r" {
                continue
            }
            // マーカー類はテキスト規則ではなくマーカーとして扱う
            if let scalar = character.unicodeScalars.first,
               character.unicodeScalars.count == 1,
               (0xEE00 ... 0xEE08).contains(scalar.value) {
                guard let markerTokens = try? engine.tokenize(String(character)) else {
                    return nil
                }
                tokens += markerTokens
                continue
            }
            var string = String(character)
            if character == " " {
                string = "\u{3000}"
            } else if let scalar = character.unicodeScalars.first, character.unicodeScalars.count == 1 {
                let value = scalar.value
                if (0xFF01 ... 0xFF5E).contains(value), let halfwidth = UnicodeScalar(value - 0xFEE0) {
                    string = String(halfwidth)
                } else if kana, (0x3041 ... 0x3096).contains(value), let katakana = UnicodeScalar(value + 0x60) {
                    string = String(katakana)
                }
            }
            guard let charTokens = try? engine.tokenize(string) else {
                return nil
            }
            tokens += charTokens
        }
        return tokens
    }

    /// モデルのEOSトークン ("</s>" のピースを持つトークン) を探す。
    private static func eosToken(engine: ZenzEngine) -> UInt16? {
        for token in 0 ..< UInt16(min(engine.vocabSize, 4096)) {
            if let piece = try? engine.piece(token), piece == [0x3C, 0x2F, 0x73, 0x3E] {
                return token
            }
        }
        return nil
    }

    // MARK: - llama経路と共通の補助

    private static let userWordMetadata: DicdataElementMetadata = [.isLearned, .isFromUserDictionary]

    private static func normalizeForModel(_ text: String) -> String {
        text.replacingOccurrences(of: " ", with: "\u{3000}").replacingOccurrences(of: "\n", with: "")
    }

    private static func appendingLeftSideContext(_ text: String, to config: ConvertRequestOptions.ZenzaiVersionDependentMode) -> ConvertRequestOptions.ZenzaiVersionDependentMode {
        switch config {
        case .v2(var mode):
            mode.leftSideContext = (mode.leftSideContext ?? "") + text
            return .v2(mode)
        case .v3(var mode):
            mode.leftSideContext = (mode.leftSideContext ?? "") + text
            return .v3(mode)
        }
    }

    private static func prepending(_ fixed: [UInt8], to result: CandidateEvaluationResult) -> CandidateEvaluationResult {
        switch result {
        case .error:
            return .error
        case .pass(let score, let alternativeConstraints):
            return .pass(
                score: score,
                alternativeConstraints: alternativeConstraints.map {
                    .init(probabilityRatio: $0.probabilityRatio, prefixConstraint: fixed + $0.prefixConstraint)
                }
            )
        case .fixRequired(let prefixConstraint):
            return .fixRequired(prefixConstraint: fixed + prefixConstraint)
        case .wholeResult(let wholeResult):
            return .wholeResult(String(decoding: fixed, as: UTF8.self) + wholeResult)
        }
    }

    private static func learningPriority(data: DicdataElement) -> Float {
        // 文字数の長い候補ほど優先的に適用されるようにする
        // 積極的な複合語化の効果を期待
        if 1 <= data.ruby.count && data.ruby.count <= 4 {
            Float(data.ruby.count + 2)
        } else if 5 <= data.ruby.count && data.ruby.count <= 15 {
            Float(data.ruby.count * 2)
        } else {
            30
        }
    }
}
#endif
