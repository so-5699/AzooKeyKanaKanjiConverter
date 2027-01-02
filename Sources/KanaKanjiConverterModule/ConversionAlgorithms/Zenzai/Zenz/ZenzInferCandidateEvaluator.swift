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
/// - addressed prefixの再判定スキップはllama版と同様に行う。logits自体は
///   evaluate() の内部KVキャッシュが接頭辞を再利用して得る
/// - パーソナライゼーション (n-gramによるlogit調整) は未対応。
///   呼び出し側は personalizationMode != nil の場合にscore方式へフォールバックする
/// トークン化結果のキャッシュ。`Zenz` インスタンスが保持し、評価のたびに渡す。
/// 呼び出しは `Zenz.candidateEvaluate` の `inferenceLock` 内でのみ行われるため、
/// アクセスは常に直列化されており追加のロックは不要。寿命もエンジンと一致する。
final class ZenzTokenizationCache {
    /// プロンプトは入力が進めば文脈も変わるため、直近の1件だけを覚える。
    var promptEntry: (prompt: String, tokens: [UInt16])?
    /// 候補テキストのトークン化はテキストだけから決まるため、小さな辞書で覚える。
    var candidateEntries: [String: ZenzInferCandidateEvaluator.CandidateTokenization] = [:]
}

struct ZenzInferCandidateEvaluator {
    static func evaluate(
        engine: ZenzEngine,
        eosToken: UInt16,
        input: String,
        inputCursorPosition: Int? = nil,
        candidate: Candidate,
        requestRichCandidates: Bool,
        prefixConstraint: Kana2Kanji.PrefixConstraint,
        versionDependentConfig: ConvertRequestOptions.ZenzaiVersionDependentMode,
        memoizationCache: ZenzaiMemoizationCache,
        previousEvaluationPrompt: inout String?,
        tokenizationCache: ZenzTokenizationCache
    ) -> CandidateEvaluationResult {
        // 固定された部分の扱いはllama経路と同一。
        guard let fixedPrefix = prefixConstraint.fixedPrefix,
              candidate.text.utf8.count >= fixedPrefix.byteCount,
              input.count >= fixedPrefix.rubyCount else {
            return self.evaluateAsIs(
                engine: engine,
                eosToken: eosToken,
                input: input,
                inputCursorPosition: inputCursorPosition,
                candidate: candidate,
                requestRichCandidates: requestRichCandidates,
                prefixConstraint: prefixConstraint,
                versionDependentConfig: versionDependentConfig,
                memoizationCache: memoizationCache,
                previousEvaluationPrompt: &previousEvaluationPrompt,
                tokenizationCache: tokenizationCache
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
                eosToken: eosToken,
                input: String(input.dropFirst(fixedPrefix.rubyCount)),
            inputCursorPosition: inputCursorPosition.map { $0 - fixedPrefix.rubyCount },
            candidate: remainingCandidate,
            requestRichCandidates: requestRichCandidates,
            prefixConstraint: remainingConstraint,
            versionDependentConfig: self.appendingLeftSideContext(String(decoding: fixed, as: UTF8.self), to: versionDependentConfig),
            memoizationCache: memoizationCache,
            previousEvaluationPrompt: &previousEvaluationPrompt,
            tokenizationCache: tokenizationCache
        )
        return self.prepending(fixed, to: result)
    }

    private static func evaluateAsIs(
        engine: ZenzEngine,
        eosToken: UInt16,
        input: String,
        inputCursorPosition: Int? = nil,
        candidate: Candidate,
        requestRichCandidates: Bool,
        prefixConstraint: Kana2Kanji.PrefixConstraint,
        versionDependentConfig: ConvertRequestOptions.ZenzaiVersionDependentMode,
        memoizationCache: ZenzaiMemoizationCache,
        previousEvaluationPrompt: inout String?,
        tokenizationCache: ZenzTokenizationCache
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
            backendTag: "zenzInfer",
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

        guard let promptTokens = self.promptTokens(engine: engine, prompt: prompt, cache: tokenizationCache),
              let candidateTokenization = self.candidateTokenization(engine: engine, candidateTextForEvaluation, cache: tokenizationCache) else {
            debug("ZenzInfer evaluate: tokenization failed")
            return .error
        }
        let candidateTokens = candidateTokenization.tokens
        // トークン index 直前までの候補接頭辞を、可能な限り原文のバイト列で返す。
        // トークン化時の正規化 (全角英数の半角化など) で化けた文字を制約や結果に
        // 混ぜないため。文字境界に一致しない場合はピースの連結にフォールバックする。
        func prefixBytes(upToToken index: Int) -> [UInt8] {
            if candidateTokenization.isCleanBoundary(before: index), index > 0 {
                return Array(candidateTextForEvaluation.utf8.prefix(candidateTokenization.byteEnds[index - 1]))
            }
            return candidateTokens[..<index].flatMap { (try? engine.piece($0)) ?? [] }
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

        // 学習・ユーザ辞書の単語は先頭のtokenで採否を判断し、以降のtokenは表記のまま残す。
        // tokenByteCounts はこの分岐の中でしか使わないため、ここでだけ計算する
        // (通常の候補では全トークン分の piece 取得が丸ごと無駄になっていた)。
        // 学習・ユーザ辞書由来かどうかは、この先の2か所で使うため1回だけ調べる。
        let hasUserWord = candidate.data.contains(where: { !$0.metadata.isDisjoint(with: Self.userWordMetadata) })
        let userWordContinuations: [Bool]? = if hasUserWord {
            ZenzCandidateEvaluator.userWordContinuations(
                data: candidate.data,
                text: candidate.text,
                tokenByteCounts: candidateTokens.map { (try? engine.piece($0))?.count ?? 0 },
                normalize: self.normalizeForTokenBytes
            )
        } else {
            nil
        }
        let learnedTokenPriorities: [Float]?
        if hasUserWord {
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

        // 評価入力はループの外で組み立て、候補トークンを1つずつ足していく
        // (従来はトークン位置ごとに配列を新規確保・コピーしていた)。
        var inputTokens = promptTokens
        inputTokens.reserveCapacity(promptTokens.count + candidateTokens.count)
        inputTokens.append(contentsOf: candidateTokens[..<addressedTokens.count])

        for index in addressedTokens.count ..< candidateTokens.count {
            defer {
                inputTokens.append(candidateTokens[index])
            }
            let logits: [Float]
            do {
                logits = try engine.evaluate(inputTokens)
            } catch {
                debug("ZenzInfer evaluate: evaluation failed: \(error)")
                return .error
            }
            guard logits.count == engine.vocabSize, !logits.isEmpty else {
                return .error
            }
            // 上位3件 (最大 + 代替候補2件) を取る。従来は挿入＋ソートを繰り返して
            // いたが、結果は「logit降順・同点はtoken ID昇順 (先勝ち)」と等価なため、
            // ソートなしの単一走査で同じ結果が得られる。rich候補が不要な場合は
            // 最大の1件だけを追う (2位・3位は rich 候補生成でしか使わない)。
            var top: [(token: UInt16, logit: Float)] = []
            if requestRichCandidates {
                var first: (token: Int, logit: Float) = (-1, -.infinity)
                var second: (token: Int, logit: Float) = (-1, -.infinity)
                var third: (token: Int, logit: Float) = (-1, -.infinity)
                for (token, logit) in logits.enumerated() where logit.isFinite {
                    // 3位以下は順位に影響しないため読み飛ばす (third が
                    // 初期値のうちは logit <= -.infinity にならず素通りする)。
                    if logit <= third.logit {
                        continue
                    }
                    if logit > first.logit {
                        third = second
                        second = first
                        first = (token, logit)
                    } else if logit > second.logit {
                        third = second
                        second = (token, logit)
                    } else if logit > third.logit {
                        third = (token, logit)
                    }
                }
                if first.token >= 0 {
                    top.append((token: UInt16(first.token), logit: first.logit))
                }
                if second.token >= 0 {
                    top.append((token: UInt16(second.token), logit: second.logit))
                }
                if third.token >= 0 {
                    top.append((token: UInt16(third.token), logit: third.logit))
                }
            } else {
                var best: (token: Int, logit: Float) = (-1, -.infinity)
                for (token, logit) in logits.enumerated() where logit.isFinite && logit > best.logit {
                    best = (token, logit)
                }
                if best.token >= 0 {
                    top.append((token: UInt16(best.token), logit: best.logit))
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
                    return finish(.wholeResult(String(decoding: prefixBytes(upToToken: index), as: UTF8.self)))
                }
                let learnedPriority = learnedTokenPriorities.map {
                    index < $0.count ? $0[index] : 0
                } ?? 0
                // softmaxの正規化項は両辺で相殺されるため、logitのまま比較できる。
                let preferLearnedToken = learnedPriority > 0
                    && logits[Int(tokenID)] + learnedPriority > maxItem.logit
                if !preferLearnedToken {
                    let maxPiece = (try? engine.piece(maxItem.token)) ?? []
                    return finish(.fixRequired(prefixConstraint: prefixBytes(upToToken: index) + maxPiece))
                }
            } else if !continuesUserWord, requestRichCandidates {
                let prefix = prefixBytes(upToToken: index)
                for item in top.dropFirst() {
                    let piece = (try? engine.piece(item.token)) ?? []
                    alternatives.append((
                        probabilityRatio: expf(item.logit - maxItem.logit),
                        constraint: prefix + piece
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
    private static func promptTokens(engine: ZenzEngine, prompt: String, cache: ZenzTokenizationCache) -> [UInt16]? {
        if let entry = cache.promptEntry, entry.prompt == prompt {
            return entry.tokens
        }
        let tokens = self.tokenizePrompt(engine: engine, prompt: prompt)
        if let tokens {
            cache.promptEntry = (prompt: prompt, tokens: tokens)
        }
        return tokens
    }

    private static func tokenizePrompt(engine: ZenzEngine, prompt: String) -> [UInt16]? {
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
            if character == "\n" || character == "\r" || character == "\r\n" {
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

    /// モデルのEOSトークン ("</s>" のピースを持つトークン) を全語彙走査で探す。
    /// キャッシュは持たない。呼び出し側 (`Zenz`) がインスタンスプロパティに
    /// 結果を保持し、エンジンごとに1回だけこの探索が走るようにする。
    /// 以前はstatic辞書に `ObjectIdentifier(engine)` をキーとして保持していたが、
    /// エンジン解放後に同じアドレスへ別モデルが確保されると古いEOSを誤って返す
    /// リスクがあるため廃止した。
    static func findEosToken(engine: ZenzEngine) -> UInt16? {
        for id in 0 ..< engine.vocabSize where id <= Int(UInt16.max) {
            if let piece = try? engine.piece(UInt16(id)), piece == [0x3C, 0x2F, 0x73, 0x3E] {
                return UInt16(id)
            }
        }
        return nil
    }

    /// 候補テキストのトークン列と、各トークンの由来する文字のバイト範囲 (原文UTF-8)。
    struct CandidateTokenization {
        var tokens: [UInt16] = []
        var byteStarts: [Int] = []
        var byteEnds: [Int] = []
        /// 改行を含む場合はピース連結にフォールバックさせる
        var forcePiecewise = false

        /// トークン index の直前が文字境界に一致するか (原文バイト列で切り取れるか)
        func isCleanBoundary(before index: Int) -> Bool {
            if index == 0 {
                return true
            }
            if forcePiecewise {
                return false
            }
            if index >= tokens.count {
                return true
            }
            return byteStarts[index] == byteEnds[index - 1]
        }
    }

    /// 候補テキストを .textモード相当でトークン化し、由来する文字の範囲も記録する。
    private static func candidateTokenization(engine: ZenzEngine, _ text: String, cache: ZenzTokenizationCache) -> CandidateTokenization? {
        // トークン化はテキストだけから決まる (入力位置・制約・文脈設定には依存しない)。
        if let cached = cache.candidateEntries[text] {
            return cached
        }
        let result = self.tokenizeCandidate(engine: engine, text)
        if let result {
            if cache.candidateEntries.count >= 64 {
                cache.candidateEntries.removeAll()
            }
            cache.candidateEntries[text] = result
        }
        return result
    }

    private static func tokenizeCandidate(engine: ZenzEngine, _ text: String) -> CandidateTokenization? {
        var result = CandidateTokenization()
        result.forcePiecewise = text.contains("\n") || text.contains("\r")
        var offset = 0
        for character in text {
            let byteCount = character.utf8.count
            defer {
                offset += byteCount
            }
            if character == "\n" || character == "\r" || character == "\r\n" {
                continue
            }
            let charTokens: [UInt16]?
            if let scalar = character.unicodeScalars.first,
               character.unicodeScalars.count == 1,
               (0xEE00 ... 0xEE08).contains(scalar.value) {
                charTokens = try? engine.tokenize(String(character))
            } else {
                var string = String(character)
                if character == " " {
                    string = "\u{3000}"
                } else if let scalar = character.unicodeScalars.first, character.unicodeScalars.count == 1 {
                    let value = scalar.value
                    if (0xFF01 ... 0xFF5E).contains(value), let halfwidth = UnicodeScalar(value - 0xFEE0) {
                        string = String(halfwidth)
                    }
                }
                charTokens = try? engine.tokenize(string)
            }
            guard let charTokens else {
                return nil
            }
            for token in charTokens {
                result.tokens.append(token)
                result.byteStarts.append(offset)
                result.byteEnds.append(offset + byteCount)
            }
        }
        return result
    }

    // MARK: - llama経路と共通の補助

    private static let userWordMetadata: DicdataElementMetadata = [.isLearned, .isFromUserDictionary]

    private static func normalizeForModel(_ text: String) -> String {
        text.replacingOccurrences(of: " ", with: "\u{3000}").replacingOccurrences(of: "\n", with: "")
    }

    /// トークン化後のピースのバイト数と一致する正規化。
    /// 改行除去・半角空白の全角化に加えて全角英数を半角にする
    /// (ひらがな→カタカナはバイト数が変わらないため不要)。
    private static func normalizeForTokenBytes(_ text: String) -> String {
        var result = ""
        for character in text {
            if character == "\n" || character == "\r" || character == "\r\n" {
                continue
            }
            if character == " " {
                result.append("\u{3000}")
                continue
            }
            if let scalar = character.unicodeScalars.first, character.unicodeScalars.count == 1,
               (0xFF01 ... 0xFF5E).contains(scalar.value), let halfwidth = UnicodeScalar(scalar.value - 0xFEE0) {
                result.append(Character(halfwidth))
                continue
            }
            result.append(character)
        }
        return result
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
