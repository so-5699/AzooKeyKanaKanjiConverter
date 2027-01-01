import EfficientNGram
package import Foundation
import SwiftUtils
#if ZenzInfer
import ZenzInfer
#endif

/// 同一モデルのnative contextをConverter間で共有する。
///
/// CPU推論を直列化することで、複数Converterが同時に18 MiBのKV cacheを保持する
/// ことを避ける。context内のKV再利用は毎回完全なtoken prefixを照合するため、
/// セッションを跨いでも推論結果には影響しない。
private final class SharedZenzCache: @unchecked Sendable {
    static let shared = SharedZenzCache()

    private init() {
        self.cache.countLimit = 1
    }

    func zenz(resourceURL: URL) throws -> Zenz {
        try self.lock.withLock {
            let key = resourceURL.absoluteString as NSString
            if let cached = self.cache.object(forKey: key) {
                return cached
            }
            let zenz = try Zenz(resourceURL: resourceURL)
            self.cache.setObject(zenz, forKey: key)
            return zenz
        }
    }

    private let cache = NSCache<NSString, Zenz>()
    private let lock = NSLock()
}

package final class Zenz {
    package var resourceURL: URL
    private var zenzContext: ZenzContext?
    private let modelPath: String
    private let inferenceLock = NSLock()
    #if ZenzInfer
    private var zenzInferEngine: ZenzEngine?
    private var zenzInferEngineUnavailable = false
    /// ZenzInferエンジンのEOSトークンIDと、その探索が済んだかどうか。
    /// エンジンを保持するこのインスタンス自身に持たせることで、キャッシュの
    /// 寿命がエンジンと一致する (static辞書 + ObjectIdentifierキーでは、解放後の
    /// アドレス再利用で別モデルのEOSを誤って返すリスクがあった)。
    private var zenzInferEosToken: UInt16?
    private var zenzInferEosTokenResolved = false
    #endif

    package static func shared(resourceURL: URL) throws -> Zenz {
        try SharedZenzCache.shared.zenz(resourceURL: resourceURL)
    }

    init(resourceURL: URL) throws {
        self.resourceURL = resourceURL
        // macOS 13〜15 の path(percentEncoded:) は相対 URL を baseURL に対して解決しない。
        let absoluteURL = resourceURL.absoluteURL
        #if canImport(Darwin)
        if #available(iOS 16, macOS 13, *) {
            self.modelPath = absoluteURL.path(percentEncoded: false)
        } else {
            // this is not percent-encoded
            self.modelPath = absoluteURL.path
        }
        #else
        // this is not percent-encoded
        self.modelPath = absoluteURL.path
        #endif
        do {
            self.zenzContext = try ZenzContext.createContext(path: self.modelPath)
            debug("Loaded model \(resourceURL.lastPathComponent)")
        } catch {
            // ZenzInferバックエンド専用で使う場合、llama.cppで読めないモデル
            // (zenz-v3.5のカスタムアーキテクチャ等) でもZenz自体は生成できる必要がある。
            // llama側の失敗は致命扱いにせず、llama経路の呼び出しが .error を返す形に縮退する。
            self.zenzContext = nil
            debug("Zenz: llama backend could not load model (ZenzInfer backend may still work): \(error)")
        }
    }

    #if ZenzInfer
    /// ZenzInferエンジンを遅延生成する。モデル読み込みに失敗したら以後は再試行しない。
    func zenzInferEngineIfAvailable() -> ZenzEngine? {
        if let zenzInferEngine {
            return zenzInferEngine
        }
        if zenzInferEngineUnavailable {
            return nil
        }
        do {
            // contextはモデルの上限 (zenz-v3.5-xsmallは256) に合わせる。
            // 上限を超えると zenz_open が InvalidContext で失敗し、評価が一切動かなくなる。
            let engine = try ZenzEngine(modelPath: self.modelPath, threads: 4, context: 256)
            self.zenzInferEngine = engine
            return engine
        } catch {
            self.zenzInferEngineUnavailable = true
            debug("Zenz: ZenzInfer could not load model: \(error)")
            return nil
        }
    }

    /// EOSトークンIDを解決し、このインスタンスにキャッシュして返す。
    /// 呼び出しは `candidateEvaluate` の `inferenceLock` 内でのみ行われるため、
    /// キャッシュへのアクセスは常に直列化されており追加のロックは不要。
    func resolvedZenzInferEosToken(engine: ZenzEngine) -> UInt16? {
        if self.zenzInferEosTokenResolved {
            return self.zenzInferEosToken
        }
        // 見つからなかった場合は「解決済み」にしない (失敗を固定すると、
// 以後ずっと評価エラーで抜け続けるため)。次回呼び出しで再試行する。
        guard let token = ZenzInferCandidateEvaluator.findEosToken(engine: engine) else {
            return nil
        }
        self.zenzInferEosToken = token
        self.zenzInferEosTokenResolved = true
        return token
    }

    /// 一時診断 (revert前提): 本体アプリ側の SharedStore.appGroupKey と同じ候補順で
    /// App Group 名を解決する。AZKKC からは AzooKeyUtils を参照できないため、
    /// 解決ロジックだけを複製している。サイドロード時は署名ツールが App Group を
    /// Team ID 付きの名前に書き換えるため、固定名では共有先に届かない。
    private static let zenzRescueDebugAppGroupKey: String = {
        var appBundleURL = Bundle.main.bundleURL
        if appBundleURL.pathExtension == "appex" {
            // 拡張からは本体アプリのバンドルを辿る
            appBundleURL = appBundleURL.deletingLastPathComponent().deletingLastPathComponent()
        }
        let appBundle = Bundle(url: appBundleURL)
        var candidates: [String] = []
        // 1. Info.plistのALTAppGroups (AltStore系ツールが書き込む)
        if let groups = appBundle?.object(forInfoDictionaryKey: "ALTAppGroups") as? [String] {
            candidates.append(contentsOf: groups)
        }
        // 2. 内蔵プロビジョニングプロファイルのapplication-groups
        //    (拡張自身と本体アプリの両方を見る)
        var profileBundleURLs = [Bundle.main.bundleURL]
        if appBundleURL != Bundle.main.bundleURL {
            profileBundleURLs.append(appBundleURL)
        }
        for profileBundleURL in profileBundleURLs {
            if let data = try? Data(contentsOf: profileBundleURL.appendingPathComponent("embedded.mobileprovision")),
               let text = String(data: data, encoding: .isoLatin1),
               let keyRange = text.range(of: "com.apple.security.application-groups"),
               let arrayStart = text.range(of: "<array>", range: keyRange.upperBound..<text.endIndex),
           let arrayEnd = text.range(of: "</array>", range: arrayStart.upperBound..<text.endIndex) {
            var rest = text[arrayStart.upperBound..<arrayEnd.lowerBound]
            while let open = rest.range(of: "<string>"),
                  let close = rest.range(of: "</string>", range: open.upperBound..<rest.endIndex) {
                candidates.append(String(rest[open.upperBound..<close.lowerBound]))
                rest = rest[close.upperBound...]
            }
           }
        }
        // 3. 本体アプリのBundle ID末尾のTeam IDから推定する名前
        if let bundleID = appBundle?.bundleIdentifier,
           let team = bundleID.split(separator: ".").last, team.count == 10 {
            candidates.append("group.com.azooKey.keyboard.\(team)")
        }
        // 4. 従来の名前 (通常のビルドはこちら)
        candidates.append("group.com.azooKey.keyboard")
        for candidate in candidates where FileManager.default.containerURL(forSecurityApplicationGroupIdentifier: candidate) != nil {
            return candidate
        }
        return "group.com.azooKey.keyboard"
    }()

    /// 一時診断 (revert前提): 入口記録をプロセス内で1回だけに絞るためのフラグ。
    private var zenzDiagEntryLogged = false

    /// 一時診断 (revert前提): スコア救済の実行記録を App Group の UserDefaults に残し、
    /// 本体アプリのカスタムタブ管理画面から読めるようにする。
    private func zenzRescueDebugLog(_ line: String) {
        // 拡張プロセス内の標準UserDefaultsにも必ず残す
        // (App Group経由で届かない場合に「しんだん」候補から回収するため)。
        let localKey = "zenzFullRescueDebugLocal"
        var localText = UserDefaults.standard.string(forKey: localKey) ?? ""
        if localText.isEmpty {
            localText = "appGroupKey=" + Self.zenzRescueDebugAppGroupKey
        }
        localText += "\n" + line
        if localText.count > 12000 {
            localText = String(localText.suffix(12000))
        }
        UserDefaults.standard.set(localText, forKey: localKey)
        guard let defaults = UserDefaults(suiteName: Self.zenzRescueDebugAppGroupKey) else {
            return
        }
        let key = "zenzFullRescueDebug"
        var text = defaults.string(forKey: key) ?? ""
        if text.isEmpty {
            text = "appGroupKey=" + Self.zenzRescueDebugAppGroupKey
        }
        text += "\n" + line
        if text.count > 12000 {
            text = String(text.suffix(12000))
        }
        defaults.set(text, forKey: key)
    }

    /// スコア救済: なぞり方式の評価器が `.pass` させた候補について、候補全体の
    /// 合計スコア (ZenzInferの `score`) を比べ直し、合計スコアで厳密に上回る
    /// 別候補がいればその候補を `.wholeResult` として返す。救済しない場合は nil。
    ///
    /// なぞり方式は各トークン位置の予測で判定するため、合計スコアでは勝つ候補が
    /// 1トークン目で僅差負けすると拾えない (例: ハシ＋右文脈「を渡る」で、合計では
    /// 橋が勝つが1トークン目は「は」が僅差で勝ち、「はし」がそのまま通る)。
    /// その取りこぼしへの保険として、スコア方式 (ZenzInferBackend) と同じ
    /// プロンプト文脈で候補を採点し直す。
    /// 呼び出しは `candidateEvaluate` の `inferenceLock` 内でのみ行われる。
    private func scoreRescue(
        engine: ZenzEngine,
        convertTarget: String,
        passedCandidate: Candidate,
        candidates: [Candidate],
        rescueCandidates: [Candidate] = [],
        versionDependentConfig: ConvertRequestOptions.ZenzaiVersionDependentMode
    ) -> CandidateEvaluationResult? {
        // ZenzInfer側の型はAZKKC側の `ZenzContext` と同名のため、モジュール名で修飾する
        // (ZenzInferBackend.evaluateWithZenzInfer と同じ文脈の渡し方)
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
        // 比較対象は、制約で絞られる前の候補一覧 (rescueCandidates) を優先する。
        // 制約適用後の一覧だけでは、区切り方の違う候補が漏れるため。
        // 読みが対象と完全一致する候補を先に並べ、上限は20件とする。
        // 通った候補は比較の基準として必ず含める。
        let source = rescueCandidates.isEmpty ? candidates : rescueCandidates
        var seen = Set<String>()
        let unique = source.filter { seen.insert($0.text).inserted }
        let targetRuby = convertTarget.toKatakana()
        let exactReading = unique.filter { $0.data.reduce(into: "") { $0 += $1.ruby } == targetRuby }
        let otherReading = unique.filter { $0.data.reduce(into: "") { $0 += $1.ruby } != targetRuby }
        var orderedTexts = (exactReading + otherReading).map(\.text)
        if !orderedTexts.contains(passedCandidate.text) {
            orderedTexts.insert(passedCandidate.text, at: 0)
        }
        let candidateTexts = Array(orderedTexts.prefix(20))
        guard candidateTexts.count > 1,
              let passedIndex = candidateTexts.firstIndex(of: passedCandidate.text) else {
            self.zenzRescueDebugLog("rescue nil: candidateCount=\(candidateTexts.count)")
            return nil
        }
        guard let scores = try? engine.score(
            reading: convertTarget.toKatakana().toHiragana(),
            candidates: candidateTexts,
            context: context
        ), scores.count == candidateTexts.count,
              scores.allSatisfy({ $0.logProbability.isFinite }) else {
            self.zenzRescueDebugLog("rescue nil: scoreFailed texts=\(candidateTexts)")
            return nil
        }
        self.zenzRescueDebugLog("scores target=\(convertTarget) passed=\(passedCandidate.text)(\(passedIndex)) " + zip(candidateTexts, scores).map { "\($0)=\($1.logProbability)" }.joined(separator: ","))
        guard let bestIndex = scores.indices.max(by: { scores[$0].logProbability < scores[$1].logProbability }),
              bestIndex != passedIndex,
              scores[bestIndex].logProbability > scores[passedIndex].logProbability else {
            self.zenzRescueDebugLog("rescue nil: bestNotBetter")
            return nil
        }
        return .wholeResult(candidateTexts[bestIndex])
    }
    #endif

    package func endSession() {
        // contextはモデル単位で共有される。各呼び出し時にtoken prefixを照合して
        // 不一致範囲を除去するため、Converter単位のnative context再生成は不要。
    }

    func candidateEvaluate(
        convertTarget: String,
        convertTargetCursorPosition: Int? = nil,
        candidates: [Candidate],
        rescueCandidates: [Candidate] = [],
        requestRichCandidates: Bool,
        prefixConstraint: Kana2Kanji.PrefixConstraint,
        personalizationMode: (mode: ConvertRequestOptions.ZenzaiMode.PersonalizationMode, base: EfficientNGram, personal: EfficientNGram)?,
        versionDependentConfig: ConvertRequestOptions.ZenzaiVersionDependentMode,
        backend: ConvertRequestOptions.ZenzaiMode.Backend = .llama,
        memoizationCache: ZenzaiMemoizationCache,
        previousEvaluationPrompt: inout String?
    ) -> CandidateEvaluationResult {
        self.inferenceLock.withLock {
            if backend == .zenzInfer {
                #if ZenzInfer
                // パーソナライゼーション未指定時は、llama経路と同じ判断手続きの
                // ZenzInfer版評価器を使う。指定時はscore方式へフォールバックする。
                                // 一時診断 (revert前提): 経路の入口でゲート条件を1回だけ記録する。
                // 右文脈の有無に依らず記録し、エンジン・EOS・候補数・右文脈の長さ・
                // 解決済みApp Group名・コンテナ取得可否をまとめて残す。
                if !self.zenzDiagEntryLogged {
                    self.zenzDiagEntryLogged = true
                    let entryRightLength: Int
                    switch versionDependentConfig {
                    case .v3(let config):
                        entryRightLength = (config.rightSideContext ?? "").count
                    case .v2:
                        entryRightLength = -1
                    }
                    let entryEngine = self.zenzInferEngineIfAvailable()
                    let entryEos = entryEngine.flatMap { self.resolvedZenzInferEosToken(engine: $0) } != nil
                    let entryContainer = FileManager.default.containerURL(forSecurityApplicationGroupIdentifier: Self.zenzRescueDebugAppGroupKey) != nil
                    self.zenzRescueDebugLog("enter2 personalization=\(personalizationMode != nil) engine=\(entryEngine != nil) eos=\(entryEos) count=\(candidates.count) rightLen=\(entryRightLength) group=\(Self.zenzRescueDebugAppGroupKey) container=\(entryContainer)")
                }
                if personalizationMode == nil,
                   let engine = self.zenzInferEngineIfAvailable(),
                   let candidate = candidates.first {
                    // EOSが見つからない場合は従来どおり評価エラーとして扱う。
                    // この解決は inferenceLock 内で行われる (本メソッド全体がロック内)。
                    guard let eosToken = self.resolvedZenzInferEosToken(engine: engine) else {
                        return .error
                    }
                    let result = ZenzInferCandidateEvaluator.evaluate(
                        engine: engine,
                        eosToken: eosToken,
                        input: convertTarget.toKatakana(),
                        inputCursorPosition: convertTargetCursorPosition,
                        candidate: candidate,
                        requestRichCandidates: requestRichCandidates,
                        prefixConstraint: prefixConstraint,
                        versionDependentConfig: versionDependentConfig,
                        memoizationCache: memoizationCache,
                        previousEvaluationPrompt: &previousEvaluationPrompt
                    )
                    // スコア救済は `.pass` のときだけ、比較できる候補が複数ある場合に限る。
                    // prefixConstraint はモデル自身の fixRequired 由来であり得るため、
                    // ユーザ指定の fixedPrefix が無く、通った候補が現在の制約を満たす
                    // 場合に救済する。学習・ユーザ辞書由来の候補は、評価器本体が
                    // 優先度を付けて通した可能性があるため救済の対象にしない。
                    let rightContextForDebug: String
                    switch versionDependentConfig {
                    case .v3(let config):
                        rightContextForDebug = config.rightSideContext ?? ""
                    case .v2:
                        rightContextForDebug = ""
                    }
                    if !rightContextForDebug.isEmpty {
                        let resultKind: String
                        switch result {
                        case .pass:
                            resultKind = "pass"
                        case .fixRequired:
                            resultKind = "fixRequired"
                        case .wholeResult(let text):
                            resultKind = "wholeResult(\(text))"
                        case .error:
                            resultKind = "error"
                        }
                        self.zenzRescueDebugLog("eval target=\(convertTarget) right=\(rightContextForDebug) cand=\(candidate.text) result=\(resultKind) constraint=\(String(decoding: prefixConstraint.constraint, as: UTF8.self)) fixed=\(prefixConstraint.fixedPrefix != nil) count=\(candidates.count)")
                    }
                    if case .pass = result,
                       prefixConstraint.fixedPrefix == nil,
                       Array(candidate.text.utf8).starts(with: prefixConstraint.constraint),
                       !candidate.data.contains(where: { !$0.metadata.isDisjoint(with: [.isLearned, .isFromUserDictionary]) }),
                       let rescued = self.scoreRescue(
                           engine: engine,
                           convertTarget: convertTarget,
                           passedCandidate: candidate,
                           candidates: candidates,
                           rescueCandidates: rescueCandidates,
                           versionDependentConfig: versionDependentConfig
                       ) {
                        self.zenzRescueDebugLog("rescue FIRED -> \(rescued)")
                        return rescued
                    }
                    return result
                }
                return self.evaluateWithZenzInfer(
                    convertTarget: convertTarget,
                    candidates: candidates,
                    versionDependentConfig: versionDependentConfig
                )
                #else
                // trait `ZenzInfer` なしで .zenzInfer が指定された場合はエラーとして扱う
                return .error
                #endif
            }
            guard let zenzContext else {
                return .error
            }
            for candidate in candidates {
                return ZenzCandidateEvaluator.evaluate(
                    context: zenzContext,
                    input: convertTarget.toKatakana(),
                    inputCursorPosition: convertTargetCursorPosition,
                    candidate: candidate,
                    requestRichCandidates: requestRichCandidates,
                    prefixConstraint: prefixConstraint,
                    personalizationMode: personalizationMode,
                    versionDependentConfig: versionDependentConfig,
                    memoizationCache: memoizationCache,
                    previousEvaluationPrompt: &previousEvaluationPrompt
                )
            }
            return .error
        }
    }

    func predictNextInputText(
        leftSideContext: String,
        composingText: String,
        count: Int,
        minLength: Int = 1,
        maxEntropy: Float?,
        versionDependentConfig: ConvertRequestOptions.ZenzaiVersionDependentMode,
        possibleNexts: [String] = []
    ) -> String {
        self.inferenceLock.withLock {
            guard let zenzContext else {
                return ""
            }
            return ZenzInputTextGenerator.generate(
                context: zenzContext,
                leftSideContext: leftSideContext,
                composingText: composingText,
                count: count,
                minLength: minLength,
                maxEntropy: maxEntropy,
                versionDependentConfig: versionDependentConfig,
                possibleNexts: possibleNexts
            )
        }
    }

    package func pureGreedyDecoding(pureInput: String, maxCount: Int = .max) -> String {
        self.inferenceLock.withLock {
            guard let zenzContext else {
                return ""
            }
            return ZenzPureGreedyDecoder.decode(
                context: zenzContext,
                leftSideContext: pureInput,
                maxCount: maxCount
            )
        }
    }

    func generateTypoCandidates(
        leftSideContext: String,
        composingText: ComposingText,
        inputStyle: InputStyle,
        experimentalConfig: ExperimentalTypoCorrectionConfig,
        cache: ZenzaiTypoGenerationCache
    ) -> [ZenzaiTypoCandidate] {
        self.inferenceLock.withLock {
            guard let zenzContext else {
                return []
            }
            return ZenzaiTypoCandidateGenerator.generate(
                context: zenzContext,
                leftSideContext: leftSideContext,
                composingText: composingText,
                inputStyle: inputStyle,
                experimentalConfig: experimentalConfig,
                cache: cache
            )
        }
    }
}
