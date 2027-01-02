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
    /// スコア救済の採点結果キャッシュ (キーの定義は scoreRescue の直前)。
    /// 呼び出しは `candidateEvaluate` の `inferenceLock` 内でのみ行われるため、
    /// アクセスは常に直列化されており追加のロックは不要。
    private var scoreRescueCache: [ScoreRescueCacheKey: [Float]] = [:]
    /// トークン化結果のキャッシュ (型は ZenzInferCandidateEvaluator.swift で定義)。
    /// アクセス条件は scoreRescueCache と同じ。
    private var tokenizationCache = ZenzTokenizationCache()
    /// 現在のエンジンを生成したときのスレッド数。設定と食い違っていたら
    /// エンジンを作り直すために覚えておく。
    private var zenzInferEngineThreads: Int?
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
    /// 本体アプリ側の SharedStore.appGroupKey と同じ候補順で App Group 名を
    /// 解決する。AZKKC からは AzooKeyUtils を参照できないため、解決ロジック
    /// だけを複製している。サイドロード時は署名ツールが App Group を Team ID
    /// 付きの名前に書き換えるため、固定名では共有先に届かない。
    private static let zenzAppGroupKey: String = {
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

    /// 本体アプリの設定 (ZenzInferThreadsSettingKey、キー `zenzinfer_threads`) で
    /// 指定されたスレッド数。未設定・範囲外は従来どおり 4。
    private static func configuredZenzInferThreads() -> Int {
        let stored = UserDefaults(suiteName: Self.zenzAppGroupKey)?.object(forKey: "zenzinfer_threads") as? Int
        switch stored {
        case 2, 3, 4, 6:
            return stored ?? 4
        default:
            return 4
        }
    }

    /// ZenzInferエンジンを遅延生成する。モデル読み込みに失敗したら以後は再試行しない。
    /// スレッド数設定が変わっていたら、次回の呼び出しでエンジンを作り直す
    /// (採点キャッシュはスレッド数で結果が変わり得るため一緒に消す)。
    func zenzInferEngineIfAvailable() -> ZenzEngine? {
        let threads = Self.configuredZenzInferThreads()
        if let zenzInferEngine {
            if self.zenzInferEngineThreads == threads {
                return zenzInferEngine
            }
            self.zenzInferEngine = nil
            self.zenzInferEngineThreads = nil
            self.scoreRescueCache.removeAll()
        }
        if zenzInferEngineUnavailable {
            return nil
        }
        do {
            // contextはモデルの上限 (zenz-v3.5-xsmallは256) に合わせる。
            // 上限を超えると zenz_open が InvalidContext で失敗し、評価が一切動かなくなる。
            let engine = try ZenzEngine(modelPath: self.modelPath, threads: threads, context: 256)
            self.zenzInferEngine = engine
            self.zenzInferEngineThreads = threads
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

    /// スコア救済の採点結果キャッシュのキー。`engine.score` の結果は
    /// (読み・候補列・文脈設定) だけで決まるため、この3要素で引く。
    /// 文脈設定は `ZenzaiVersionDependentMode` ごと入れる (Hashable で、
    /// v2/v3 の差も nil と空文字列の差も区別できる。文字列連結のキーだと
    /// 区切り文字の衝突で別条件が混ざる危険があるため使わない)。
    private struct ScoreRescueCacheKey: Hashable {
        var reading: String
        var config: ConvertRequestOptions.ZenzaiVersionDependentMode
        var candidates: [String]
    }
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
        // 制約適用後の一覧だけでは、区切り方の違う候補が一覧から漏れてしまうため。
        // 読みが対象と完全一致する候補を先に並べ、上限は20件とする。
        // 通った候補は比較の基準として必ず含める。
        let source = rescueCandidates.isEmpty ? candidates : rescueCandidates
        var seen = Set<String>()
        let unique = source.filter { seen.insert($0.text).inserted }
        let targetRuby = convertTarget.toKatakana()
        var exactReading: [Candidate] = []
        var otherReading: [Candidate] = []
        for candidate in unique {
            if candidate.data.reduce(into: "") { $0 += $1.ruby } == targetRuby {
                exactReading.append(candidate)
            } else {
                otherReading.append(candidate)
            }
        }
        var orderedTexts = (exactReading + otherReading).map(\.text)
        // 通った候補が21件目以降にあると、contains が true になるため先頭へ
        // 移らず、直後の prefix(20) で切り落とされてしまう (その場合
        // firstIndex が nil になり、救済が静かに見送られていた)。
        // 先に取り除いてから先頭へ入れ直す。
        orderedTexts.removeAll { $0 == passedCandidate.text }
        orderedTexts.insert(passedCandidate.text, at: 0)
        let candidateTexts = Array(orderedTexts.prefix(20))
        guard candidateTexts.count > 1,
              let passedIndex = candidateTexts.firstIndex(of: passedCandidate.text) else {
            return nil
        }
        // 採点結果のキャッシュ。同じ (読み・文脈・候補列) の再採点は、
        // キーを打つたびの再変換で頻繁に発生するため、結果を覚えて
        // エンジン呼び出しを省く。失敗した採点はキャッシュしない
        // (一時的な失敗を固定しないため)。
        let reading = targetRuby.toHiragana()
        let cacheKey = ScoreRescueCacheKey(reading: reading, config: versionDependentConfig, candidates: candidateTexts)
        let logProbabilities: [Float]
        if let cached = self.scoreRescueCache[cacheKey] {
            logProbabilities = cached
        } else {
            guard let scores = try? engine.score(
                reading: reading,
                candidates: candidateTexts,
                context: context
            ), scores.count == candidateTexts.count,
                  scores.allSatisfy({ $0.logProbability.isFinite }) else {
                return nil
            }
            logProbabilities = scores.map(\.logProbability)
            if self.scoreRescueCache.count >= 256 {
                self.scoreRescueCache.removeAll()
            }
            self.scoreRescueCache[cacheKey] = logProbabilities
        }
        guard let bestIndex = logProbabilities.indices.max(by: { logProbabilities[$0] < logProbabilities[$1] }),
              bestIndex != passedIndex,
              logProbabilities[bestIndex] > logProbabilities[passedIndex] else {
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
                        previousEvaluationPrompt: &previousEvaluationPrompt,
                        tokenizationCache: self.tokenizationCache
                    )
                    // スコア救済は `.pass` のときだけ、比較できる候補が複数ある場合に限る。
                    // prefixConstraint はモデル自身の fixRequired 由来であり得るため、
                    // ユーザ指定の fixedPrefix が無く、通った候補が現在の制約を満たす
                    // 場合に救済する。学習・ユーザ辞書由来の候補は、評価器本体が
                    // 優先度を付けて通した可能性があるため救済の対象にしない。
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
