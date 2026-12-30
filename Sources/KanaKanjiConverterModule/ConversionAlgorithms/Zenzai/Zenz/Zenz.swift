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
        self.zenzInferEosToken = ZenzInferCandidateEvaluator.findEosToken(engine: engine)
        self.zenzInferEosTokenResolved = true
        return self.zenzInferEosToken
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
                    return ZenzInferCandidateEvaluator.evaluate(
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
