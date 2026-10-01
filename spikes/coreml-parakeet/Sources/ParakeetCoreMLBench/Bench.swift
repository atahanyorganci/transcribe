// Transcribes WAV files with FluidAudio's Parakeet TDT pipeline as FluidVoice configures it
// (AsrModels.load with the default compute units: preprocessor on the CPU, encoder, decoder and
// joint on `.cpuAndNeuralEngine`), and prints one JSON line per file.
//
//   parakeet-coreml-bench <model-dir> <runs> <a.wav> [<b.wav> ...]
//   parakeet-coreml-bench <model-dir> --loop <seconds> <a.wav>     (for power measurements)
//
// Per file: one warm-up transcription, then `runs` timed ones; the fastest counts (as
// `examples/bench.rs`). The first line reports the model load time.
import FluidAudio
import Foundation

@main
struct Bench {
    static func main() async throws {
        let args = Array(CommandLine.arguments.dropFirst())
        guard args.count >= 3 else {
            print("usage: parakeet-coreml-bench <model-dir> <runs>|--loop <seconds> <wav>...")
            exit(2)
        }
        let start = Date()
        let models = try await AsrModels.load(from: URL(fileURLWithPath: args[0]), version: .v3)
        let manager = AsrManager(
            config: ASRConfig(
                tdtConfig: TdtConfig(blankId: AsrModelVersion.v3.blankId),
                encoderHiddenSize: AsrModelVersion.v3.encoderHiddenSize))
        try await manager.initialize(models: models)
        let load = Date().timeIntervalSince(start)
        print(#"{"load_seconds": \#(load)}"#)

        if args[1] == "--loop" {
            let seconds = Double(args[2]) ?? 30
            let samples = try AudioConverter().resampleAudioFile(path: args[3])
            _ = try await manager.transcribe(samples, source: .system)
            var count = 0
            let begin = Date()
            while Date().timeIntervalSince(begin) < seconds {
                _ = try await manager.transcribe(samples, source: .system)
                count += 1
            }
            let elapsed = Date().timeIntervalSince(begin)
            print(#"{"loop_transcriptions": \#(count), "loop_seconds": \#(elapsed), "audio_seconds": \#(Double(samples.count) / 16000)}"#)
            return
        }

        let runs = Int(args[1]) ?? 3
        for path in args.dropFirst(2) {
            let samples = try AudioConverter().resampleAudioFile(path: path)
            var result = try await manager.transcribe(samples, source: .system)  // warm-up
            var best = Double.infinity
            for _ in 0..<runs {
                let t = Date()
                result = try await manager.transcribe(samples, source: .system)
                best = min(best, Date().timeIntervalSince(t))
            }
            let line: [String: Any] = [
                "file": path, "audio_seconds": Double(samples.count) / 16000, "best_seconds": best,
                "text": result.text,
            ]
            let data = try JSONSerialization.data(withJSONObject: line, options: [.sortedKeys])
            print(String(data: data, encoding: .utf8)!)
        }
    }
}
