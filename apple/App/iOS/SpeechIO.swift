import AVFoundation
import Speech
import SwiftUI

/// Speech in and out for the iPhone app, in English, Hindi and Bangla, with the phone's own speech engines.
/// FlyBrain reads and writes only text: the microphone becomes the prompt, and the generated text is spoken.
/// Recognition stays on the phone whenever the language supports it (`requiresOnDeviceRecognition`);
/// otherwise Apple's server is used, and `note` says so.
@MainActor
final class SpeechIO: ObservableObject {
    struct Lang: Identifiable, Hashable { let id: String; let name: String }
    static let langs = [Lang(id: "en-IN", name: "English"), Lang(id: "hi-IN", name: "हिन्दी"), Lang(id: "bn-IN", name: "বাংলা")]

    @Published var lang = "en-IN"
    @Published var listening = false
    @Published var note = ""

    private let engine = AVAudioEngine()
    private var request: SFSpeechAudioBufferRecognitionRequest?
    private var task: SFSpeechRecognitionTask?
    private let synth = AVSpeechSynthesizer()

    /// What this phone offers for the chosen language (voices and recognisers differ by iOS version and download).
    func availability() -> String {
        let listen: String
        if let r = SFSpeechRecognizer(locale: Locale(identifier: lang)) {
            listen = r.supportsOnDeviceRecognition ? "speech input on device" : "speech input via Apple's server"
        } else {
            listen = "no speech input for this language"
        }
        let voice = AVSpeechSynthesisVoice(language: lang) == nil ? "no voice installed (Settings > Accessibility > Spoken Content)" : "voice ready"
        return "\(listen) · \(voice)"
    }

    func toggleListening(onText: @escaping (String) -> Void) {
        if listening { stopListening(); return }
        SFSpeechRecognizer.requestAuthorization { status in
            Task { @MainActor in
                guard status == .authorized else { self.note = "speech recognition not allowed (Settings > FlyBrain)"; return }
                AVAudioApplication.requestRecordPermission { ok in
                    Task { @MainActor in
                        if ok { self.startListening(onText: onText) } else { self.note = "microphone not allowed (Settings > FlyBrain)" }
                    }
                }
            }
        }
    }

    private func startListening(onText: @escaping (String) -> Void) {
        guard let rec = SFSpeechRecognizer(locale: Locale(identifier: lang)), rec.isAvailable else {
            note = "speech input not available for \(lang) on this phone"; return
        }
        synth.stopSpeaking(at: .immediate)
        do {
            let s = AVAudioSession.sharedInstance()
            try s.setCategory(.playAndRecord, mode: .measurement, options: [.duckOthers, .defaultToSpeaker])
            try s.setActive(true, options: .notifyOthersOnDeactivation)
            let req = SFSpeechAudioBufferRecognitionRequest()
            req.shouldReportPartialResults = true
            if rec.supportsOnDeviceRecognition { req.requiresOnDeviceRecognition = true }
            let input = engine.inputNode
            input.removeTap(onBus: 0)
            Self.tap(input, req)
            engine.prepare()
            try engine.start()
            request = req
            listening = true
            note = rec.supportsOnDeviceRecognition ? "listening (on device)" : "listening (this language uses Apple's server)"
            task = Self.recognise(rec, req) { text, done in
                Task { @MainActor in
                    if let text { onText(text) }
                    if done { self.stopListening() }
                }
            }
        } catch {
            note = "audio error: \(error.localizedDescription)"
            stopListening()
        }
    }

    // Audio and recognition callbacks arrive on background threads: keep them out of the main actor.
    nonisolated private static func tap(_ input: AVAudioInputNode, _ req: SFSpeechAudioBufferRecognitionRequest) {
        input.installTap(onBus: 0, bufferSize: 1024, format: input.outputFormat(forBus: 0)) { buf, _ in req.append(buf) }
    }

    nonisolated private static func recognise(_ rec: SFSpeechRecognizer, _ req: SFSpeechAudioBufferRecognitionRequest,
                                              _ handle: @escaping @Sendable (String?, Bool) -> Void) -> SFSpeechRecognitionTask {
        rec.recognitionTask(with: req) { result, error in
            handle(result?.bestTranscription.formattedString, error != nil || (result?.isFinal ?? false))
        }
    }

    func stopListening() {
        guard listening || task != nil else { return }
        engine.stop()
        engine.inputNode.removeTap(onBus: 0)
        request?.endAudio()
        task?.finish()
        request = nil
        task = nil
        listening = false
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }

    func speak(_ text: String) {
        synth.stopSpeaking(at: .immediate)
        let clean = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty else { return }
        try? AVAudioSession.sharedInstance().setCategory(.playback, mode: .spokenAudio)
        try? AVAudioSession.sharedInstance().setActive(true)
        let u = AVSpeechUtterance(string: clean)
        u.voice = AVSpeechSynthesisVoice(language: lang)
        synth.speak(u)
    }

    func stopSpeaking() { synth.stopSpeaking(at: .immediate) }
}
