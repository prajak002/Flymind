import SwiftUI

/// One screen for iPhone and Apple Watch (compact): self-test, train, evaluate, generate, reset, live numbers.
struct BrainView: View {
    @ObservedObject var store: BrainStore
    var compact: Bool
    var onStart: () -> Void = {}
    var onStop: () -> Void = {}
    @State private var prompt = "The fly brain"
    #if os(iOS)
    @StateObject private var speech = SpeechIO()
    @State private var autoSpeak = true
    #endif

    private func f(_ x: Double, _ spec: String = "%.3f") -> String { x.isNaN ? "–" : String(format: spec, x) }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: compact ? 6 : 10) {
                Text("FlyBrain · \(BrainStore.modelName)").font(compact ? .headline : .title2).bold()
                Text(store.status).font(.caption).foregroundStyle(.secondary)
                Group {
                    Text("step \(store.step) · train \(f(store.trainBpb)) · valid \(f(store.validBpb)) bits/byte")
                    Text("\(f(store.bytesPerSec, "%.0f")) B/s · \(f(store.msPerStep, "%.0f")) ms/step")
                    Text("thermal \(store.thermal) · battery \(store.battery < 0 ? "–" : "\(store.battery)%") · \(f(store.footprintMB, "%.0f")) MB")
                }
                .font(compact ? .caption2 : .callout).monospacedDigit()
                HStack {
                    if store.running {
                        Button("Stop") { store.stop(); onStop() }.tint(.red)
                    } else {
                        Button("Train") { store.start(); onStart() }.tint(.green)
                    }
                    Button("Eval") { store.evaluate() }.disabled(store.running)
                }
                .buttonStyle(.borderedProminent)
                HStack {
                    Button("Self-test") { store.runSelfTest() }.disabled(store.running)
                    Button("Reset") { store.reset() }.disabled(store.running)
                }
                .buttonStyle(.bordered)
                Text("Self-test: \(store.selfTest)").font(.caption2).foregroundStyle(store.selfTest.hasPrefix("PASS") ? Color.green : Color.primary)
                #if os(iOS)
                Picker("Language", selection: $speech.lang) {
                    ForEach(SpeechIO.langs) { Text($0.name).tag($0.id) }
                }
                .pickerStyle(.segmented)
                Text(speech.availability()).font(.caption2).foregroundStyle(.secondary)
                HStack {
                    TextField("prompt", text: $prompt)
                    Button {
                        speech.toggleListening { prompt = $0 }
                    } label: {
                        Image(systemName: speech.listening ? "stop.circle.fill" : "mic.fill")
                    }
                    .tint(speech.listening ? .red : .accentColor)
                }
                if !speech.note.isEmpty { Text(speech.note).font(.caption2).foregroundStyle(.secondary) }
                HStack {
                    Button("Generate") {
                        speech.stopListening()
                        store.generate(prompt: prompt, n: speech.lang == "en-IN" ? 160 : 360) { out in
                            if autoSpeak { speech.speak(out) }
                        }
                    }
                    .disabled(store.running)
                    Button { speech.speak(store.generated) } label: { Image(systemName: "speaker.wave.2.fill") }
                        .disabled(store.generated.isEmpty)
                    Button { speech.stopSpeaking() } label: { Image(systemName: "speaker.slash.fill") }
                    Toggle("Speak", isOn: $autoSpeak).fixedSize()
                }
                .buttonStyle(.bordered)
                #else
                TextField("prompt", text: $prompt)
                Button("Generate 120 bytes") { store.generate(prompt: prompt) }.disabled(store.running)
                #endif
                Text(store.generated).font(.system(.caption, design: .monospaced))
                #if os(iOS)
                if let url = store.logURL { ShareLink("Share run log (CSV)", item: url) }
                #endif
            }
            .padding(compact ? 2 : 16)
        }
    }
}
