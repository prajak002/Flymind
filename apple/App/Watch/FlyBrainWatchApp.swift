import SwiftUI
import WatchKit

@main
struct FlyBrainWatchApp: App {
    @StateObject private var store = BrainStore()
    @StateObject private var session = ExtendedSession()
    @Environment(\.scenePhase) private var phase

    var body: some Scene {
        WindowGroup {
            BrainView(store: store, compact: true,
                      onStart: { if session.wanted { session.start() } },
                      onStop: { session.stop() })
                .safeAreaInset(edge: .bottom) {
                    Toggle("Keep running (1 h session)", isOn: $session.wanted).font(.caption2)
                }
                .onChange(of: session.expired) { _, e in if e { store.stop() } }
        }
        .onChange(of: phase) { _, p in
            // Without an extended runtime session watchOS suspends the app soon after the wrist goes down.
            if p == .background && !session.active { store.suspend() }
        }
    }
}

/// WKExtendedRuntimeSession (Info.plist WKBackgroundModes = mindfulness): keeps the app running with the wrist
/// down for up to about an hour per session. This is a personal-device experiment: App Review would not accept a
/// mindfulness session used for training.
@MainActor
final class ExtendedSession: NSObject, ObservableObject, WKExtendedRuntimeSessionDelegate {
    @Published var wanted = false
    @Published var active = false
    @Published var expired = false
    private var s: WKExtendedRuntimeSession?

    func start() {
        guard s == nil else { return }
        expired = false
        let x = WKExtendedRuntimeSession()
        x.delegate = self
        x.start()
        s = x
    }

    func stop() {
        s?.invalidate()
        s = nil
        active = false
    }

    nonisolated func extendedRuntimeSessionDidStart(_ extendedRuntimeSession: WKExtendedRuntimeSession) {
        Task { @MainActor in self.active = true }
    }

    nonisolated func extendedRuntimeSessionWillExpire(_ extendedRuntimeSession: WKExtendedRuntimeSession) {
        Task { @MainActor in self.expired = true }   // the app stops training and checkpoints
    }

    nonisolated func extendedRuntimeSession(_ extendedRuntimeSession: WKExtendedRuntimeSession,
                                            didInvalidateWith reason: WKExtendedRuntimeSessionInvalidationReason,
                                            error: Error?) {
        Task { @MainActor in self.active = false; self.s = nil }
    }
}
