import SwiftUI

@main
struct FlyBrainApp: App {
    @StateObject private var store = BrainStore()
    @Environment(\.scenePhase) private var phase

    var body: some Scene {
        WindowGroup {
            BrainView(store: store, compact: false)
        }
        .onChange(of: phase) { _, p in
            if p == .background { store.suspend() }   // iOS suspends background apps: stop and checkpoint
        }
    }
}
