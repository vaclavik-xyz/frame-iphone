import SwiftUI
import UIKit

@main
struct FrameMotionApp: App {
    @StateObject private var controller = MotionController()
    @Environment(\.scenePhase) private var scenePhase

    var body: some Scene {
        WindowGroup {
            ContentView(controller: controller)
                .onAppear {
                    applyScenePhase(scenePhase)
                    updateIdleTimer()
                }
                .onChange(of: scenePhase) { _, newPhase in
                    applyScenePhase(newPhase)
                    updateIdleTimer()
                }
                .onChange(of: controller.isRunning) { _, _ in
                    updateIdleTimer()
                }
        }
    }

    private func applyScenePhase(_ phase: ScenePhase) {
        switch phase {
        case .active:
            controller.updateForegroundState(.foreground)
        case .inactive:
            controller.updateForegroundState(.inactive)
        case .background:
            controller.updateForegroundState(.background)
        @unknown default:
            controller.updateForegroundState(.inactive)
        }
    }

    private func updateIdleTimer() {
        UIApplication.shared.isIdleTimerDisabled = controller.shouldKeepScreenAwake
    }
}
