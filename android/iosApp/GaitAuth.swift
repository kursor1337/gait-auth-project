import GaitApp
import SwiftUI

@main
struct GaitAuthApp: App {
    var body: some Scene {
        WindowGroup {
            GaitView()
                .ignoresSafeArea()
        }
    }
}

private struct GaitView: UIViewControllerRepresentable {
    func makeUIViewController(context: Context) -> UIViewController {
        MainViewControllerKt.MainViewController()
    }

    func updateUIViewController(_ controller: UIViewController, context: Context) {}
}
